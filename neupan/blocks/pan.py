"""
PAN is the core class for the NeuPan algorithm. It is a proximal alternating-minimization network, consisting of NRMP and DUNE, that solves the optimization problem with numerous point-level collision avoidance constraints in each step. 

Developed by Ruihua Han
Copyright (c) 2025 Ruihua Han

NeuPAN planner is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

NeuPAN planner is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with NeuPAN planner. If not, see <https://www.gnu.org/licenses/>.
"""

import torch
import numpy as np
from neupan.blocks import NRMP, DUNE
from math import inf
from typing import Optional
from neupan.configuration import to_device, tensor_to_np
from neupan.obstacles import select_obstacle_indices, point_groups_array, point_radii_array

class PAN(torch.nn.Module):
    """
    Args:
        receding: int, the number of steps in the receding horizon.
        step_time: float, the time step in the MPC framework.
        robot: robot, the robot instance including the robot information.
        iter_num: int, the number of iterations in the PAN algorithm.
        dune_max_num: int, the maximum number of points considered in the DUNE model.
        nrmp_max_num: int, the maximum number of points considered in the NRMP model.
        dune_checkpoint: str, the checkpoint path for the DUNE model.
        iter_threshold: float, the threshold for the iteration to judge the convergence.
        adjust_kwargs: dict, the keyword arguments for the adjust class.
        train_kwargs: dict, the keyword arguments for the train class.
    """

    def __init__(
        self,
        receding=10,
        step_time=0.1,
        robot=None,
        iter_num=2,
        dune_max_num=100,
        nrmp_max_num=10,
        dune_checkpoint=None,
        iter_threshold=0.1,
        adjust_kwargs=None,
        train_kwargs=None,
        **kwargs,
    ) -> None:
        super(PAN, self).__init__()

        if adjust_kwargs is None:
            adjust_kwargs = dict()
        if train_kwargs is None:
            train_kwargs = dict()

        self.robot = robot
        self.T = receding
        self.dt = step_time

        self.iter_num = iter_num
        self.iter_threshold = iter_threshold
        self.nrmp_layer = NRMP(
            receding,
            step_time,
            robot,
            nrmp_max_num,
            eta=adjust_kwargs.get("eta", 10.0),
            d_max=adjust_kwargs.get("d_max", 1.0),
            d_min=adjust_kwargs.get("d_min", 0.1),
            q_s=adjust_kwargs.get("q_s", 1.0),
            p_u=adjust_kwargs.get("p_u", 1.0),
            ro_obs=adjust_kwargs.get("ro_obs", 400),
            bk=adjust_kwargs.get("bk", 0.1),
            solver=adjust_kwargs.get("solver", "ECOS"),
        )

        self.no_obs = (nrmp_max_num == 0 or dune_max_num == 0)
        self.nrmp_max_num = nrmp_max_num
        self.dune_max_num = dune_max_num

        if not self.no_obs:
            self.dune_layer = DUNE(
                receding,
                dune_checkpoint,
                robot,
                dune_max_num,
                train_kwargs,
                nrmp_max_num=nrmp_max_num,
            )
        else:
            self.dune_layer = None

        self.current_nom_values = [
            None,
            None,
            None,
            None,
        ]  # nom_s, nom_u, nom_lam, nom_mu

        self.printed = False
        self.selected_point_groups = point_groups_array(None, 0)
        self.selected_point_radii = point_radii_array(None, 0)

    def forward(
        self, nom_s: torch.Tensor, nom_u: torch.Tensor, ref_s: torch.Tensor, ref_us: torch.Tensor, obs_points: torch.Tensor = None, point_velocities: torch.Tensor = None, point_groups=None, point_radii=None
    ):
        """
        input:
            - nom_s: nominal state; (3, receding+1) 
            - nom_u: nominal control; (2, receding)
            - ref_states: reference trajectory; (3, receding+1)
            - ref_us: reference speed array;  (receding,)
            - obs_points: (2, number of obs points), point cloud, global coordinate
            - velocities: (2, number of obs points), velocity of each obs point

        output:
            - opt_vel: optimal velocity tensor; (2, receding)
            - opt_state: optimal state array  (3, receding+1)

        process:
        """

        radii = point_radii_array(point_radii, 0 if obs_points is None else obs_points.shape[1])
        if obs_points is None or obs_points.shape[1] == 0:
            obs_points = None
            self.clear_observation()

        # Convergence compares alternating iterations of this control cycle.
        # Keep the supplied nominal trajectory and NRMP warm start intact.
        self.current_nom_values = [None, None, None, None]
        for i in range(self.iter_num):

            if obs_points is not None and not self.no_obs:
                point_flow_list, R_list, obs_points_list = self.generate_point_flow(
                    nom_s, obs_points, point_velocities, point_groups, radii
                )
                disk_kwargs = ({'point_radii': self.selected_point_radii}
                               if np.any(self.selected_point_radii > 0) else {})
                mu_list, lam_list, sort_point_list = self.dune_layer(
                    point_flow_list, R_list, obs_points_list,
                    point_groups=self.selected_point_groups, **disk_kwargs
                )
                nrmp_disk_kwargs = ({'point_radii_list': self.dune_layer.nrmp_point_radii}
                                    if disk_kwargs else {})
            else:
                mu_list, lam_list, sort_point_list = [], [], []
                nrmp_disk_kwargs = {}
                
            nom_s, nom_u, nom_distance = self.nrmp_layer(
                nom_s, nom_u, ref_s, ref_us, mu_list, lam_list, sort_point_list, **nrmp_disk_kwargs
            )

            if self.stop_criteria(nom_s, nom_u, mu_list, lam_list):
                break

        return nom_s, nom_u, nom_distance

    def clear_observation(self):
        """Remove distance and visualization caches when no points are observed."""
        self.selected_point_groups = point_groups_array(None, 0)
        self.selected_point_radii = point_radii_array(None, 0)
        if self.dune_layer is not None:
            self.dune_layer.min_distance = inf
            self.dune_layer.obstacle_points = None
            self.dune_layer.nrmp_point_groups = []
            self.dune_layer.nrmp_point_radii = []
        self.nrmp_layer.obstacle_points = None

    def reset(self):
        self.current_nom_values = [None, None, None, None]
        self.clear_observation()


    def generate_point_flow(self, nom_s: torch.Tensor, obs_points: torch.Tensor, point_velocities: Optional[torch.Tensor]=None, point_groups=None, point_radii=None):

        '''
        generate the point flow (robot coordinate), rotation matrix and obs points (global coordinate) list in each receding step

        Args:
            nom_s: (3, receding+1)
            obs_points: (2, n)
            point_velocities: (2, n), x,y vel

        Returns:
            point_flow_list: list of (2, n); robot coordinate
            R_list: list of (2, 2); rotation matrix
            obs_points_list: list of (2, n); global coordinate
        '''

        if point_velocities is None:
            point_velocities = torch.zeros_like(obs_points)
        groups = point_groups_array(point_groups, obs_points.shape[1])
        radii = point_radii_array(point_radii, obs_points.shape[1])
        indices = select_obstacle_indices(
            obs_points.detach().cpu().numpy(), point_velocities.detach().cpu().numpy(),
            nom_s.detach().cpu().numpy(), self.robot.vertices, self.dt,
            self.dune_max_num, groups, point_radii=radii)
        selected = torch.as_tensor(indices, dtype=torch.long, device=obs_points.device)
        obs_points = obs_points[:, selected]
        point_velocities = point_velocities[:, selected]
        self.selected_point_groups = groups[indices]
        self.selected_point_radii = radii[indices]

        obs_points_list = []
        point_flow_list = []
        R_list = []

        for i in range(self.T+1):
            receding_obs_points = obs_points + i * (point_velocities * self.dt)
            obs_points_list.append(receding_obs_points) 
            p0, R = self.point_state_transform(nom_s[:, i], receding_obs_points)
            point_flow_list.append(p0)
            R_list.append(R)

        return point_flow_list, R_list, obs_points_list


    def point_state_transform(self, state: torch.Tensor, obs_points: torch.Tensor):

        '''
        transform the position of obstacle points to the robot coordinate system in each receding step
        
        input:
            state: [x, y, theta, ...] -- transition and rotation matrix, only the
                   first 3 elements (pose) are used; extra elements (e.g. the
                   velocities of the usv 3-DOF model) are ignored
            obs_points: (2, n) -- point cloud

        output:
            p0: (2, n) point cloud in the robot coordinate system
            R: (2, 2) rotation matrix
        '''

        state = state[:3].reshape((3, 1))
        trans = state[0:2]
        theta = state[2, 0]
        c, s = torch.cos(theta), torch.sin(theta)
        R = torch.stack((torch.stack((c, -s)), torch.stack((s, c))))

        p0 = R.T @ (obs_points - trans)

        return p0, R
    

    def stop_criteria(self, nom_s, nom_u, mu_list, lam_list):

        '''
        stop criteria for the iteration
        '''

        if self.current_nom_values[0] is None:
            self.current_nom_values = [nom_s, nom_u, mu_list, lam_list]
            return False
        
        else:

            nom_s_diff = torch.norm(nom_s - self.current_nom_values[0])
            nom_u_diff = torch.norm(nom_u - self.current_nom_values[1])

            if len(mu_list) == 0 or len(self.current_nom_values[2]) == 0:
                diff = nom_s_diff**2 + nom_u_diff**2

            else:
                effect_num = min([mu_list[0].shape[1], self.current_nom_values[2][0].shape[1], self.nrmp_max_num])

                if effect_num == 0:
                    diff = nom_s_diff**2 + nom_u_diff**2
                else:
                    mu_diff = torch.norm( (torch.cat(mu_list)[:, :effect_num] - torch.cat(self.current_nom_values[2])[:, :effect_num] )) / effect_num
                    lam_diff = torch.norm( (torch.cat(lam_list)[:, :effect_num]  - torch.cat(self.current_nom_values[3])[:, :effect_num]  )) / effect_num

                    diff = mu_diff**2 + lam_diff**2

            self.current_nom_values = [nom_s, nom_u, mu_list, lam_list]

            return diff < self.iter_threshold

    @property
    def min_distance(self):

        if self.dune_layer is None or self.no_obs:
            return inf
        
        else:
            return self.dune_layer.min_distance
        
    @property
    def dune_points(self):
        
        if self.dune_layer is None or self.no_obs:
            return None
        else:
            return tensor_to_np(self.dune_layer.points)


    @property
    def nrmp_points(self):
        if self.nrmp_layer is None or self.no_obs:
            return None
        else:
            return tensor_to_np(self.nrmp_layer.points)

 
    def print_once(self, message):
        if not self.printed:
            print(message)
            self.printed = True
