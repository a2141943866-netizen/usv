'''
robot class define the robot model and the kinematics model for NeuPAN. It also generate the constraints and cost functions for the optimization problem.

Developed by Ruihua Han
Copyright (c) 2025 Ruihua Han <hanrh@connect.hku.hk>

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
'''

from math import inf
import numpy as np
from typing import Optional, Union
import cvxpy as cp
from math import sin, cos, tan
import torch
from neupan.configuration import to_device 
from neupan.util import gen_inequal_from_vertex

class robot:

    def __init__(
        self,
        receding: int = 10,
        step_time: float = 0.1,
        kinematics: Optional[str] = None,
        vertices: Optional[Union[list[float], np.ndarray]] = None,
        max_speed: list[float] = [inf, inf],
        max_acce: list[float] = [inf, inf],
        wheelbase: Optional[float] = None,
        length: Optional[float] = None,
        width: Optional[float] = None,
        **kwargs,
    ):
        
        if kinematics is None:
            raise ValueError("kinematics is required")

        self.shape = None

        self.vertices = self.cal_vertices(vertices, length, width, wheelbase)

        self.G, self.h = gen_inequal_from_vertex(self.vertices)

        self.T = receding
        self.dt = step_time
        self.L = wheelbase

        self.kinematics = kinematics
        # state dimension: 3 (x, y, theta) for kinematic models;
        # 6 (x, y, psi, u, v, r) for the usv 3-DOF dynamic model
        self.state_dim = 6 if kinematics == 'usv' else 3
        self.max_speed = np.c_[max_speed] if isinstance(max_speed, list) else max_speed
        self.max_acce = np.c_[max_acce] if isinstance(max_acce, list) else max_acce

        if kinematics == 'acker':
            if self.max_speed[1] >= 1.57:
                print(f"Warning: max steering angle of acker robot is {self.max_speed[1]} rad, which is larger than 1.57 rad, so it is limited to 1.57 rad")
                self.max_speed[1] = 1.57

        if kinematics == 'usv':
            # Fossen 3-DOF hydrodynamic parameters.
            # inertia_z is about the whole vessel's center of mass. Positions,
            # body velocities, damping and thruster moments use base_link.
            self.mass = kwargs.get('mass', 130.0)
            self.inertia_z = kwargs.get('inertia_z', 400.0)
            self.center_of_mass_x = kwargs.get('center_of_mass_x', 0.0)
            self.center_of_mass_y = kwargs.get('center_of_mass_y', 0.0)
            # added mass coefficients: X_du, Y_dv, N_dr (negative, SDF convention)
            self.added_mass = kwargs.get('added_mass', [-4.876161, -126.324739, -33.46])
            self.added_mass_coriolis = kwargs.get('added_mass_coriolis', 'fossen')
            if self.added_mass_coriolis not in ('fossen', 'gazebo_legacy'):
                raise ValueError('added_mass_coriolis must be fossen or gazebo_legacy')
            # quadratic damping: X_u|u|, Y_v|v|, N_r|r| (negative, SDF convention)
            self.quad_damping = kwargs.get('quad_damping', [-6.2282, -601.27, -632.698957])
            # linear damping: X_u, Y_v, N_r (negative, SDF convention)
            self.linear_damping = kwargs.get('linear_damping', [0.0, 0.0, 0.0])
            # lateral distance from centerline to each thruster
            self.thruster_arm = kwargs.get('thruster_arm', 1.027135)

            # Translate rigid-body inertia to base_link, then add the diagonal
            # hydrodynamic added mass. This is a planar approximation to Gazebo.
            self.m11 = self.mass - self.added_mass[0]
            self.m22 = self.mass - self.added_mass[1]
            self.m13 = -self.mass * self.center_of_mass_y
            self.m23 = self.mass * self.center_of_mass_x
            self.m33 = (self.inertia_z + self.mass *
                        (self.center_of_mass_x**2 + self.center_of_mass_y**2)
                        - self.added_mass[2])
            self.mass_matrix = np.array([[self.m11, 0., self.m13],
                                         [0., self.m22, self.m23],
                                         [self.m13, self.m23, self.m33]])
            if (not np.isfinite(self.mass_matrix).all()
                    or np.linalg.eigvalsh(self.mass_matrix).min() <= 0):
                raise ValueError('USV mass matrix must be finite and positive definite')
            # gz-sim 8.15's plugin-only xDotU/yDotV path applies the opposite
            # added Coriolis wrench to the standard Fossen model. Match that
            # backend explicitly; native SDF fluid_added_mass uses Fossen.
            # Only Coriolis changes: the effective inertia remains MRB + MA.
            sign = 1. if self.added_mass_coriolis == 'fossen' else -1.
            self.c11 = self.mass - sign*self.added_mass[0]
            self.c22 = self.mass - sign*self.added_mass[1]
            self.previous_control = np.zeros((2, 1))

            # control input is the thrust pair (T_left, T_right) in Newton
            max_thrust = kwargs.get('max_thrust', [400.0, 400.0])
            max_thrust_rate = kwargs.get('max_thrust_rate', [800.0, 800.0])
            self.speed_bound = np.c_[max_thrust]
            self.acce_bound = np.c_[max_thrust_rate] * self.dt
            # max_speed is reused as the state bound [max surge speed, max yaw rate]
            # weight of the thrust regularization term in the C0 cost
            self.w_thrust = kwargs.get('w_thrust', 0.05)
        else:
            self.speed_bound = self.max_speed
            self.acce_bound = self.max_acce * self.dt

        self.name = kwargs.get("name", self.kinematics + "_robot" + '_default')

    def define_variable(self, no_obs: bool = False, indep_dis: cp.Variable = None):

        """
        define variables
        """

        self.indep_s = cp.Variable((self.state_dim, self.T + 1), name="state")  # t0 - T
        self.indep_u = cp.Variable((2, self.T), name="vel")  # t1 - T
        
        indep_list = (
            [self.indep_s, self.indep_u]
            if no_obs
            else [self.indep_s, self.indep_u, indep_dis]
        )

        return indep_list

    def state_parameter_define(self):

        '''
        state parameters:
            - para_gamma_a: q*reference state (pose part), 3 * (T+1)
            - para_gamma_b: p*reference speed array, T
            - para_s: nominal state, state_dim * (T+1)
            - para_A_list, para_B_list, para_C_list: for state transition model
        '''

        self.para_s = cp.Parameter((self.state_dim, self.T+1), name='para_state')
        self.para_gamma_a = cp.Parameter((3, self.T+1), name='para_gamma_a')
        self.para_gamma_b = cp.Parameter((self.T,), name='para_gamma_b')

        self.para_A_list = [ cp.Parameter((self.state_dim, self.state_dim), name='para_A_'+str(t)) for t in range(self.T)]
        self.para_B_list = [ cp.Parameter((self.state_dim, 2), name='para_B_'+str(t)) for t in range(self.T)]
        self.para_C_list = [ cp.Parameter((self.state_dim, 1), name='para_C_'+str(t)) for t in range(self.T)]

        parameters = [self.para_s, self.para_gamma_a, self.para_gamma_b]
        if self.kinematics == 'usv':
            self.para_previous_control = cp.Parameter((2, 1), name='previous_control')
            parameters.append(self.para_previous_control)
        return parameters + self.para_A_list + self.para_B_list + self.para_C_list


    def coefficient_parameter_define(self, no_obs: bool = False, max_num: int = 10):

        """
        gamma_c: lam.T
        zeta_a: lam.T @ p + mu.T @ h
        """

        if no_obs:
            self.para_gamma_c, self.para_zeta_a = [], []

        else:
            self.para_gamma_c = [
                cp.Parameter(
                    (max_num, 2),
                    value=np.zeros((max_num, 2)),
                    name="para_gamma_c" + str(i),
                )
                for i in range(self.T)
            ]  # lam.T, fa
            self.para_zeta_a = [
                cp.Parameter(
                    (max_num, 1),
                    value=np.zeros((max_num, 1)),
                    name="para_zeta_a" + str(i),
                )
                for i in range(self.T)
            ]  # lam.T @ p + mu.T @ h, fb

        return self.para_gamma_c + self.para_zeta_a


    def C0_cost(self, para_p_u, para_q_s):

        '''
        reference state cost and control vector cost

        para_p_u: weight of speed cost
        para_q_s: weight of state cost (scalar or 3-element vector for x, y, theta)
        '''

        if self.kinematics == 'usv':
            # for the usv dynamic model, the reference speed is tracked by the
            # surge velocity state (indep_s[3]) instead of the control input,
            # since the control input is the thrust pair (T_left, T_right)
            diff_u = para_p_u * self.indep_s[3, 1:] - self.para_gamma_b
        else:
            diff_u = para_p_u * self.indep_u[0, :] - self.para_gamma_b

        # the state cost only acts on the pose part (x, y, theta)
        indep_pose = self.indep_s[0:3, :]

        # Support both scalar and vector para_q_s
        # If para_q_s is a vector (3,1), use element-wise multiplication
        # If para_q_s is a scalar, use scalar multiplication
        if para_q_s.shape == (3, 1):
            # Element-wise multiplication: para_q_s (3,) broadcasts with indep_pose (3, T+1)
            diff_s = cp.multiply(para_q_s, indep_pose) - self.para_gamma_a
        else:
            # Scalar multiplication (backward compatibility)
            diff_s = para_q_s * indep_pose - self.para_gamma_a

        if self.kinematics == 'omni':
            diff_s_cost = cp.sum_squares(diff_s[0:2])
        else:
            diff_s_cost = cp.sum_squares(diff_s)

        C0_cost = diff_s_cost + cp.sum_squares(diff_u)

        if self.kinematics == 'usv':
            # small regularization on the normalized thrust to avoid bang-bang control
            C0_cost += self.w_thrust * cp.sum_squares(self.indep_u / self.speed_bound[0, 0])

        return C0_cost

    def proximal_cost(self):

        """
        proximal cost
        """

        proximal_cost = cp.sum_squares(self.indep_s - self.para_s)

        return proximal_cost


    def I_cost(self, indep_dis, ro_obs):

        cost = 0
        indep_t = self.indep_s[0:2, 1:]

        I_list = []

        for t in range(self.T):

            I_dpp = self.para_gamma_c[t] @ indep_t[:, t:t+1] - self.para_zeta_a[t] - indep_dis[0, t]
            I_list.append(I_dpp)

        I_array = cp.vstack(I_list)
        cost += 0.5 * ro_obs * cp.sum_squares(cp.neg(I_array))

        return cost

    def dynamics_constraint(self):

        '''
        linear dynamics constraints: x_{t+1} = A_t @ x_t + B_t @ u_t + C_t
        '''

        temp_list = []

        for t in range(self.T):
            indep_st = self.indep_s[:, t:t+1]
            indep_ut = self.indep_u[:, t:t+1]

            ## dynamic constraints
            A = self.para_A_list[t]
            B = self.para_B_list[t]
            C = self.para_C_list[t]
            
            temp_list.append(A @ indep_st + B @ indep_ut + C)
        
        constraints = [ self.indep_s[:, 1:] == cp.hstack(temp_list) ]

        return constraints 


    def bound_su_constraints(self):

        '''
        bound constraints on init state, speed, and acceleration   
        '''

        constraints = []

        if self.T > 1:
            constraints += [ cp.abs(self.indep_u[:, 1:] - self.indep_u[:, :-1] ) <= self.acce_bound ]
        constraints += [ cp.abs(self.indep_u) <= self.speed_bound]
        constraints += [ self.indep_s[:, 0:1] == self.para_s[:, 0:1] ]

        if self.kinematics == 'usv':
            constraints += [cp.abs(self.indep_u[:, :1] - self.para_previous_control)
                            <= self.acce_bound]
            # bound the surge speed and yaw rate states with max_speed: [u_max, r_max].
            # only future states (t >= 1) are bounded: the initial state is fixed by
            # the measurement equality constraint, and bounding it would make the
            # problem infeasible whenever the measured velocity transiently exceeds
            # the bound (model mismatch, waves, aggressive turns).
            if np.isfinite(self.max_speed[0, 0]):
                constraints += [ cp.abs(self.indep_s[3, 1:]) <= self.max_speed[0, 0] ]
            if np.isfinite(self.max_speed[1, 0]):
                constraints += [ cp.abs(self.indep_s[5, 1:]) <= self.max_speed[1, 0] ]

        return constraints
    

    def generate_state_parameter_value(self, nom_s, nom_u, qs_ref_s, pu_ref_us):

        state_value_list = [nom_s, qs_ref_s, pu_ref_us]
        if self.kinematics == 'usv':
            state_value_list.append(torch.as_tensor(self.previous_control,
                                                    dtype=nom_s.dtype,
                                                    device=nom_s.device))

        tensor_A_list = []
        tensor_B_list = []
        tensor_C_list = []

        for t in range(self.T):
            nom_st = nom_s[:, t:t+1]
            nom_ut = nom_u[:, t:t+1]

            if self.kinematics == 'acker':
                A, B, C = self.linear_ackermann_model(nom_st, nom_ut, self.dt, self.L)
            elif self.kinematics == 'diff':
                A, B, C = self.linear_diff_model(nom_st, nom_ut, self.dt)
            elif self.kinematics == 'omni':
                A, B, C = self.linear_omni_model(nom_ut, self.dt)
            elif self.kinematics == 'usv':
                A, B, C = self.linear_usv_model(nom_st, nom_ut, self.dt)
            else:
                raise ValueError('kinematics currently only supports acker, diff, omni or usv')

            tensor_A_list.append(A)
            tensor_B_list.append(B)
            tensor_C_list.append(C)

        state_value_list += tensor_A_list
        state_value_list += tensor_B_list
        state_value_list += tensor_C_list

        return state_value_list


    
    def linear_ackermann_model(self, nom_st, nom_ut, dt, L):

        phi = nom_st[2, 0].detach().item()
        v = nom_ut[0, 0].detach().item()
        psi = nom_ut[1, 0].detach().item()

        A = torch.Tensor([ [1, 0, -v * dt * sin(phi)], [0, 1, v * dt * cos(phi)], [0, 0, 1] ])

        B = torch.Tensor([ [cos(phi)*dt, 0], [sin(phi)*dt, 0],
                        [ tan(psi)*dt / L, v*dt/(L * (cos(psi))**2 ) ] ])

        C = torch.Tensor([ [ phi*v*sin(phi)*dt ], [ -phi*v*cos(phi)*dt ],
                        [ -psi * v*dt / ( L * (cos(psi))**2) ]])


        return to_device(A), to_device(B), to_device(C)   
    

    def linear_diff_model(self, nom_state, nom_u, dt):

        phi = nom_state[2, 0].detach().item()
        v = nom_u[0, 0].detach().item()

        A = torch.Tensor([ [1, 0, -v * dt * sin(phi)], [0, 1, v * dt * cos(phi)], [0, 0, 1] ])

        B = torch.Tensor([ [cos(phi)*dt, 0], [sin(phi)*dt, 0],
                        [ 0, dt ] ])

        C = torch.Tensor([ [ phi*v*sin(phi)*dt ], [ -phi*v*cos(phi)*dt ],
                        [ 0 ]])

        return to_device(A), to_device(B), to_device(C) 
    
    def linear_omni_model(self, nom_u, dt):

        phi = nom_u[1, 0].detach().item()
        v = nom_u[0, 0].detach().item()

        A = torch.Tensor([ [1, 0, 0], [0, 1, 0], [0, 0, 1] ])
        B = torch.Tensor([ [ cos(phi) * dt, -v * sin(phi)* dt], [sin(phi)* dt, v*cos(phi) * dt],
                        [ 0, 0 ] ])

        C = torch.Tensor([ [ phi*v*sin(phi)*dt ], [ -phi*v*cos(phi)*dt ],
                        [ 0 ]])

        return to_device(A), to_device(B), to_device(C)

    def usv_dynamics_np(self, state: np.ndarray, thrust: np.ndarray):

        '''
        continuous Fossen 3-DOF dynamics of the usv (numpy version)

        Args:
            state: (6, 1), [x, y, psi, u, v, r]
            thrust: (2, 1), [T_left, T_right]

        Returns:
            f: (6, 1), state derivative
            J: (6, 6), jacobian of f w.r.t. state
            Ju: (6, 2), jacobian of f w.r.t. thrust
        '''

        psi, u, v, r = state[2, 0], state[3, 0], state[4, 0], state[5, 0]
        Tl, Tr = thrust[0, 0], thrust[1, 0]

        c11, c22, m13, m23 = self.c11, self.c22, self.m13, self.m23
        du2, dv2, dr2 = [-c for c in self.quad_damping]   # positive quadratic damping
        du1, dv1, dr1 = [-c for c in self.linear_damping]  # positive linear damping
        arm = self.thruster_arm

        c_psi, s_psi = cos(psi), sin(psi)

        # M * nu_dot = tau - C(nu)*nu - D(nu)*nu. The skew-symmetric
        # Coriolis uses the selected added-mass convention about base_link;
        # m13/m23 retain the rigid-body COM coupling in both conventions.
        force = np.array([
            [Tl + Tr + c22*v*r + m23*r*r - du2*abs(u)*u - du1*u],
            [-c11*u*r - m13*r*r - dv2*abs(v)*v - dv1*v],
            [arm*(Tr - Tl) - (c22-c11)*u*v - m23*u*r + m13*v*r
             - dr2*abs(r)*r - dr1*r],
        ])
        acceleration = np.linalg.solve(self.mass_matrix, force)
        f = np.vstack((np.array([
            [u * c_psi - v * s_psi],
            [u * s_psi + v * c_psi],
            [r],
        ]), acceleration))

        J = np.zeros((6, 6))
        J[0, 2] = -u * s_psi - v * c_psi
        J[0, 3] = c_psi
        J[0, 4] = -s_psi
        J[1, 2] = u * c_psi - v * s_psi
        J[1, 3] = s_psi
        J[1, 4] = c_psi
        J[2, 5] = 1.0
        force_jacobian = np.array([
            [-2*du2*abs(u)-du1, c22*r, c22*v+2*m23*r],
            [-c11*r, -2*dv2*abs(v)-dv1, -c11*u-2*m13*r],
            [-(c22-c11)*v-m23*r, -(c22-c11)*u+m13*r,
             -m23*u+m13*v-2*dr2*abs(r)-dr1],
        ])
        J[3:, 3:] = np.linalg.solve(self.mass_matrix, force_jacobian)

        Ju = np.zeros((6, 2))
        Ju[3:] = np.linalg.solve(self.mass_matrix,
                                np.array([[1., 1.], [0., 0.], [-arm, arm]]))

        return f, J, Ju

    def usv_motion_model(self, state: np.ndarray, thrust: np.ndarray, dt: float):

        '''
        one-step Euler integration of the usv 3-DOF dynamics

        Args:
            state: (6, 1), [x, y, psi, u, v, r]
            thrust: (2, 1), [T_left, T_right]

        Returns:
            next_state: (6, 1)
        '''

        f, _, _ = self.usv_dynamics_np(state, thrust)

        return state + f * dt

    def linear_usv_model(self, nom_st, nom_ut, dt):

        '''
        linearized discrete model of the usv 3-DOF dynamics around the nominal point:
        s_{t+1} = A @ s_t + B @ u_t + C

        Args:
            nom_st: (6, 1) tensor, nominal state [x, y, psi, u, v, r]
            nom_ut: (2, 1) tensor, nominal thrust [T_left, T_right]
        '''

        state_np = nom_st.detach().cpu().numpy().reshape(6, 1).astype(np.float64)
        thrust_np = nom_ut.detach().cpu().numpy().reshape(2, 1).astype(np.float64)

        f, J, Ju = self.usv_dynamics_np(state_np, thrust_np)

        A_np = np.eye(6) + dt * J
        B_np = dt * Ju
        C_np = dt * (f - J @ state_np - Ju @ thrust_np)

        A = torch.from_numpy(A_np).float()
        B = torch.from_numpy(B_np).float()
        C = torch.from_numpy(C_np).float()

        return to_device(A), to_device(B), to_device(C)

    def cal_vertices_from_length_width(self, length, width, wheelbase=None):
        """
        Calculate initial vertices of a rectangle representing a robot.

        Args:
            length (float): Length of the rectangle.
            width (float): Width of the rectangle.
            wheelbase (float): Wheelbase of the robot.

        Returns:
            vertices (np.ndarray): Vertices of the rectangle. shape: (2, 4)
        """
        wheelbase = 0 if wheelbase is None else wheelbase

        start_x = -(length - wheelbase) / 2
        start_y = -width / 2

        point0 = np.array([[start_x], [start_y]])  # left bottom point
        point1 = np.array([[start_x + length], [start_y]])
        point2 = np.array([[start_x + length], [start_y + width]])
        point3 = np.array([[start_x], [start_y + width]])

        return np.hstack((point0, point1, point2, point3))
    
    def cal_vertices(self, vertices = None, length = None, width = None, wheelbase=None):

        '''
        Generate vertices. If vertices is not set, generate vertices from length, width, and wheelbase.

        Args:
            vertices: list of vertices or numpy array of vertices, [[x1, y1], [x2, y2], ...] or (2, N)
            length: length of the robot
            width: width of the robot
            wheelbase: wheelbase of the robot

        Returns:
            vertices_np: numpy array of vertices, shape: (2, N), N >3
        '''

        if vertices is not None:
           if isinstance(vertices, list):
                vertices_np = np.array(vertices).T

           elif isinstance(vertices, np.ndarray):
                vertices_np = vertices
           else:
                raise ValueError("vertices must be a list or numpy array")
           
        else:
            self.shape = "rectangle"
            vertices_np = self.cal_vertices_from_length_width(length, width, wheelbase)
            self.length = length
            self.width = width
            self.wheelbase = wheelbase

        assert vertices_np.shape[1] >= 3, "vertices must be a numpy array of shape (2, N), N >= 3"

        return vertices_np

