"""Risk selection must survive both point budgets and input permutations."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from neupan.blocks.pan import PAN
from neupan.blocks.dune import DUNE
from neupan.robot import robot


VERTICES = np.array([[-2., 2., 2., -2.], [-.5, -.5, .5, .5]])


def flow_host(budget=100, horizon=0):
    return SimpleNamespace(dune_max_num=budget, T=horizon, dt=.1,
        robot=SimpleNamespace(vertices=VERTICES),
        print_once=lambda *args: None,
        point_state_transform=lambda state, points: (points-state[:2, None], torch.eye(2)))


def test_dense_cloud_keeps_isolated_near_blocker():
    points = np.vstack((np.linspace(30., 60., 201), np.ones(201)*10.))
    points[:, 1] = [3., 0.]
    _, _, selected = PAN.generate_point_flow(flow_host(), torch.zeros((3, 1)), torch.tensor(points))
    assert torch.any(torch.linalg.norm(selected[0]-torch.tensor([[3.], [0.]]), dim=0) < 1e-8)


def test_point_transform_retains_heading_gradient():
    state = torch.tensor([[0.], [0.], [.3]], requires_grad=True)
    points = torch.tensor([[3.], [2.]])
    local, _ = PAN.point_state_transform(None, state, points)
    local.sum().backward()
    assert state.grad[2].abs().item() > .1


def test_selector_uses_hull_clearance_and_handles_zero_relative_speed():
    from neupan.obstacles import select_obstacle_indices
    points = np.array([[3., 0.], [0., 2.5]])
    selected = select_obstacle_indices(points, None, np.zeros((3, 3)), VERTICES, .1, 1)
    assert selected.tolist() == [0]


def test_future_moving_blocker_and_point_velocity_stay_aligned():
    points = np.array([[2.5, 20., 30.], [3., 0., 0.]])
    velocities = np.array([[0., -10., 0.], [0., 0., 0.]])
    host = flow_host(budget=1, horizon=20)
    _, _, selected = PAN.generate_point_flow(host, torch.zeros((3, 21)),
        torch.tensor(points), torch.tensor(velocities))
    np.testing.assert_allclose(selected[0].numpy(), points[:, 1:2])
    np.testing.assert_allclose(selected[-1].numpy(), [[0.], [0.]])


def test_selection_is_stable_under_duplicates_and_input_permutation():
    from neupan.obstacles import select_obstacle_indices
    rng = np.random.default_rng(32)
    points = rng.uniform(-20, 20, (2, 160))
    velocities = rng.uniform(-1, 1, (2, 160))
    groups = np.r_[np.full(100, -1), np.repeat(np.arange(3), 20)]
    points = np.c_[points, points[:, :30]]
    velocities = np.c_[velocities, velocities[:, :30]]
    groups = np.r_[groups, groups[:30]]
    trajectory = np.zeros((3, 11)); trajectory[0] = np.linspace(0, 2, 11)
    def chosen(order):
        ix = select_obstacle_indices(points[:, order], velocities[:, order], trajectory,
                                     VERTICES, .1, 30, groups[order])
        return np.vstack((points[:, order[ix]], velocities[:, order[ix]], groups[order[ix]]))
    np.testing.assert_array_equal(chosen(np.arange(len(groups))), chosen(rng.permutation(len(groups))))
    assert np.unique(chosen(np.arange(len(groups))).T, axis=0).shape[0] == 30


def test_group_representatives_survive_capacity_without_fixed_category_ratio():
    from neupan.obstacles import select_obstacle_indices
    points = np.vstack((np.r_[np.linspace(2.1, 2.2, 30), [10., 15., 20.]], np.zeros(33)))
    groups = np.r_[np.full(30, -1), [0, 1, 2]]
    selected = select_obstacle_indices(points, None, np.zeros((3, 1)), VERTICES, .1, 4, groups)
    assert set(groups[selected]) == {-1, 0, 1, 2}
    assert len(selected) == 4


def test_dune_nrmp_prefix_keeps_target_groups_and_column_alignment():
    class Features(torch.nn.Module):
        def forward(self, points):
            return torch.stack((points[:, 0], points[:, 1], points[:, 0]+points[:, 1],
                                torch.ones_like(points[:, 0])), dim=1)
    model = object.__new__(DUNE)
    torch.nn.Module.__init__(model)
    hull = robot(kinematics='usv', length=4., width=1.)
    model.T = 0; model.max_num = 100; model.nrmp_max_num = 4
    model.robot = hull; model.G = torch.tensor(hull.G, dtype=torch.float32)
    model.h = torch.tensor(hull.h, dtype=torch.float32); model.model = Features()
    points = torch.tensor(np.vstack((np.r_[np.linspace(2.1, 2.2, 30), [10., 15., 20.]],
                                    np.zeros(33))), dtype=torch.float32)
    groups = np.r_[np.full(30, -1), [0, 1, 2]]
    mu, lam, selected = model([points], [torch.eye(2)], [points], point_groups=groups)
    assert set(model.nrmp_point_groups[0]) == {-1, 0, 1, 2}
    np.testing.assert_allclose(mu[0].numpy(), Features()(selected[0].T).T.numpy())
    np.testing.assert_allclose(lam[0].numpy(), (-model.G.T @ mu[0]).numpy())


def test_invalid_group_shape_is_rejected():
    from neupan.obstacles import select_obstacle_indices
    with pytest.raises(ValueError, match='groups'):
        select_obstacle_indices(np.ones((2, 3)), None, np.zeros((3, 1)), VERTICES, .1, 2,
                                groups=np.zeros(2))
