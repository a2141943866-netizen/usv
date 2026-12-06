"""Disk supports must travel with obstacle positions through both budgets."""
from types import SimpleNamespace, MethodType

import numpy as np
import pytest
import torch

from neupan import neupan
from neupan.blocks.dune import DUNE
from neupan.blocks.nrmp import NRMP
from neupan.blocks.pan import PAN
from neupan.obstacles import select_obstacle_indices


VERTICES = np.array([[-2., 2., 2., -2.], [-.5, -.5, .5, .5]])


def flow_host(budget=1, horizon=0):
    return SimpleNamespace(dune_max_num=budget, T=horizon, dt=.1,
        robot=SimpleNamespace(vertices=VERTICES),
        point_state_transform=lambda state, points: (points, torch.eye(2)))


class FaceNormal(torch.nn.Module):
    def forward(self, points):
        value = torch.zeros((len(points), 4), dtype=points.dtype, device=points.device)
        value[:, 0] = 2.  # Non-unit learned dual: the disk support needs ||lambda||.
        return value


def dune(horizon=0, budget=1):
    layer = object.__new__(DUNE)
    torch.nn.Module.__init__(layer)
    layer.T, layer.max_num, layer.nrmp_max_num = horizon, 100, budget
    layer.robot = SimpleNamespace(vertices=VERTICES)
    layer.G = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
    layer.h = torch.tensor([[2.], [.5], [2.], [.5]])
    layer.model = FaceNormal()
    return layer


def test_visible_surface_disk_is_prioritized_over_a_point_with_smaller_center_distance():
    # Actual buoy: center x=2.34, radius .3, physical hull gap=.04. Only the
    # far surface x=2.64 is visible/stored; its point-only gap is .64.
    # Disk radius 2*.3+.05 around that surface covers the whole known class.
    points = np.array([[2.64, 2.2], [0., 0.]])
    selected = select_obstacle_indices(points, None, np.zeros((3, 1)),
        VERTICES, .1, 1, point_radii=np.array([.65, 0.]))
    assert selected.tolist() == [0]


def test_duplicate_position_velocity_group_keeps_the_larger_disk_under_permutations():
    points = np.array([[2.64, 2.64], [0., 0.]])
    radii = np.array([0., .65])
    for order in (np.array([0, 1]), np.array([1, 0])):
        selected = select_obstacle_indices(points[:, order], None, np.zeros((3, 1)),
            VERTICES, .1, 1, groups=np.array([3, 3]), point_radii=radii[order])
        assert radii[order[selected]].tolist() == [.65]


def test_pan_slices_disk_velocity_and_group_in_the_same_column_order():
    host = flow_host(horizon=2)
    points = torch.tensor([[2.64, 2.2, 5.], [0., 0., 0.]])
    velocities = torch.tensor([[0., 1., -1.], [0., 0., 0.]])
    _, _, selected = PAN.generate_point_flow(host, torch.zeros((3, 3)), points,
        velocities, point_groups=np.array([7, 8, 9]), point_radii=np.array([.65, 0., 0.]))
    np.testing.assert_allclose(selected[-1].numpy(), [[2.64], [0.]], atol=1e-6)
    np.testing.assert_allclose(host.selected_point_radii, [.65])
    np.testing.assert_array_equal(host.selected_point_groups, [7])


def test_dune_uses_disk_clearance_for_prefix_and_dual_norm_for_learned_distance():
    layer = dune()
    points = torch.tensor([[2.64, 2.2], [0., 0.]])
    mu, lam, sorted_points = layer([points], [torch.eye(2)], [points],
        point_groups=np.array([7, 8]), point_radii=np.array([.65, 0.]))
    np.testing.assert_allclose(sorted_points[0][:, 0].numpy(), [2.64, 0.], atol=1e-6)
    assert float(layer.min_distance) == pytest.approx(2*(.64-.65), abs=1e-6)
    np.testing.assert_allclose(layer.nrmp_point_radii[0].cpu().numpy(), [.65, 0.])
    np.testing.assert_allclose(lam[0].numpy(), -layer.G.T @ mu[0].numpy())


def test_nrmp_adds_disk_support_to_fb_with_the_correct_sign_and_norm():
    layer = object.__new__(NRMP)
    torch.nn.Module.__init__(layer)
    layer.no_obs, layer.max_num, layer.T = False, 1, 1
    layer.h = dune().h
    mu = [torch.tensor([[2.], [0.], [0.], [0.]])]*2
    lam = [torch.tensor([[-2.], [0.]])]*2
    points = [torch.tensor([[2.64], [0.]])]*2
    baseline = layer.generate_coefficient_parameter_value(mu, lam, points)
    inflated = layer.generate_coefficient_parameter_value(mu, lam, points,
        point_radii_list=[torch.tensor([.65])]*2)
    np.testing.assert_allclose(inflated[0].numpy(), baseline[0].numpy())
    assert float(inflated[1]-baseline[1]) == pytest.approx(1.3, abs=1e-6)
    # At own translation=0, -fa*p-fb is the supported separation certificate.
    assert -float(inflated[1]) == pytest.approx(-.02, abs=1e-6)


def test_public_planner_forwards_optional_radii_and_legacy_zero_radii_still_solve():
    planner = neupan(receding=2, step_time=.1, ref_speed=1.,
        robot_kwargs=dict(kinematics='usv', length=4., width=1., max_speed=[4., 2.]),
        ipath_kwargs=dict(waypoints=[[0., 0., 0.], [10., 0., 0.]]),
        pan_kwargs=dict(iter_num=2, nrmp_max_num=0, dune_max_num=10), train_kwargs={})
    original, captured = planner.pan.forward, []
    def record(*args, **kwargs):
        captured.append(kwargs.get('point_radii'))
        return original(*args, **kwargs)
    planner.pan.forward = record
    state, points = np.zeros((6, 1)), np.array([[3.], [0.]])
    planner(state, points, point_radii=np.array([.65]))
    np.testing.assert_allclose(captured[-1], [.65])
    action, _ = planner(state, points)
    assert np.isfinite(action).all()


def test_positive_disk_support_reaches_nrmp_through_the_actual_pan_dune_path():
    host = flow_host(budget=100, horizon=1)
    host.iter_num, host.iter_threshold, host.no_obs = 1, .1, False
    host.nrmp_max_num = 1
    host.dune_layer = dune(horizon=1)
    host.generate_point_flow = MethodType(PAN.generate_point_flow, host)
    host.stop_criteria = MethodType(PAN.stop_criteria, host)
    host.current_nom_values = [None]*4
    coefficient_host = object.__new__(NRMP)
    torch.nn.Module.__init__(coefficient_host)
    coefficient_host.no_obs, coefficient_host.max_num, coefficient_host.T = False, 1, 1
    coefficient_host.h = host.dune_layer.h
    received = []
    def nrmp(state, control, ref, speed, mu, lam, points, point_radii_list=None):
        assert point_radii_list is not None
        received.extend(point_radii_list)
        coefficients = coefficient_host.generate_coefficient_parameter_value(
            mu, lam, points, point_radii_list=point_radii_list)
        assert float(coefficients[1]) == pytest.approx(.02, abs=1e-6)
        return state, control, torch.zeros(1)
    host.nrmp_layer = nrmp
    state, control = torch.zeros((3, 2)), torch.zeros((2, 1))
    PAN.forward(host, state, control, state, torch.zeros(1),
        torch.tensor([[2.64, 2.2], [0., 0.]]),
        point_groups=np.array([7, 8]), point_radii=np.array([.65, 0.]))
    assert len(received) == 2
    for radii in received:
        np.testing.assert_allclose(radii.cpu().numpy(), [.65, 0.])


def test_twice_known_class_radius_covers_any_visible_surface_point():
    from neupan.obstacles import signed_hull_distances
    center, physical_radius, padding = np.array([[2.34], [.2]]), .3, .05
    angles = np.linspace(0., 2*np.pi, 64, endpoint=False)
    visible_points = center+physical_radius*np.vstack((np.cos(angles), np.sin(angles)))
    actual_gap = signed_hull_distances(center, VERTICES)[0]-physical_radius
    conservative = signed_hull_distances(visible_points, VERTICES)-(2*physical_radius+padding)
    assert np.all(conservative <= actual_gap-padding+1e-10)


@pytest.mark.parametrize('invalid', [np.array([-.1]), np.array([np.nan]), np.array([1., 2.])])
def test_invalid_disk_metadata_is_rejected(invalid):
    with pytest.raises(ValueError, match='radii'):
        select_obstacle_indices(np.array([[3.], [0.]]), None, np.zeros((3, 1)),
            VERTICES, .1, 1, point_radii=invalid)
