"""Check the planar projection against gz-sim 8.15's plugin force convention."""
import numpy as np
import pytest

from neupan.robot import robot


def vessel(**kwargs):
    return robot(kinematics='usv', length=3., width=2., mass=162.2,
                 inertia_z=541.73, center_of_mass_x=-.7009,
                 center_of_mass_y=-.00012, quad_damping=[0., 0., 0.], **kwargs)


def test_gazebo_legacy_matches_plugin_planar_wrench():
    hull = vessel(added_mass_coriolis='gazebo_legacy')
    rigid = vessel(added_mass=[0., 0., 0.])
    # Nonzero u, v and r are essential: a straight step cannot identify this.
    state = np.array([0., 0., .4, 1.2, -.3, .2]).reshape(6, 1)
    nu = np.array([1.2, -.3, 0., 0., 0., .2])
    xdot, ydot, _ = hull.added_mass
    # HydrodynamicsUtils.hh buildCoriolisMatrix; Hydrodynamics.cc negates
    # both kCmatVec and the final wrench, leaving +Cmat*state on the body.
    plugin_c = np.zeros((6, 6))
    plugin_c[0, 5], plugin_c[1, 5] = ydot*nu[1], -xdot*nu[0]
    plugin_c[5, 0], plugin_c[5, 1] = -ydot*nu[1], xdot*nu[0]
    rigid_accel = rigid.usv_dynamics_np(state, np.zeros((2, 1)))[0][3:]
    expected = rigid.mass_matrix @ rigid_accel + (plugin_c @ nu)[[0, 1, 5], None]
    actual = hull.mass_matrix @ hull.usv_dynamics_np(state, np.zeros((2, 1)))[0][3:]
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    # Changing Coriolis convention must not change the effective inertia.
    np.testing.assert_array_equal(hull.mass_matrix, vessel().mass_matrix)
    assert abs((state[3:].T @ actual).item()) < 1e-10


@pytest.mark.parametrize('convention', ['fossen', 'gazebo_legacy'])
def test_coriolis_conventions_have_consistent_state_jacobian(convention):
    hull = vessel(added_mass_coriolis=convention)
    state = np.array([0., 0., .7, 1.3, -.4, .2]).reshape(6, 1)
    thrust = np.array([[30.], [-20.]])
    _, jacobian, _ = hull.usv_dynamics_np(state, thrust)
    eps = 1e-6
    numerical = np.column_stack([
        ((hull.usv_dynamics_np(state+np.eye(6)[:, i:i+1]*eps, thrust)[0]
          - hull.usv_dynamics_np(state-np.eye(6)[:, i:i+1]*eps, thrust)[0])/(2*eps)).ravel()
        for i in range(6)])
    np.testing.assert_allclose(jacobian, numerical, rtol=1e-6, atol=1e-8)


def test_unknown_added_mass_coriolis_is_rejected():
    with pytest.raises(ValueError, match='added_mass_coriolis'):
        vessel(added_mass_coriolis='typo')
