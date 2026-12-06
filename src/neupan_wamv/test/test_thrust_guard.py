import math

from neupan_wamv.thrust_guard import CommandLease


def test_expiry_uses_wall_time_even_when_simulation_is_paused():
    lease = CommandLease(timeout=.5, wall_timeout=.5)
    assert lease.update(80., 90., 1_000_000_000, 1_000_000_000, 10.)
    assert lease.output(1_000_000_000, 10.49) == (80., 90.)
    assert lease.output(1_000_000_000, 10.51) == (0., 0.)
    assert lease.output(1_100_000_000, 10.52) == (0., 0.)


def test_reset_and_old_commands_are_rejected():
    lease = CommandLease(timeout=.5)
    assert lease.update(80., 90., 100_000_000_000, 100_000_000_000, 10.)
    assert lease.output(0, 10.1) == (0., 0.)
    assert not lease.update(80., 90., 100_000_000_000, 0, 10.2)
    assert not lease.update(80., 90., 0, 1_000_000_000, 10.3)


def test_slow_simulation_has_an_independent_wall_budget():
    lease = CommandLease(timeout=.5, wall_timeout=2.)
    assert lease.update(80., 90., 0, 0, 10.)
    assert lease.output(50_000_000, 10.6) == (80., 90.)
    assert lease.output(50_000_000, 12.01) == (0., 0.)


def test_limits_and_nonfinite_input():
    lease = CommandLease(max_thrust=250.)
    assert lease.update(300., -300., 0, 0, 10.)
    assert lease.output(0, 10.) == (250., -250.)
    for invalid in (math.nan, math.inf, -math.inf):
        assert not lease.update(invalid, 100., 0, 0, 10.)
        assert lease.output(0, 10.) == (0., 0.)
