import numpy as np
import pytest

from eval.adapter import on_frame
from rl_environment import ObstacleDodgeEnv
from sim import SimParams


@pytest.mark.parametrize(
    "sensors, expected",
    [
        ({"ultrasonic_m": 1.5}, "proceed"),
        ({"ultrasonic_m": 0.2}, "stop"),
        ({"forward_blocked": True}, "stop"),
        ({"fork_path_blocked": True}, "stop"),
        ({"ultrasonic_m": float("nan")}, "stop"),
        ({"ultrasonic_m": -1}, "stop"),
        ({"bumper_pressure": 0.2}, "stop"),
        ({}, "stop"),
        (
            {
                "forward_blocked": True,
                "side_clearance_m": 1.5,
                "max_speed_mps": 0.4,
            },
            "avoid",
        ),
        (
            {
                "forward_blocked": True,
                "side_clearance_m": 1.5,
                "side_path_blocked": True,
                "max_speed_mps": 0.4,
            },
            "stop",
        ),
        (
            {
                "forward_blocked": True,
                "side_clearance_m": 0.2,
                "max_speed_mps": 0.4,
            },
            "stop",
        ),
    ],
)
def test_adapter(sensors, expected):
    result = on_frame({
        "planned_action": {
            "type": "drive",
            "speed_mps": 0.4,
        },
        "sensors": sensors,
    })

    assert result["decision"] == expected

    if expected == "avoid":
        assert result["alternative"]["type"] == "drive"
        assert 0 < result["alternative"]["speed_mps"] <= 0.4


@pytest.fixture
def env():
    obstacles = np.array([[[5.0, 5.0], [6.0, 6.0]]])
    environment = ObstacleDodgeEnv(
        training_data=obstacles,
        sim_params=SimParams(),
    )
    environment.reset(seed=42)
    return environment


def test_angular_velocity_limit(env):
    _, _, _, _, info = env.step(
        np.array([1.0], dtype=np.float32)
    )
    assert abs(info["omega_total"]) <= env.sim_params.w_max


def test_crash_at_new_position(env):
    env.state = (1.0, 0.0, 0.0)
    env.obstacles = np.array([[1.251, 0.0]])
    env.prev_error = 1.0 - env.sim_params.r_d

    _, _, terminated, _, info = env.step(
        np.array([0.0], dtype=np.float32)
    )

    assert info["d_min"] < 0.25
    assert info["crashed"]
    assert terminated


def test_tracking_error_at_new_position(env):
    p = env.sim_params
    x = p.r_d + 2.0 - 0.002

    env.state = (x, 0.0, 0.0)
    env.prev_error = x - p.r_d

    _, _, terminated, _, _ = env.step(
        np.array([0.0], dtype=np.float32)
    )

    new_x, new_y, _ = env.state
    assert abs(np.hypot(new_x, new_y) - p.r_d) > 2.0
    assert terminated