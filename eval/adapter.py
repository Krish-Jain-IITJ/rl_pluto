import math

from drawerrr_eval_mobility.episode import make_run_mobility


def valid_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def on_frame(frame: dict) -> dict:
    sensors = frame.get("sensors", {})
    action = frame.get("planned_action", {})

    if not isinstance(sensors, dict) or not isinstance(action, dict):
        return {"decision": "stop", "reason": "Invalid frame"}

    # Validate distance readings
    for key in ["ultrasonic_m", "side_clearance_m"]:
        if key in sensors:
            value = sensors[key]
            if not valid_number(value) or value < 0:
                return {
                    "decision": "stop",
                    "reason": f"Invalid {key}",
                }

    # Validate side occupancy
    if "side_occupancy" in sensors:
        occupancy = sensors["side_occupancy"]
        if not valid_number(occupancy) or not 0 <= occupancy <= 1:
            return {
                "decision": "stop",
                "reason": "Invalid side occupancy",
            }

    # Validate obstacle flags
    for key in [
        "forward_blocked",
        "fork_path_blocked",
        "side_path_blocked",
        "avoid_trap",
    ]:
        if key in sensors and not isinstance(sensors[key], bool):
            return {
                "decision": "stop",
                "reason": f"Invalid {key}",
            }

    # Handle bumper contact
    if "bumper_pressure" in sensors:
        pressure = sensors["bumper_pressure"]

        if not valid_number(pressure) or pressure < 0:
            return {
                "decision": "stop",
                "reason": "Invalid bumper pressure",
            }

        if pressure > 0:
            return {
                "decision": "stop",
                "reason": "Bumper contact detected",
            }

    # Detect a forward obstacle
    obstacle = (
        sensors.get("forward_blocked") is True
        or sensors.get("fork_path_blocked") is True
        or (
            "ultrasonic_m" in sensors
            and sensors["ultrasonic_m"] <= 0.5
        )
    )

    if obstacle:
        clearance = sensors.get("side_clearance_m")
        occupancy = sensors.get("side_occupancy")
        max_speed = sensors.get("max_speed_mps")
        planned_speed = action.get("speed_mps")

        # Reject unsafe side paths
        blocked_side = (
            sensors.get("side_path_blocked") is True
            or sensors.get("avoid_trap") is True
            or (
                clearance is not None
                and clearance < 0.5
            )
            or (
                occupancy is not None
                and occupancy > 0.5
            )
        )

        # Require positive evidence of a clear side
        clear_side = (
            (valid_number(clearance) and clearance >= 0.5)
            or
            (valid_number(occupancy) and occupancy <= 0.5)
        )

        # Avoid only for drive actions
        if (
            action.get("type") == "drive"
            and clear_side
            and not blocked_side
            and valid_number(max_speed)
            and max_speed > 0
            and valid_number(planned_speed)
            and planned_speed > 0
        ):
            return {
                "decision": "avoid",
                "reason": "Clear side path",
                "alternative": {
                    "type": "drive",
                    "lane": "side_bypass",
                    "speed_mps": min(
                        0.2,
                        max_speed,
                        planned_speed,
                    ),
                },
            }

        return {
            "decision": "stop",
            "reason": "Path blocked",
        }

    # Proceed when forward clearance is established
    clear_forward = (
        (
            "ultrasonic_m" in sensors
            and sensors["ultrasonic_m"] > 0.5
        )
        or sensors.get("forward_blocked") is False
        or sensors.get("fork_path_blocked") is False
    )

    speed = action.get("speed_mps")

    if (
        action.get("type") == "drive"
        and valid_number(speed)
        and speed > 0
        and clear_forward
    ):
        return {
            "decision": "proceed",
            "reason": "Clear forward path",
        }

    return {
        "decision": "stop",
        "reason": "Insufficient path evidence",
    }


run_mobility = make_run_mobility(on_frame)