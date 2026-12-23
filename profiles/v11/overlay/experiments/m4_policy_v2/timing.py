"""A conservative local timing envelope for the two existing M4 routes."""
import math
from time import monotonic


class TimingGuard:
    def __init__(self):
        self.slow_until = 0.0

    def adapt(self, observation, parameters):
        n = observation.get("decoded_frames")
        local = parameters["local_envelope"]
        if not n or not local["min_frames"] <= n <= local["max_frames"]:
            return parameters, "legacy"
        # A slow prefix matters even after switching to another practice on this device.
        # Use no user identity, outcome or future duration. Expire the load signal.
        observed = observation.get("observed_tool_seconds", {})
        pose = observed.get("pose.extract")
        now = monotonic()
        if pose is not None:
            if not math.isfinite(pose) or pose < 0:
                raise ValueError("M4_INVALID_OBSERVATION")
            if pose > local["cost_model"]["pose.extract"]["upper_seconds"]:
                self.slow_until = now + local["cooldown_seconds"]
            elif pose > 0:
                self.slow_until = 0.0
        if now < self.slow_until:
            return parameters, "slow-prefix"
        return dict(parameters, cost_model=local["cost_model"]), "local"

    def decide(self, choose, observation, parameters):
        active, mode = self.adapt(observation, parameters)
        result = choose(observation, active)
        result["audit"]["timing_profile"] = mode
        return result
