"""Adaptive control and sensor-feedback utilities for smooth teleoperation & shared autonomy.

Combines:
1. Reference-model smoothing (2nd-order / exponential velocity shaping) to eliminate step-jerk.
2. Sensor-based EE velocity estimation from TF feedback with low-pass noise filtering.
3. Bounded Model Reference Adaptive Control (MRAC with sigma-modification) to compensate
   for payload mass, friction, and latency perturbations without oscillating.
4. Confidence/disagreement-based adaptive autonomy arbitration for the shared-autonomy copilot.
"""
import math
import time


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


class AdaptiveVelocityController:
    """MRAC-based adaptive velocity shaper using live end-effector TF sensor feedback."""

    def __init__(
        self,
        tau_ref: float = 0.06,
        gamma: float = 0.5,
        sigma: float = 0.8,
        k_fb: float = 0.10,
        k_bounds=(0.75, 1.45),
        vel_filter_alpha: float = 0.25,
    ):
        self.tau_ref = tau_ref
        self.gamma = gamma
        self.sigma = sigma
        self.k_fb = k_fb
        self.k_min, self.k_max = k_bounds
        self.vel_filter_alpha = vel_filter_alpha

        self._prev_pos = None
        self._prev_tf_time = None
        self._v_meas = [0.0, 0.0, 0.0]
        self._v_ref = [0.0, 0.0, 0.0]
        self._k_adapt = [1.0, 1.0, 1.0]

    def reset(self):
        self._prev_pos = None
        self._prev_tf_time = None
        self._v_meas = [0.0, 0.0, 0.0]
        self._v_ref = [0.0, 0.0, 0.0]
        self._k_adapt = [1.0, 1.0, 1.0]

    def update(self, cmd_lin, ee_pos, dt: float, max_speed: float = 0.25):
        """Shape commanded linear velocity (vx, vy, vz) using EE position feedback.

        Args:
            cmd_lin: Desired (vx, vy, vz) in m/s.
            ee_pos: Current (x, y, z) from TF sensor feedback, or None.
            dt: Elapsed time in seconds.
            max_speed: Safety speed cap in m/s.

        Returns:
            (vx_out, vy_out, vz_out) smoothed and adaptively compensated twist.
        """
        dt = _clamp(dt, 0.005, 0.1)
        now_t = time.monotonic()

        # 1. Estimate & filter actual EE velocity ONLY when TF pose actually updates
        if ee_pos is not None:
            if self._prev_pos is not None and self._prev_tf_time is not None:
                moved = any(abs(ee_pos[i] - self._prev_pos[i]) > 1e-6 for i in range(3))
                tf_dt = now_t - self._prev_tf_time
                if moved and tf_dt >= 0.005:
                    a = self.vel_filter_alpha
                    for i in range(3):
                        raw_v = (ee_pos[i] - self._prev_pos[i]) / tf_dt
                        if abs(raw_v) < 1.0:
                            self._v_meas[i] = (1.0 - a) * self._v_meas[i] + a * raw_v
                    self._prev_pos = (ee_pos[0], ee_pos[1], ee_pos[2])
                    self._prev_tf_time = now_t
                elif tf_dt > 0.15:
                    # No TF change for >150ms -> robot is stationary
                    self._v_meas = [0.0, 0.0, 0.0]
                    self._prev_pos = (ee_pos[0], ee_pos[1], ee_pos[2])
                    self._prev_tf_time = now_t
            else:
                self._prev_pos = (ee_pos[0], ee_pos[1], ee_pos[2])
                self._prev_tf_time = now_t

        # 2. Smooth reference model velocity toward desired command
        alpha_ref = _clamp(dt / max(self.tau_ref, 1e-3), 0.0, 1.0)
        for i in range(3):
            self._v_ref[i] += alpha_ref * (cmd_lin[i] - self._v_ref[i])

        # Clean stop when commanded zero and reference has decayed
        cmd_mag = math.sqrt(sum(c * c for c in cmd_lin))
        ref_mag = math.sqrt(sum(r * r for r in self._v_ref))
        if cmd_mag < 1e-4 and ref_mag < 0.004:
            self._v_ref = [0.0, 0.0, 0.0]
            # Slowly relax adaptive gains toward 1.0 while idle
            for i in range(3):
                self._k_adapt[i] += _clamp(self.sigma * dt, 0.0, 1.0) * (1.0 - self._k_adapt[i])
            return (0.0, 0.0, 0.0)

        # 3. Bounded MIT-rule MRAC update + feedback compensation
        out = [0.0, 0.0, 0.0]
        for i in range(3):
            err = self._v_ref[i] - self._v_meas[i]
            if abs(self._v_ref[i]) > 0.02 and ee_pos is not None:
                dk = self.gamma * err * self._v_ref[i] - self.sigma * (self._k_adapt[i] - 1.0)
                self._k_adapt[i] = _clamp(self._k_adapt[i] + dk * dt, self.k_min, self.k_max)
            out[i] = self._k_adapt[i] * self._v_ref[i] + (self.k_fb * err if ee_pos is not None else 0.0)

        # 4. Enforce speed cap
        out_mag = math.sqrt(sum(v * v for v in out))
        if out_mag > max_speed and out_mag > 1e-6:
            s = max_speed / out_mag
            out = [v * s for v in out]

        return (out[0], out[1], out[2])


class AdaptiveArbitrator:
    """Adjusts copilot autonomy level (alpha) online based on human-policy agreement."""

    def __init__(self, base_alpha: float = 0.5, min_ratio: float = 0.2, rate: float = 3.0):
        self.base_alpha = _clamp(base_alpha, 0.0, 1.0)
        self.min_ratio = min_ratio
        self.rate = rate
        self.effective_alpha = self.base_alpha

    def set_base_alpha(self, alpha: float):
        self.base_alpha = _clamp(alpha, 0.0, 1.0)
        self.effective_alpha = self.base_alpha

    def update(self, v_human, v_auto, dt: float) -> float:
        """Return effective alpha in [base_alpha * min_ratio, base_alpha]."""
        dt = _clamp(dt, 0.005, 0.1)
        h_mag = math.sqrt(sum(x * x for x in v_human[:3]))
        a_mag = math.sqrt(sum(x * x for x in v_auto[:3]))

        if h_mag < 1e-3 or a_mag < 1e-3:
            target = self.base_alpha
        else:
            dot = sum(h * a for h, a in zip(v_human[:3], v_auto[:3]))
            cos_sim = dot / (h_mag * a_mag)
            # cos_sim in [-1, 1] -> map [-0.5, 0.5] smoothly to [min_ratio, 1.0]
            agreement = _clamp((cos_sim + 0.5) / 1.0, self.min_ratio, 1.0)
            target = self.base_alpha * agreement

        self.effective_alpha += _clamp(self.rate * dt, 0.0, 1.0) * (target - self.effective_alpha)
        return self.effective_alpha
