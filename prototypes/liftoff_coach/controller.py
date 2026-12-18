from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .speed_planner import DynamicSpeedPlanner, FlightContext, SpeedPlanner
from .telemetry import TelemetryFrame, quat_to_rot_matrix
from .track_builder import TrackProfile


def betaflight_stick_to_dps(stick: float, rc_rate: float = 1.0, expo: float = 0.0, super_rate: float = 0.80) -> float:
    """Standard Betaflight rates formula: stick [-1..1] -> angular rate in deg/s."""
    s = float(np.clip(stick, -1.0, 1.0))
    abs_s = abs(s)
    if expo > 0.0:
        s_exp = s * (abs_s ** 3 * expo + (1.0 - expo))
    else:
        s_exp = s
    rc_factor = 200.0 * rc_rate
    denom = max(1.0 - abs_s * super_rate, 0.05)
    return (rc_factor * s_exp) / denom


def betaflight_dps_to_stick(target_dps: float, rc_rate: float = 1.0, expo: float = 0.0, super_rate: float = 0.80) -> float:
    """Invert Betaflight rates curve: desired deg/s -> exact stick command [-1..1]."""
    if abs(target_dps) < 1e-4:
        return 0.0
    sign = 1.0 if target_dps >= 0.0 else -1.0
    mag = abs(target_dps)
    if expo <= 1e-6:
        s = mag / (200.0 * rc_rate + mag * super_rate)
        return float(sign * min(s, 1.0))
    lo, hi = 0.0, 1.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if betaflight_stick_to_dps(mid, rc_rate, expo, super_rate) < mag:
            lo = mid
        else:
            hi = mid
    return float(sign * 0.5 * (lo + hi))


@dataclass
class ControllerParams:
    """Tunable parameters for the configurable Liftoff autopilot / coach."""

    flight_mode: str = "acro"        # "acro" (rate sticks) or "level" (angle sticks)
    speed_scale: float = 1.0         # 1.0 = full AUTO dynamic physics; <1.0 = softer beginner pace ceiling above v_min
    assist_level: float = 0.5        # 0.0 (pure coach) .. 1.0 (full autopilot mix for vJoy)
    hover_throttle: float = 0.52     # Calibrated at liftoff (~0.52 for BeeBrainBL, ~0.32 for 5")
    auto_hover: bool = False         # Disabled noisy ay-estimator; liftoff capture + alt I-term is rock-solid
    ki_alt: float = 0.06             # Smooth altitude integral trim
    min_alt_m: float = 0.45          # Safety altitude floor (never target lower than 0.45m!)
    lookahead_sec: float = 0.55      # Seconds ahead along the spline to aim
    min_lookahead_m: float = 1.4     # Minimum lookahead distance in meters
    max_lookahead_m: float = 6.0     # Maximum lookahead distance in meters

    # Outer position/velocity loop (tight centerline tracking + curvature feedforward + rock-solid altitude)
    kp_pos: float = 1.5              # Lookahead position gain (m -> m/s^2)
    kp_cte: float = 2.2              # Direct orthogonal cross-track spring -> dead-center gate tracking!
    kv_vel: float = 1.7              # Horizontal velocity damping gain
    curvature_ff: float = 0.45       # Centripetal turn feedforward (0..1) using actual speed^2 * kappa
    kp_alt: float = 2.4              # Crisp vertical altitude gain (m -> m/s^2)
    kv_alt: float = 3.2              # Strong vertical damping -> zero floor/ceiling overshoot!
    max_tilt_deg: float = 40.0       # Safe tilt cap (40 deg micro, 50 deg 5" quad)

    # Middle attitude->rate loop (for Acro mode)
    k_angle_dps: float = 4.5         # deg attitude error -> deg/s desired angular rate (tau ~ 0.22s)
    k_yaw_dps: float = 2.6           # deg heading error -> deg/s desired yaw rate
    max_rate_dps: float = 180.0      # Cap on commanded pitch/roll rate (deg/s)
    max_yaw_dps: float = 140.0       # Cap on commanded yaw rate (deg/s)
    angle_deadzone_deg: float = 0.0  # 0.0 for closed-loop autopilot (use 2.5 only in visual overlay!)

    # Level-mode angle limit (matches Liftoff levelAngleLimit=60)
    level_angle_limit_deg: float = 60.0

    # Active Betaflight rates (matches [Copy] BeeBrainBL: 1.00 / 0.00 / 0.80)
    rc_rate: float = 1.00
    expo: float = 0.00
    super_rate: float = 0.80
    yaw_rc_rate: float = 1.00
    yaw_expo: float = 0.00
    yaw_super_rate: float = 0.75

    # Visual / output smoothing (0.30 = gentle glide)
    stick_ema_alpha: float = 0.30

    # Stick signs (standard physical Mode 2: +right, +fwd)
    pitch_sign: float = 1.0
    roll_sign: float = 1.0
    yaw_sign: float = 1.0


@dataclass
class GuidanceOutput:
    """Computed autopilot recommendation and diagnostic metrics for one frame."""

    progress_idx: int
    progress_pct: float
    cross_track_err_m: float
    alt_err_m: float
    target_speed_ms: float
    current_speed_ms: float
    recommended_sticks: np.ndarray   # [throttle(0..1), yaw(-1..1), pitch(-1..1), roll(-1..1)]
    raw_sticks: np.ndarray           # Unfiltered autopilot sticks (for 60Hz vJoy closed loop)
    mixed_sticks: np.ndarray         # Blended pilot + autopilot sticks via assist_level
    desired_rates_dps: np.ndarray    # [pitch_dps, roll_dps, yaw_dps]
    hint_text: str
    speed_reason: str = "open"       # Live limiting factor from SpeedPlanner ("open", "corner", "tight", "flow", "brake")


def _wrap_angle_rad(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class AutopilotController:
    """Geometric cascaded controller + smooth Acro/Level stick coach for Liftoff 3D tracks."""

    def __init__(
        self,
        track: TrackProfile,
        params: Optional[ControllerParams] = None,
        speed_planner: Optional[SpeedPlanner] = None,
    ) -> None:
        self.track = track
        self.params = params or ControllerParams()
        is_micro = self.params.max_lookahead_m <= 5.0
        self.speed_planner: SpeedPlanner = (
            speed_planner
            if speed_planner is not None
            else DynamicSpeedPlanner.create_default(track, is_micro=is_micro)
        )
        self._last_idx: Optional[int] = None
        self._ema_sticks: Optional[np.ndarray] = None
        self._learned_hover: float = float(self.params.hover_throttle)
        self._alt_int: float = 0.0
        self._prev_ts: Optional[float] = None
        self._prev_vy: Optional[float] = None

    def reset(self) -> None:
        self._last_idx = None
        self._ema_sticks = None
        self._alt_int = 0.0
        self._prev_ts = None
        self._prev_vy = None
        self.speed_planner.reset()

    def _find_closest_index(self, pos: np.ndarray) -> int:
        pts = self.track.positions
        n = len(pts)
        if self._last_idx is None:
            dists = np.linalg.norm(pts - pos, axis=1)
            idx = int(np.argmin(dists))
            self._last_idx = idx
            return idx

        window_back = 12
        window_fwd = 45
        if self.track.closed_loop:
            indices = [(self._last_idx + offset) % n for offset in range(-window_back, window_fwd + 1)]
        else:
            lo = max(0, self._last_idx - window_back)
            hi = min(n - 1, self._last_idx + window_fwd)
            indices = list(range(lo, hi + 1))

        sub_pts = pts[indices]
        dists = np.linalg.norm(sub_pts - pos, axis=1)
        best_local = int(np.argmin(dists))
        best_idx = indices[best_local]

        if dists[best_local] > 20.0:
            global_dists = np.linalg.norm(pts - pos, axis=1)
            best_idx = int(np.argmin(global_dists))

        self._last_idx = best_idx
        return best_idx

    def _index_ahead_by_distance(self, start_idx: int, dist_m: float) -> int:
        arc = self.track.arc_lengths
        n = len(arc)
        total = self.track.total_length
        target_s = arc[start_idx] + dist_m
        if self.track.closed_loop and total > 1e-3:
            target_s = target_s % total
            return int(np.searchsorted(arc, target_s, side="left")) % n
        if target_s >= total:
            return n - 1
        return int(np.searchsorted(arc, target_s, side="left"))

    @staticmethod
    def _apply_deadzone(val: float, dz: float) -> float:
        if abs(val) <= dz:
            return 0.0
        return math.copysign(abs(val) - dz, val)

    def compute(self, frame: TelemetryFrame) -> GuidanceOutput:
        p = self.params
        idx = self._find_closest_index(frame.pos)
        progress_pct = 100.0 * (self.track.arc_lengths[idx] / max(self.track.total_length, 1e-3))

        closest_pos = self.track.positions[idx]
        cross_err = float(np.linalg.norm(frame.pos - closest_pos))
        # Apply safety altitude floor so drone never scrapes the floor near low finish gates
        target_y_now = max(float(closest_pos[1]), p.min_alt_m)
        alt_err = float(target_y_now - frame.pos[1])

        # Compute clean frame delta-t (reset dynamic speed S-curve automatically if drone resets in-game!)
        dt_ctrl = 0.0
        if self._prev_ts is not None:
            raw_dt = frame.timestamp - self._prev_ts
            if raw_dt < -0.5:
                self.speed_planner.reset()
            elif 0.002 < raw_dt < 0.25:
                dt_ctrl = raw_dt

        # Dynamic real-time speed planning (SOLID SpeedPlanner strategy: curvature + 3D clearance
        # + vertical slope + forward braking horizon + closed-loop alignment flow + S-curve jerk limit)
        is_micro = p.max_lookahead_m <= 5.0
        tangent_ahead_idx = self._index_ahead_by_distance(idx, 0.85 if is_micro else 2.8)
        speed_ctx = FlightContext(
            idx=idx,
            frame=frame,
            cross_track_err_m=cross_err,
            alt_err_m=alt_err,
            horizon_min_speed_ms=0.0,
            path_tangent_ahead=self.track.tangents[tangent_ahead_idx],
            pace_scale=p.speed_scale,
            dt=dt_ctrl,
        )
        speed_dec = self.speed_planner.compute_target_speed(speed_ctx)
        v_target_mag = speed_dec.target_speed_ms

        lookahead_m = float(
            np.clip(
                max(frame.speed, v_target_mag) * p.lookahead_sec,
                p.min_lookahead_m,
                p.max_lookahead_m,
            )
        )
        # Shorten lookahead right inside ultra-tight precision gates so drone tracks the centerline dead-on
        if min(speed_dec.raw_envelope_ms, speed_dec.horizon_min_ms) < (2.2 if is_micro else 6.0):
            lookahead_m = min(lookahead_m, 0.70 if is_micro else 2.8)
        tgt_idx = self._index_ahead_by_distance(idx, lookahead_m)
        p_target = self.track.positions[tgt_idx].copy()
        p_target[1] = max(float(p_target[1]), p.min_alt_m)
        t_now = self.track.tangents[idx]
        t_target = self.track.tangents[tgt_idx]
        v_target_vec = t_target * v_target_mag

        # Direct orthogonal cross-track error vector (eliminates corner-cutting through gates!)
        err_now = closest_pos - frame.pos
        t_horiz = np.array([t_now[0], 0.0, t_now[2]], dtype=np.float64)
        th_norm = float(np.linalg.norm(t_horiz))
        if th_norm > 1e-4:
            t_horiz /= th_norm
            err_now_h = np.array([err_now[0], 0.0, err_now[2]], dtype=np.float64)
            cte_vec = err_now_h - float(np.dot(err_now_h, t_horiz)) * t_horiz
        else:
            cte_vec = np.array([err_now[0], 0.0, err_now[2]], dtype=np.float64)

        # Centripetal curvature feedforward using ACTUAL speed^2 * kappa (never over-banks when accelerating!)
        a_ff = np.zeros(3, dtype=np.float64)
        v_ff = min(frame.speed, v_target_mag)
        if p.curvature_ff > 0.0 and v_ff > 0.8:
            ds_ff = 0.85 if p.max_lookahead_m <= 5.0 else 2.2
            ff_idx = self._index_ahead_by_distance(idx, ds_ff)
            t_ff = self.track.tangents[ff_idx]
            dt_ds = (t_ff - t_now) / max(ds_ff, 0.3)
            a_ff_raw = p.curvature_ff * (v_ff ** 2) * dt_ds
            a_ff_raw[1] = 0.0
            ff_norm = float(np.linalg.norm(a_ff_raw))
            ff_cap = 0.45 * 9.81 * math.tan(math.radians(p.max_tilt_deg))
            if ff_norm > ff_cap and ff_norm > 1e-6:
                a_ff_raw *= ff_cap / ff_norm
            a_ff = a_ff_raw

        # Blend local altitude (80%) + lookahead altitude (20%) and use cascaded vertical velocity tracking
        # (fast crisp descent into low gates like G6 under the horse with ZERO molasses lag!)
        y_ref = 0.80 * target_y_now + 0.20 * float(p_target[1])
        vy_ref = float(t_now[1]) * v_target_mag
        vy_des = float(np.clip(vy_ref + p.kp_alt * (y_ref - frame.pos[1]), -1.9, 2.4))
        a_alt = p.kv_alt * (vy_des - frame.vel[1])

        pos_err = p_target - frame.pos
        vel_err = v_target_vec - frame.vel
        a_des = np.array(
            [
                p.kp_pos * pos_err[0] + p.kp_cte * cte_vec[0] + p.kv_vel * vel_err[0] + a_ff[0],
                a_alt,
                p.kp_pos * pos_err[2] + p.kp_cte * cte_vec[2] + p.kv_vel * vel_err[2] + a_ff[2],
            ],
            dtype=np.float64,
        )

        # Crisp vertical acceleration limits (strong catch & fast dive into low overhangs without overshoot)
        a_des[1] = float(np.clip(a_des[1], -4.5, 7.5))

        g = 9.81
        a_horiz = np.array([a_des[0], 0.0, a_des[2]], dtype=np.float64)
        a_horiz_max = g * math.tan(math.radians(p.max_tilt_deg))
        horiz_norm = float(np.linalg.norm(a_horiz))
        if horiz_norm > a_horiz_max and horiz_norm > 1e-6:
            scale = a_horiz_max / horiz_norm
            a_des[0] *= scale
            a_des[2] *= scale

        t_des_world = a_des + np.array([0.0, g, 0.0], dtype=np.float64)
        # Keep positive vertical component for attitude direction (u_des_world), while allowing low throttle!
        t_att_world = t_des_world.copy()
        t_att_world[1] = max(t_att_world[1], 3.5)
        u_des_world = t_att_world / max(float(np.linalg.norm(t_att_world)), 1e-6)

        R = quat_to_rot_matrix(frame.quat)
        u_body = R.T @ u_des_world  # [right, up, fwd]

        # Online hover_throttle self-calibration from real vertical acceleration
        current_up = R @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
        dt = 0.0
        if self._prev_ts is not None and self._prev_vy is not None:
            dt = frame.timestamp - self._prev_ts
            if 0.005 < dt < 0.2:
                ay_real = (frame.vel[1] - self._prev_vy) / dt
                # Update hover estimate only when genuinely airborne & moving (not resting on a 1m launch table!)
                if (
                    p.auto_hover
                    and frame.pos[1] > 0.35
                    and frame.speed > 0.5
                    and current_up[1] > 0.70
                    and 0.12 < frame.sticks[0] < 0.85
                    and abs(ay_real) < 12.0
                    and abs(frame.vel[1]) < 4.5
                ):
                    denom = max(ay_real + g, 1.5)
                    hover_sample = float(frame.sticks[0]) * math.sqrt((g * float(current_up[1])) / denom)
                    if 0.10 <= hover_sample <= 0.65:
                        self._learned_hover = 0.96 * self._learned_hover + 0.04 * hover_sample
                # Conditional altitude integral + slow battery-sag hover adaptation:
                # Only update when genuinely airborne (never wind up while waiting stationary on the spawn pad!)
                if frame.sticks[0] > 0.15 and (frame.speed > 0.15 or abs(frame.vel[1]) > 0.10):
                    if alt_err * self._alt_int < 0.0:
                        self._alt_int *= max(0.0, 1.0 - 8.0 * dt)
                    elif abs(alt_err) < 0.30 and abs(frame.vel[1]) < 0.45:
                        self._alt_int = float(np.clip(self._alt_int + alt_err * dt * p.ki_alt, -0.035, 0.055))
                    # Slow hover trim tracks 1S battery voltage sag over multi-minute flights
                    if current_up[1] > 0.80 and abs(frame.vel[1]) < 0.45 and abs(alt_err) < 0.45:
                        self._learned_hover = float(np.clip(self._learned_hover + 0.018 * alt_err * dt, 0.24, 0.72))
            elif dt < -0.5:
                # Drone reset in-game
                self._alt_int = 0.0
                self._last_idx = None
                self._ema_sticks = None
        self._prev_ts = frame.timestamp
        self._prev_vy = float(frame.vel[1])

        pitch_err_deg = math.degrees(math.atan2(float(u_body[2]), float(u_body[1])))
        roll_err_deg = math.degrees(math.atan2(float(u_body[0]), float(u_body[1])))

        # Decoupled horizontal-plane yaw error
        nose_world = R @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        cur_yaw = math.atan2(float(nose_world[0]), float(nose_world[2]))
        tgt_yaw = math.atan2(float(t_target[0]), float(t_target[2]))
        yaw_err_deg = math.degrees(_wrap_angle_rad(tgt_yaw - cur_yaw))

        dz = p.angle_deadzone_deg
        pe = self._apply_deadzone(pitch_err_deg, dz)
        re = self._apply_deadzone(roll_err_deg, dz)
        ye = self._apply_deadzone(yaw_err_deg, dz * 1.5)

        if p.flight_mode.lower() == "level":
            cy, sy = math.cos(cur_yaw), math.sin(cur_yaw)
            u_fwd_h = sy * u_des_world[0] + cy * u_des_world[2]
            u_right_h = cy * u_des_world[0] - sy * u_des_world[2]
            des_pitch_deg = math.degrees(math.atan2(float(u_fwd_h), float(u_des_world[1])))
            des_roll_deg = math.degrees(math.atan2(float(u_right_h), float(u_des_world[1])))
            lim = max(p.level_angle_limit_deg, 15.0)
            pitch_cmd = float(np.clip(p.pitch_sign * (des_pitch_deg / lim), -0.78, 0.78))
            roll_cmd = float(np.clip(p.roll_sign * (des_roll_deg / lim), -0.78, 0.78))
            yaw_dps = float(np.clip(p.k_yaw_dps * ye, -p.max_yaw_dps, p.max_yaw_dps))
            yaw_cmd = p.yaw_sign * betaflight_dps_to_stick(yaw_dps, p.yaw_rc_rate, p.yaw_expo, p.yaw_super_rate)
            des_rates = np.array([0.0, 0.0, yaw_dps], dtype=np.float64)
        else:
            pitch_dps = float(np.clip(p.k_angle_dps * pe, -p.max_rate_dps, p.max_rate_dps))
            roll_dps = float(np.clip(p.k_angle_dps * re, -p.max_rate_dps, p.max_rate_dps))
            yaw_dps = float(np.clip(p.k_yaw_dps * ye, -p.max_yaw_dps, p.max_yaw_dps))

            pitch_cmd = p.pitch_sign * betaflight_dps_to_stick(pitch_dps, p.rc_rate, p.expo, p.super_rate)
            roll_cmd = p.roll_sign * betaflight_dps_to_stick(roll_dps, p.rc_rate, p.expo, p.super_rate)
            yaw_cmd = p.yaw_sign * betaflight_dps_to_stick(yaw_dps, p.yaw_rc_rate, p.yaw_expo, p.yaw_super_rate)
            des_rates = np.array([pitch_dps, roll_dps, yaw_dps], dtype=np.float64)

        # Throttle projection along current body-up axis (crisp vertical authority + floor-catch guard!)
        if current_up[1] < 0.25:
            throttle_cmd = 0.06
        else:
            # Linearized thrust sensitivity around hover: +1 m/s^2 vertical acc ~ +0.052 throttle
            tilt_comp = (1.0 / max(float(current_up[1]), 0.55) - 1.0) * 0.24
            base_thr = self._learned_hover + 0.052 * float(a_des[1]) + tilt_comp
            min_air_thr = max(0.22, self._learned_hover - 0.11)
            throttle_cmd = float(np.clip(base_thr + self._alt_int, min_air_thr, 0.88))

        raw = np.array([throttle_cmd, yaw_cmd, pitch_cmd, roll_cmd], dtype=np.float64)

        alpha = float(np.clip(p.stick_ema_alpha, 0.05, 1.0))
        if self._ema_sticks is None:
            self._ema_sticks = raw.copy()
        else:
            self._ema_sticks = (1.0 - alpha) * self._ema_sticks + alpha * raw
        rec = self._ema_sticks.copy()

        a = float(np.clip(p.assist_level, 0.0, 1.0))
        mixed = (1.0 - a) * frame.sticks + a * raw

        hint = self._build_hint(alt_err, roll_err_deg, yaw_err_deg, frame.speed, v_target_mag, cross_err, current_up[1])

        return GuidanceOutput(
            progress_idx=idx,
            progress_pct=progress_pct,
            cross_track_err_m=cross_err,
            alt_err_m=alt_err,
            target_speed_ms=v_target_mag,
            current_speed_ms=frame.speed,
            recommended_sticks=rec,
            raw_sticks=raw,
            mixed_sticks=mixed,
            desired_rates_dps=des_rates,
            hint_text=hint,
            speed_reason=speed_dec.limiting_factor,
        )

    def compute_to_point(self, frame: TelemetryFrame, target_pos: np.ndarray, max_tilt_deg: float = 20.0) -> np.ndarray:
        """Safe closed-loop world-space hover/retreat controller supporting BOTH Level and Acro modes."""
        p = self.params
        diff = np.asarray(target_pos, dtype=np.float64) - frame.pos
        a_des = np.array(
            [
                2.0 * diff[0] - 1.5 * frame.vel[0],
                1.8 * diff[1] - 2.6 * frame.vel[1],
                2.0 * diff[2] - 1.5 * frame.vel[2],
            ],
            dtype=np.float64,
        )
        a_des[1] = float(np.clip(a_des[1], -2.5, 4.0))
        g = 9.81
        a_h = np.hypot(a_des[0], a_des[2])
        a_h_max = g * math.tan(math.radians(max_tilt_deg))
        if a_h > a_h_max and a_h > 1e-6:
            s = a_h_max / a_h
            a_des[0] *= s
            a_des[2] *= s

        t_att = np.array([a_des[0], max(a_des[1] + g, 4.0), a_des[2]], dtype=np.float64)
        u_des = t_att / max(float(np.linalg.norm(t_att)), 1e-6)
        R = quat_to_rot_matrix(frame.quat)
        current_up = R @ np.array([0.0, 1.0, 0.0], dtype=np.float64)

        if p.flight_mode.lower() == "level":
            nose = R @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
            yaw = math.atan2(float(nose[0]), float(nose[2]))
            cy, sy = math.cos(yaw), math.sin(yaw)
            u_fwd = sy * u_des[0] + cy * u_des[2]
            u_right = cy * u_des[0] - sy * u_des[2]
            lim = max(p.level_angle_limit_deg, 15.0)
            pitch_cmd = float(np.clip(p.pitch_sign * math.degrees(math.atan2(float(u_fwd), float(u_des[1]))) / lim, -0.45, 0.45))
            roll_cmd = float(np.clip(p.roll_sign * math.degrees(math.atan2(float(u_right), float(u_des[1]))) / lim, -0.45, 0.45))
        else:
            u_body = R.T @ u_des
            pe = math.degrees(math.atan2(float(u_body[2]), float(u_body[1])))
            re = math.degrees(math.atan2(float(u_body[0]), float(u_body[1])))
            p_dps = float(np.clip(p.k_angle_dps * pe, -p.max_rate_dps, p.max_rate_dps))
            r_dps = float(np.clip(p.k_angle_dps * re, -p.max_rate_dps, p.max_rate_dps))
            pitch_cmd = p.pitch_sign * betaflight_dps_to_stick(p_dps, p.rc_rate, p.expo, p.super_rate)
            roll_cmd = p.roll_sign * betaflight_dps_to_stick(r_dps, p.rc_rate, p.expo, p.super_rate)

        if current_up[1] < 0.25:
            thr_cmd = 0.06
        else:
            tilt_comp = (1.0 / max(float(current_up[1]), 0.60) - 1.0) * 0.22
            thr_cmd = float(np.clip(self._learned_hover + 0.038 * float(a_des[1]) + tilt_comp, 0.28, 0.72))
        return np.array([thr_cmd, 0.0, pitch_cmd, roll_cmd], dtype=np.float64)

    @staticmethod
    def _build_hint(
        alt_err: float,
        roll_err_deg: float,
        yaw_err_deg: float,
        speed: float,
        target_speed: float,
        cross_err: float,
        up_y: float,
    ) -> str:
        if up_y < 0.35:
            return "ВИРІВНЯЙ ДРОН (СКИНЬ ГАЗ)"
        if cross_err < 1.0 and abs(alt_err) < 0.5 and abs(roll_err_deg) < 10.0:
            return "ІДЕАЛЬНА ЛІНІЯ"
        if alt_err > 0.8:
            return "ДОДАЙ ГАЗ (ВИЩЕ)"
        if alt_err < -0.8:
            return "СКИНЬ ГАЗ (НИЖЧЕ)"
        if roll_err_deg > 12.0 and yaw_err_deg > 15.0:
            return "ПЛАВНО ПРАВОРУЧ (ROLL + YAW)"
        if roll_err_deg < -12.0 and yaw_err_deg < -15.0:
            return "ПЛАВНО ЛІВОРУЧ (ROLL + YAW)"
        if roll_err_deg > 12.0:
            return "ЛЕГКИЙ КРЕН ПРАВОРУЧ"
        if roll_err_deg < -12.0:
            return "ЛЕГКИЙ КРЕН ЛІВОРУЧ"
        if speed > target_speed * 1.4:
            return "ПРИГАЛЬМУЙ ПЕРЕД ВОРОТАМИ"
        if speed < target_speed * 0.6:
            return "ЛЕГКИЙ НАХИЛ УПЕРЕД"
        return "ТРИМАЙ ДУГУ"
