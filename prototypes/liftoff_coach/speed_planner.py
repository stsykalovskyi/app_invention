"""SOLID dynamic speed planning engine for smooth, human-like FPV flight.

Architecture & Design Patterns:
  - Single Responsibility Principle (SRP): separates 3D speed planning completely from
    voxel pathfinding (`pathfinder_3d.py`) and attitude/rate control (`controller.py`).
  - Strategy Pattern + Open/Closed Principle (OCP): static and real-time physical speed
    limits (`CurvatureConstraint`, `ClearanceConstraint`, `VerticalSlopeConstraint`,
    `AlignmentFlowConstraint`) are independent, composable strategies implementing
    segregated `Protocol` interfaces (`StaticSpeedConstraint`, `LiveSpeedConstraint`).
  - Dependency Inversion Principle (DIP): `AutopilotController` depends only on the
    `SpeedPlanner` protocol, never on concrete speed math.
  - Factory Method Pattern: `DynamicSpeedConfig.for_micro()` / `.for_five_inch()` and
    `DynamicSpeedPlanner.create_default(...)` construct tuned profiles cleanly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Protocol, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:
    from .telemetry import TelemetryFrame
    from .track_builder import TrackProfile


# ---------------------------------------------------------------------------
# Immutable Value Objects (Config, Live Context, Speed Decision)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DynamicSpeedConfig:
    """Physical dynamics and smoothness bounds for dynamic speed computation."""

    v_min: float = 1.30              # Minimum precision speed in tightest gaps (m/s)
    v_max: float = 9.50              # Peak open-straight speed (m/s)
    a_lat_max: float = 3.50          # Max lateral cornering acceleration (m/s^2)
    a_brake: float = 2.20            # Comfortable braking deceleration (m/s^2)
    a_accel: float = 4.50            # Smooth forward acceleration (m/s^2)
    j_max: float = 10.0              # Max longitudinal jerk for S-curve flow (m/s^3)
    max_vy: float = 1.50             # Max controlled climb/dive speed (m/s)
    c_hard: float = 0.25             # Clearance where speed reaches v_min (m)
    c_open: float = 0.85             # Clearance where full v_max is unlocked (m)
    horizon_m: float = 6.5           # Forward braking lookahead horizon (m)
    smooth_window_m: float = 0.70    # Anti-sawtooth smoothing kernel width (m)
    tight_speed_thresh: float = 3.4  # Threshold distinguishing tight sections from open straights
    cte_tol_tight: float = 0.14      # Cross-track deadband before flow trim in tight zones (m)
    cte_tol_open: float = 0.35       # Cross-track deadband on wide open straights (m)
    alt_tol_tight: float = 0.15      # Vertical error deadband in tight zones (m)

    @classmethod
    def for_micro(cls) -> "DynamicSpeedConfig":
        """Factory preset tuned for indoor/outdoor Liftoff: Micro Drones (whoop / 2-3\")."""
        return cls()

    @classmethod
    def for_five_inch(cls) -> "DynamicSpeedConfig":
        """Factory preset tuned for high-power 5\" FPV racing quads in Liftoff."""
        return cls(
            v_min=3.50,
            v_max=28.0,
            a_lat_max=14.0,
            a_brake=9.50,
            a_accel=15.0,
            j_max=35.0,
            max_vy=4.50,
            c_hard=0.65,
            c_open=2.10,
            horizon_m=22.0,
            smooth_window_m=2.0,
            tight_speed_thresh=9.0,
            cte_tol_tight=0.45,
            cte_tol_open=1.20,
            alt_tol_tight=0.40,
        )


@dataclass(frozen=True)
class FlightContext:
    """Instantaneous flight state passed to live speed strategies (zero mutation)."""

    idx: int
    frame: "TelemetryFrame"
    cross_track_err_m: float
    alt_err_m: float
    horizon_min_speed_ms: float
    path_tangent_ahead: np.ndarray   # Unit 3D tangent looking slightly ahead
    pace_scale: float                # 0.2..1.0 (1.0 = full AUTO dynamic physics)
    dt: float


@dataclass(frozen=True)
class SpeedDecision:
    """Output of the dynamic speed planner for one control tick."""

    target_speed_ms: float           # Smoothly filtered target speed to track right now
    raw_envelope_ms: float           # Unfiltered kinematic envelope speed at current index
    horizon_min_ms: float            # Tightest speed cap inside the forward braking horizon
    limiting_factor: str             # Human-readable dominant limit ("open", "corner", "tight", "climb", "flow", "brake")


# ---------------------------------------------------------------------------
# Segregated Strategy & Planner Protocols (ISP + DIP + OCP)
# ---------------------------------------------------------------------------

class StaticSpeedConstraint(Protocol):
    """Evaluates a static geometric/obstacle speed ceiling along the full spline."""

    @property
    def label(self) -> str: ...

    def evaluate_profile(self, track: "TrackProfile", cfg: DynamicSpeedConfig) -> np.ndarray: ...


class LiveSpeedConstraint(Protocol):
    """Evaluates a real-time closed-loop speed ceiling (or scaling) at 60-120 Hz."""

    @property
    def label(self) -> str: ...

    def evaluate_live(
        self,
        track: "TrackProfile",
        cfg: DynamicSpeedConfig,
        ctx: FlightContext,
        current_cap_ms: float,
    ) -> float: ...


class SpeedPlanner(Protocol):
    """Abstraction consumed by AutopilotController (Dependency Inversion Principle)."""

    def reset(self) -> None: ...

    def compute_target_speed(self, ctx: FlightContext) -> SpeedDecision: ...


# ---------------------------------------------------------------------------
# Concrete Physical Speed Constraint Strategies
# ---------------------------------------------------------------------------

class CurvatureConstraint:
    """Limits speed by 3D cornering centripetal acceleration: v <= sqrt(a_lat_max / kappa)."""

    label: str = "corner"

    def evaluate_profile(self, track: "TrackProfile", cfg: DynamicSpeedConfig) -> np.ndarray:
        kappa = np.asarray(track.curvatures, dtype=np.float64)
        n = len(kappa)
        if n >= 3:
            # Local 3-point max prevents missing a sharp apex between samples
            pad_mode = "wrap" if track.closed_loop else "edge"
            kp = np.pad(kappa, (1, 1), mode=pad_mode)
            kappa_eff = np.maximum(kappa, 0.75 * np.maximum(kp[:-2], kp[2:]))
        else:
            kappa_eff = kappa
        v_curv = np.sqrt(cfg.a_lat_max / np.maximum(kappa_eff, 1e-4))
        return np.clip(v_curv, cfg.v_min, cfg.v_max)


class ClearanceConstraint:
    """Limits speed by 3D EDT obstacle clearance: surgical in tight gaps, full punch in open air."""

    label: str = "tight"

    def evaluate_profile(self, track: "TrackProfile", cfg: DynamicSpeedConfig) -> np.ndarray:
        n = len(track.positions)
        if track.clearances is None or len(track.clearances) != n:
            return np.full(n, cfg.v_max, dtype=np.float64)
        clr = np.asarray(track.clearances, dtype=np.float64)
        denom = max(cfg.c_open - cfg.c_hard, 0.05)
        frac = np.clip((clr - cfg.c_hard) / denom, 0.0, 1.0)
        v_clr = cfg.v_min + (cfg.v_max - cfg.v_min) * (frac ** 1.50)
        return np.clip(v_clr, cfg.v_min, cfg.v_max)


class VerticalSlopeConstraint:
    """Limits speed on steep 3D climbs and dives (e.g. hopper window climbs / low gate dives)."""

    label: str = "climb"

    def evaluate_profile(self, track: "TrackProfile", cfg: DynamicSpeedConfig) -> np.ndarray:
        ty = np.abs(np.asarray(track.tangents[:, 1], dtype=np.float64))
        v_vert = np.where(ty > 0.08, cfg.max_vy / np.maximum(ty, 0.08), cfg.v_max)
        return np.clip(v_vert, cfg.v_min, cfg.v_max)


class AlignmentFlowConstraint:
    """Closed-loop FPV 'flow' constraint: opens throttle when centered & aligned, trims smoothly if sliding.

    Prevents corner overshoots and jerky catch-up surges by scaling speed smoothly based on:
      1. Lateral cross-track error & vertical error (stricter when approaching tight gaps)
      2. Velocity-vector alignment with the upcoming path tangent (finishes turns before punching!)
    """

    label: str = "flow"

    def evaluate_live(
        self,
        track: "TrackProfile",
        cfg: DynamicSpeedConfig,
        ctx: FlightContext,
        current_cap_ms: float,
    ) -> float:
        is_tight = min(current_cap_ms, ctx.horizon_min_speed_ms) < cfg.tight_speed_thresh
        cte_tol = cfg.cte_tol_tight if is_tight else cfg.cte_tol_open
        err_lat = max(0.0, ctx.cross_track_err_m - cte_tol)
        err_alt = max(0.0, abs(ctx.alt_err_m) - (cfg.alt_tol_tight if is_tight else cfg.alt_tol_tight * 2.2))

        gain = 1.9 if is_tight else 0.75
        factor_pos = 1.0 / (1.0 + gain * (err_lat + 0.85 * err_alt))

        # Heading-velocity alignment: if sliding sideways into a turn, trim gently until aligned
        factor_align = 1.0
        vx, vz = float(ctx.frame.vel[0]), float(ctx.frame.vel[2])
        v_horiz = math.hypot(vx, vz)
        tx, tz = float(ctx.path_tangent_ahead[0]), float(ctx.path_tangent_ahead[2])
        t_horiz = math.hypot(tx, tz)
        if v_horiz > 0.65 and t_horiz > 1e-4:
            cos_align = (vx * tx + vz * tz) / (v_horiz * t_horiz)
            if cos_align < 0.88:
                # Smoothly map cos_align in [-0.2..0.88] -> [0.58..1.0]
                u = float(np.clip((cos_align + 0.20) / 1.08, 0.0, 1.0))
                factor_align = 0.58 + 0.42 * (u * u)

        combined = min(factor_pos, factor_align)
        # Never drop below v_min so the drone always keeps crisp forward momentum through gates
        v_scaled = cfg.v_min + combined * max(0.0, current_cap_ms - cfg.v_min)
        return float(max(cfg.v_min, min(current_cap_ms, v_scaled)))


# ---------------------------------------------------------------------------
# Pure Kinematic Envelope Solver (Reusable by TrackBuilder & SpeedPlanner)
# ---------------------------------------------------------------------------

def solve_smooth_speed_envelope(
    raw_caps: np.ndarray,
    arc_lengths: np.ndarray,
    closed_loop: bool,
    a_accel: float,
    a_brake: float,
    v_min: float,
    smooth_window_m: float = 0.70,
) -> np.ndarray:
    """Compute a C1-smooth, zero-sawtooth kinematic speed envelope obeying accel & braking physics.

    Guarantees output never exceeds `raw_caps` at any point while eliminating micro-sawtooth
    acceleration/braking spikes between closely spaced gates.
    """
    n = len(raw_caps)
    if n < 2:
        return np.asarray(raw_caps, dtype=np.float64).copy()

    speeds = np.maximum(np.asarray(raw_caps, dtype=np.float64), v_min).copy()

    # 1. Pre-guard ±1 neighbor minimum so narrow precision gates have a calm entry/exit margin
    if n >= 3:
        pad_mode = "wrap" if closed_loop else "edge"
        s_pad = np.pad(speeds, (1, 1), mode=pad_mode)
        speeds = np.minimum(speeds, np.minimum(s_pad[:-2], s_pad[2:]))

    def _kinematic_passes(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        for _ in range(2 if closed_loop else 1):
            for i in range(n - 2, -1, -1):
                ds = max(float(arc_lengths[i + 1] - arc_lengths[i]), 1e-4)
                out[i] = min(out[i], math.sqrt(out[i + 1] ** 2 + 2.0 * a_brake * ds))
            for i in range(1, n):
                ds = max(float(arc_lengths[i] - arc_lengths[i - 1]), 1e-4)
                out[i] = min(out[i], math.sqrt(out[i - 1] ** 2 + 2.0 * a_accel * ds))
            if closed_loop:
                vw = min(out[0], out[-1])
                out[0] = out[-1] = vw
        return out

    speeds = _kinematic_passes(speeds)

    # 2. Anti-sawtooth wave smoothing: Gaussian filter bounded strictly <= physical ceiling
    #    so tiny 1-2m blips between consecutive gates melt into one flowing speed curve!
    mean_ds = max(float(arc_lengths[-1]) / max(n - 1, 1), 0.05)
    half_k = int(round((0.5 * smooth_window_m) / mean_ds))
    if half_k >= 1 and n > 2 * half_k + 2:
        xs = np.arange(-half_k, half_k + 1, dtype=np.float64)
        sigma = max(0.5 * half_k, 0.8)
        kern = np.exp(-0.5 * (xs / sigma) ** 2)
        kern /= np.sum(kern)
        pad_mode = "wrap" if closed_loop else "edge"
        if closed_loop and n > 2:
            # Avoid duplicating the wrap seam sample pos[-1] == pos[0]
            core = speeds[:-1]
            padded = np.pad(core, (half_k, half_k), mode="wrap")
            smoothed_core = np.convolve(padded, kern, mode="valid")
            smoothed = np.append(smoothed_core, smoothed_core[0])
        else:
            padded = np.pad(speeds, (half_k, half_k), mode=pad_mode)
            smoothed = np.convolve(padded, kern, mode="valid")
        # Never raise speed above the kinematic safety envelope (only rounds off sharp peaks!)
        speeds = np.maximum(v_min, np.minimum(speeds, smoothed))
        speeds = _kinematic_passes(speeds)

    return speeds


# ---------------------------------------------------------------------------
# Concrete Real-Time Dynamic Speed Planner
# ---------------------------------------------------------------------------

class DynamicSpeedPlanner:
    """Real-time 100 Hz dynamic speed planner combining static geometry, live flow & S-curve smoothing."""

    def __init__(
        self,
        track: "TrackProfile",
        config: DynamicSpeedConfig,
        static_constraints: Optional[Sequence[StaticSpeedConstraint]] = None,
        live_constraints: Optional[Sequence[LiveSpeedConstraint]] = None,
    ) -> None:
        self.track = track
        self.config = config
        self._static_constraints: List[StaticSpeedConstraint] = (
            list(static_constraints)
            if static_constraints is not None
            else [CurvatureConstraint(), ClearanceConstraint(), VerticalSlopeConstraint()]
        )
        self._live_constraints: List[LiveSpeedConstraint] = (
            list(live_constraints)
            if live_constraints is not None
            else [AlignmentFlowConstraint()]
        )

        # Precompute static speed envelope + dominant reason per spline index (runs once in <1 ms)
        self._raw_caps, self._static_reasons = self._build_static_caps()
        self._envelope = solve_smooth_speed_envelope(
            raw_caps=self._raw_caps,
            arc_lengths=track.arc_lengths,
            closed_loop=track.closed_loop,
            a_accel=config.a_accel,
            a_brake=config.a_brake,
            v_min=config.v_min,
            smooth_window_m=config.smooth_window_m,
        )

        # Precompute step count & plain float tuples for ultra-fast (<0.02ms) zero-overhead live scan
        n = len(track.positions)
        mean_ds = max(float(track.total_length) / max(n - 1, 1), 0.05)
        self._horizon_steps = max(3, min(n - 1, int(math.ceil(config.horizon_m / mean_ds))))
        self._arc_list: List[float] = [float(x) for x in track.arc_lengths]
        self._env_list: List[float] = [float(x) for x in self._envelope]
        self._raw_list: List[float] = [float(x) for x in self._raw_caps]
        self._total_len: float = max(float(track.total_length), 1e-3)
        self._closed_loop: bool = bool(track.closed_loop)
        self._n_pts: int = n
        self._n_core: int = (n - 1) if (track.closed_loop and n > 2) else n

        # S-curve real-time filter state
        self._v_smooth: Optional[float] = None
        self._a_smooth: float = 0.0

    @classmethod
    def create_default(cls, track: "TrackProfile", is_micro: bool = True) -> "DynamicSpeedPlanner":
        """Factory Method constructing a ready-to-fly planner for Micro Drones or 5\" Liftoff."""
        cfg = DynamicSpeedConfig.for_micro() if is_micro else DynamicSpeedConfig.for_five_inch()
        return cls(track=track, config=cfg)

    def reset(self) -> None:
        self._v_smooth = None
        self._a_smooth = 0.0

    @property
    def speed_envelope(self) -> np.ndarray:
        """Read-only access to the computed smooth kinematic speed envelope (m/s)."""
        return self._envelope

    def _build_static_caps(self) -> Tuple[np.ndarray, List[str]]:
        n = len(self.track.positions)
        cfg = self.config
        caps = np.full(n, cfg.v_max, dtype=np.float64)
        reasons = ["open"] * n
        for constraint in self._static_constraints:
            c_vals = np.asarray(constraint.evaluate_profile(self.track, cfg), dtype=np.float64)
            tighter = c_vals < caps - 0.05
            if np.any(tighter):
                caps[tighter] = c_vals[tighter]
                lbl = constraint.label
                for i in np.where(tighter)[0]:
                    reasons[int(i)] = lbl
        return np.clip(caps, cfg.v_min, cfg.v_max), reasons

    def _apply_pace_ceiling(self, v_phys: float, pace_scale: float) -> float:
        """Scale dynamic range above v_min so training pace never stalls tight precision gates."""
        p = float(np.clip(pace_scale, 0.20, 1.0))
        if p >= 0.999:
            return v_phys
        return self.config.v_min + p * max(0.0, v_phys - self.config.v_min)

    def _horizon_braking_cap(self, idx: int, pace_scale: float) -> Tuple[float, float, str]:
        """Scan forward along the braking horizon in O(horizon_steps) (~0.015 ms)."""
        arc = self._arc_list
        env = self._env_list
        n = self._n_pts
        n_core = self._n_core
        total = self._total_len
        closed = self._closed_loop
        s0 = arc[idx]
        p = 0.20 if pace_scale < 0.20 else (1.0 if pace_scale > 1.0 else pace_scale)
        v_min = self.config.v_min
        horizon_m = self.config.horizon_m
        two_a_brake = 2.0 * self.config.a_brake * (0.75 + 0.25 * p)
        full_pace = p >= 0.999

        v_now = env[idx] if full_pace else (v_min + p * max(0.0, env[idx] - v_min))
        v_raw_now = self._raw_list[idx] if full_pace else (v_min + p * max(0.0, self._raw_list[idx] - v_min))
        best_v = v_now
        horizon_min = v_now
        reason = "brake" if v_now < v_raw_now - 0.15 else self._static_reasons[idx]

        for step in range(1, self._horizon_steps + 1):
            if closed:
                j = (idx + step) % n_core
                ds = arc[j] - s0
                if ds < 0.0:
                    ds += total
            else:
                j = idx + step
                if j >= n:
                    break
                ds = arc[j] - s0
            if ds > horizon_m:
                break
            vj = env[j] if full_pace else (v_min + p * max(0.0, env[j] - v_min))
            if vj < horizon_min:
                horizon_min = vj
            v_allow = math.sqrt(vj * vj + two_a_brake * ds)
            if v_allow < best_v - 0.02:
                best_v = v_allow
                reason = "brake"

        return best_v, horizon_min, reason

    def compute_target_speed(self, ctx: FlightContext) -> SpeedDecision:
        """Compute smooth, physically feasible real-time target speed for the current frame."""
        cfg = self.config
        v_env, horizon_min, reason = self._horizon_braking_cap(ctx.idx, ctx.pace_scale)

        # Evaluate composable live strategies (e.g. AlignmentFlowConstraint)
        live_ctx = FlightContext(
            idx=ctx.idx,
            frame=ctx.frame,
            cross_track_err_m=ctx.cross_track_err_m,
            alt_err_m=ctx.alt_err_m,
            horizon_min_speed_ms=horizon_min,
            path_tangent_ahead=ctx.path_tangent_ahead,
            pace_scale=ctx.pace_scale,
            dt=ctx.dt,
        )
        v_desired = v_env
        for strat in self._live_constraints:
            v_cand = strat.evaluate_live(self.track, cfg, live_ctx, v_desired)
            if v_cand < v_desired - 0.03:
                v_desired = v_cand
                reason = strat.label
        v_desired = float(np.clip(v_desired, cfg.v_min, cfg.v_max))

        # S-curve (jerk- & acceleration-limited) temporal smoother -> eliminates step jerks!
        dt = float(ctx.dt)
        if self._v_smooth is None or dt <= 0.0 or dt > 0.25:
            # Initialize smoothly from current actual speed (at least v_min) so takeoff never lunges
            self._v_smooth = float(np.clip(max(cfg.v_min, ctx.frame.speed), cfg.v_min, v_desired))
            self._a_smooth = 0.0
        else:
            dv = v_desired - self._v_smooth
            # Compute target acceleration with smooth proportional capture (tau ~ 0.22s)
            a_target = dv / 0.22
            if dv < 0.0:
                # Never delay safety braking! Allow brisk deceleration when approaching a tight cap
                a_target = max(-cfg.a_brake * 1.45, a_target)
                j_eff = cfg.j_max * 2.0
            else:
                a_target = min(cfg.a_accel, a_target)
                j_eff = cfg.j_max
            max_da = j_eff * dt
            da = float(np.clip(a_target - self._a_smooth, -max_da, max_da))
            self._a_smooth = float(np.clip(self._a_smooth + da, -cfg.a_brake * 1.45, cfg.a_accel))
            v_next = self._v_smooth + self._a_smooth * dt
            # Clamp overshoot past target speed
            if (dv > 0.0 and v_next > v_desired) or (dv < 0.0 and v_next < v_desired):
                v_next = v_desired
                self._a_smooth = 0.0
            self._v_smooth = float(np.clip(v_next, cfg.v_min, cfg.v_max))

        return SpeedDecision(
            target_speed_ms=self._v_smooth,
            raw_envelope_ms=v_env,
            horizon_min_ms=horizon_min,
            limiting_factor=reason,
        )
