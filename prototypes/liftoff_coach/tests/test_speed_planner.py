"""Unit tests & latency verification for the SOLID dynamic speed planner."""
from __future__ import annotations

import math
import time
import unittest
from pathlib import Path

import numpy as np

from prototypes.liftoff_coach.controller import AutopilotController, ControllerParams
from prototypes.liftoff_coach.speed_planner import (
    AlignmentFlowConstraint,
    DynamicSpeedConfig,
    DynamicSpeedPlanner,
    FlightContext,
    SpeedDecision,
    solve_smooth_speed_envelope,
)
from prototypes.liftoff_coach.telemetry import TelemetryFrame
from prototypes.liftoff_coach.track_builder import TrackProfile


def _make_synthetic_track(n: int = 120, ds: float = 0.25, tight_slice: slice = slice(60, 72)) -> TrackProfile:
    """Create a 30m straight track with a narrow 3D bottleneck in the middle."""
    arc = np.arange(n, dtype=np.float64) * ds
    pos = np.column_stack([np.zeros(n), np.full(n, 1.0), arc])
    tangents = np.tile(np.array([0.0, 0.0, 1.0]), (n, 1))
    curvatures = np.zeros(n, dtype=np.float64)
    clearances = np.full(n, 1.50, dtype=np.float64)
    clearances[tight_slice] = 0.25  # Ultra-tight bottleneck
    speeds = np.full(n, 5.0, dtype=np.float64)
    return TrackProfile(
        name="synthetic_straight",
        source="unit_test",
        environment="Test",
        closed_loop=False,
        arc_lengths=arc,
        positions=pos,
        tangents=tangents,
        curvatures=curvatures,
        target_speeds=speeds,
        clearances=clearances,
    )


def _make_frame(pos: np.ndarray, vel: np.ndarray, ts: float = 1.0) -> TelemetryFrame:
    return TelemetryFrame(
        timestamp=ts,
        pos=np.asarray(pos, dtype=np.float64),
        quat=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        vel=np.asarray(vel, dtype=np.float64),
        ang_vel=np.zeros(3, dtype=np.float64),
        sticks=np.array([0.52, 0.0, 0.0, 0.0], dtype=np.float64),
        battery=np.array([4.1, 0.9], dtype=np.float64),
        recv_time=ts,
    )


class TestDynamicSpeedPlanner(unittest.TestCase):
    def test_early_braking_into_narrow_bottleneck_and_open_straight_speed(self) -> None:
        track = _make_synthetic_track()
        planner = DynamicSpeedPlanner.create_default(track, is_micro=True)
        env = planner.speed_envelope

        # Wide open section early on should unlock high dynamic speed (> 5 m/s)
        self.assertGreater(env[10], 5.0)
        # Tight bottleneck should drop cleanly to v_min (~1.30 m/s)
        self.assertAlmostEqual(env[65], planner.config.v_min, delta=0.10)
        # Braking physics check before bottleneck: v[i]^2 <= v[i+1]^2 + 2*a_brake*ds + eps
        for i in range(1, 65):
            ds = track.arc_lengths[i + 1] - track.arc_lengths[i]
            max_prev = math.sqrt(env[i + 1] ** 2 + 2.0 * planner.config.a_brake * ds) + 1e-4
            self.assertLessEqual(env[i], max_prev)

    def test_anti_sawtooth_smoothing_never_exceeds_raw_caps(self) -> None:
        n = 80
        arc = np.arange(n, dtype=np.float64) * 0.20
        raw = np.full(n, 6.0)
        raw[15:20] = 1.3
        raw[30:35] = 1.3  # Very close pair of gates -> would create sharp sawtooth peak
        raw[45:50] = 1.3
        env = solve_smooth_speed_envelope(raw, arc, closed_loop=False, a_accel=4.5, a_brake=2.2, v_min=1.3, smooth_window_m=0.8)
        self.assertTrue(np.all(env <= raw + 1e-9))
        # Total variation (choppiness) of smoothed curve must be strictly calm
        self.assertLess(float(np.max(np.abs(np.diff(env)))), 0.65)

    def test_alignment_flow_trims_when_misaligned_and_opens_when_centered(self) -> None:
        track = _make_synthetic_track()
        cfg = DynamicSpeedConfig.for_micro()
        strat = AlignmentFlowConstraint()

        f_aligned = _make_frame([0.0, 1.0, 10.0], [0.0, 0.0, 3.0])
        ctx_good = FlightContext(
            idx=40, frame=f_aligned, cross_track_err_m=0.05, alt_err_m=0.02,
            horizon_min_speed_ms=1.5, path_tangent_ahead=np.array([0.0, 0.0, 1.0]),
            pace_scale=1.0, dt=0.01,
        )
        v_good = strat.evaluate_live(track, cfg, ctx_good, current_cap_ms=4.5)
        self.assertAlmostEqual(v_good, 4.5, places=3)

        # Sliding 90 deg sideways + 0.5m off-track approaching tight section -> must trim smoothly!
        f_slide = _make_frame([0.5, 1.0, 10.0], [2.5, 0.0, 0.2])
        ctx_bad = FlightContext(
            idx=40, frame=f_slide, cross_track_err_m=0.50, alt_err_m=0.25,
            horizon_min_speed_ms=1.5, path_tangent_ahead=np.array([0.0, 0.0, 1.0]),
            pace_scale=1.0, dt=0.01,
        )
        v_bad = strat.evaluate_live(track, cfg, ctx_bad, current_cap_ms=4.5)
        self.assertLess(v_bad, 3.3)
        self.assertGreaterEqual(v_bad, cfg.v_min)

    def test_pace_ceiling_preserves_vmin_in_tight_gates(self) -> None:
        track = _make_synthetic_track()
        planner = DynamicSpeedPlanner.create_default(track, is_micro=True)
        f_slow = _make_frame([0.0, 1.0, 16.0], [0.0, 0.0, 1.3])
        ctx = FlightContext(
            idx=65, frame=f_slow, cross_track_err_m=0.0, alt_err_m=0.0,
            horizon_min_speed_ms=0.0, path_tangent_ahead=np.array([0.0, 0.0, 1.0]),
            pace_scale=0.50, dt=0.0,
        )
        dec = planner.compute_target_speed(ctx)
        # Even at 50% training pace, tight gate speed must NEVER drop below v_min (1.30 m/s)!
        self.assertGreaterEqual(dec.target_speed_ms, planner.config.v_min)

    def test_scurve_filter_smooth_acceleration_and_dip_injection(self) -> None:
        track = _make_synthetic_track()

        # Verify Dependency Inversion: custom mock SpeedPlanner injected into AutopilotController
        class ConstantTestPlanner:
            def reset(self) -> None:
                pass

            def compute_target_speed(self, ctx: FlightContext) -> SpeedDecision:
                return SpeedDecision(target_speed_ms=3.21, raw_envelope_ms=3.21, horizon_min_ms=3.21, limiting_factor="custom")

        ctrl = AutopilotController(
            track,
            ControllerParams(flight_mode="acro", max_lookahead_m=2.2),
            speed_planner=ConstantTestPlanner(),
        )
        out = ctrl.compute(_make_frame([0.0, 1.0, 2.0], [0.0, 0.0, 2.0], ts=1.0))
        self.assertAlmostEqual(out.target_speed_ms, 3.21, places=3)
        self.assertEqual(out.speed_reason, "custom")

        # Verify S-curve bounded rate of change on real DynamicSpeedPlanner at 100 Hz
        planner = DynamicSpeedPlanner.create_default(track, is_micro=True)
        vs = []
        dt = 0.01
        for k in range(200):
            idx = min(len(track.positions) - 1, k // 2)
            f = _make_frame(track.positions[idx], [0.0, 0.0, 2.0], ts=1.0 + k * dt)
            dec = planner.compute_target_speed(
                FlightContext(
                    idx=idx, frame=f, cross_track_err_m=0.05, alt_err_m=0.0,
                    horizon_min_speed_ms=0.0, path_tangent_ahead=track.tangents[idx],
                    pace_scale=1.0, dt=dt,
                )
            )
            vs.append(dec.target_speed_ms)
        max_dv_dt = float(np.max(np.abs(np.diff(vs)) / dt))
        self.assertLessEqual(max_dv_dt, planner.config.a_accel + 0.25)

    def test_real_track_latency_under_0_15ms(self) -> None:
        track_path = Path(__file__).resolve().parent.parent / "tracks" / "InTransit_Night_01_-_Working_Late.json"
        if not track_path.exists():
            self.skipTest("InTransit_Night cached track not present")
        track = TrackProfile.load(track_path)
        planner = DynamicSpeedPlanner.create_default(track, is_micro=True)
        n = len(track.positions)

        iters = 2000
        pre_ctxs = [
            FlightContext(
                idx=k % n,
                frame=_make_frame(track.positions[k % n], track.tangents[k % n] * 2.5, ts=1.0 + k * 0.01),
                cross_track_err_m=0.10,
                alt_err_m=0.03,
                horizon_min_speed_ms=0.0,
                path_tangent_ahead=track.tangents[(k + 4) % n],
                pace_scale=1.0,
                dt=0.01,
            )
            for k in range(iters)
        ]

        t0 = time.perf_counter()
        for ctx in pre_ctxs:
            planner.compute_target_speed(ctx)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / iters
        print(f"\n[Benchmark] DynamicSpeedPlanner on InTransit_Night: {elapsed_ms:.4f} ms/frame ({1000.0/elapsed_ms:,.0f} Hz)")
        self.assertLess(elapsed_ms, 0.10)


if __name__ == "__main__":
    unittest.main()
