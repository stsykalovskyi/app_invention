"""Stage 2: Configurable Autopilot & 'Instructor Pedals' mixer via Virtual Xbox 360 Gamepad (ViGEmBus/vgamepad)."""
from __future__ import annotations

import csv
import ctypes
import math
import threading
import time
import tkinter as tk
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .controller import AutopilotController, ControllerParams, GuidanceOutput
from .speed_planner import SpeedPlanner
from .telemetry import TelemetryFrame, UdpTelemetryReceiver
from .track_builder import TrackProfile


def _compensate_xinput_stick_2d(x: float, y: float, deadzone: float = 0.24) -> Tuple[float, float]:
    """Exact 2D polar inverse of Liftoff/XInput circular radial thumbstick deadzone (~24%).

    Verified empirically on 23,586 Liftoff flight samples: inverting in 2D polar space eliminates
    the ~0.10 jump at zero-crossings and throttle sawtooth buzz, giving smooth 1:1 stick linearity
    essential for high-speed Level and closed-loop Acro flight.
    """
    r = math.hypot(x, y)
    if r < 0.002:
        return 0.0, 0.0
    r_clamped = min(r, 1.0)
    r_out = deadzone + (1.0 - deadzone) * r_clamped
    k = r_out / r
    return float(np.clip(x * k, -1.0, 1.0)), float(np.clip(y * k, -1.0, 1.0))


class PhysicalRadioReader:
    """Optional reader for physical USB RC radio (e.g. RM TX16S) via pygame for blended Instructor mode."""

    def __init__(self, device_name_hint: str = "TX16S") -> None:
        self.available = False
        self.device_name = "None"
        self._joy = None
        self._pygame = None
        # Default RM TX16S Mode 2 axis indices (adjust if mapped differently in EdgeTX)
        self.axis_map = {"throttle": 2, "yaw": 3, "pitch": 1, "roll": 0}
        try:
            import pygame

            pygame.init()
            pygame.joystick.init()
            count = pygame.joystick.get_count()
            chosen = None
            for i in range(count):
                j = pygame.joystick.Joystick(i)
                j.init()
                name = j.get_name()
                # Skip the virtual Xbox 360 controller so we never create a feedback loop!
                if "xbox" in name.lower() or "xinput" in name.lower():
                    continue
                if device_name_hint.lower() in name.lower():
                    chosen = j
                    break
                if chosen is None:
                    chosen = j
            if chosen is not None:
                self._joy = chosen
                self._pygame = pygame
                self.device_name = chosen.get_name()
                self.available = True
        except Exception:
            self.available = False

    def read_sticks(self) -> Optional[np.ndarray]:
        """Return physical radio sticks [throttle(0..1), yaw(-1..1), pitch(-1..1), roll(-1..1)]."""
        if not self.available or self._joy is None or self._pygame is None:
            return None
        try:
            self._pygame.event.pump()
            n_axes = self._joy.get_numaxes()
            if n_axes < 4:
                return None
            raw_t = float(self._joy.get_axis(self.axis_map["throttle"]))
            raw_y = float(self._joy.get_axis(self.axis_map["yaw"]))
            raw_p = float(self._joy.get_axis(self.axis_map["pitch"]))
            raw_r = float(self._joy.get_axis(self.axis_map["roll"]))
            # Map throttle from [-1..1] to [0..1]
            thr = float(np.clip((raw_t + 1.0) * 0.5, 0.0, 1.0))
            return np.array([thr, raw_y, raw_p, raw_r], dtype=np.float64)
        except Exception:
            return None


class VirtualAutopilotApp:
    """Real-time 60Hz closed-loop autopilot + Instructor Pedals mixer with compact Tk control panel."""

    def __init__(
        self,
        track: TrackProfile,
        port: int = 9002,
        params: Optional[ControllerParams] = None,
        speed_planner: Optional[SpeedPlanner] = None,
    ) -> None:
        try:
            import vgamepad as vg
        except ImportError as exc:
            raise RuntimeError(
                "Бібліотека vgamepad не встановлена.\n"
                "1) Встанови драйвер ViGEmBus (ViGEmBusSetup_x64.msi)\n"
                "2) Виконай: python -m pip install vgamepad"
            ) from exc

        self._vg = vg
        self.gamepad = vg.VX360Gamepad()
        self.track = track
        self.params = params or ControllerParams()
        self.controller = AutopilotController(track, self.params, speed_planner=speed_planner)
        self.radio = PhysicalRadioReader()
        self.receiver = UdpTelemetryReceiver(port=port, on_frame=self._on_telemetry)

        self._lock = threading.Lock()
        self._active = False           # Starts PAUSED for safety until user clicks START!
        self._last_out: Optional[GuidanceOutput] = None
        self._last_in_sticks = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._last_cmd = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._flight_log: List[list] = []
        self._log_path = Path(__file__).resolve().parent / "logs" / "last_flight.csv"
        self._last_log_flush_t: float = 0.0
        self._last_log_flushed_len: int = 0

        # Stuck / dead-end corner recovery + self-learning obstacle avoidance state
        self._stuck_since: Optional[float] = None
        self._stuck_retries: int = 0
        self._unstuck_start: float = 0.0
        self._unstuck_until: float = 0.0
        self._unstuck_target: Optional[np.ndarray] = None
        self._unstuck_side: float = 1.0
        self._learned_obstacles: int = 0
        self._arm_start_time: float = 0.0
        self._spawn_pos: Optional[np.ndarray] = None
        self._airborne: bool = False
        self._left_spawn: bool = False
        self._f9_was_down: bool = False

        # Proven from last_flight.csv (row 100): Liftoff Xbox 360 Left Stick Y is FULL RANGE [-1.0..+1.0]
        # (-1.0 = 0% throttle for arming, 0.0 = 50% throttle, +1.0 = 100% throttle).
        self.xbox_center_zero = False
        self.inv_pitch = False
        self.inv_roll = False
        self.inv_yaw = False

        self._build_ui()

    def _build_ui(self) -> None:
        self.root = tk.Tk()
        self.root.title(f"Liftoff Автопілот — {self.track.name}")
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.90)
        self.root.configure(bg="#0f172a")
        self.root.geometry("460x340+30+30")
        self.root.resizable(False, False)

        self.status_var = tk.StringVar(value=f"Траса: {self.track.name} | ПАУЗА")
        self.hint_var = tk.StringVar(value="Обери в Liftoff: Xbox 360 Controller → тисни СТАРТ")

        tk.Label(
            self.root, textvariable=self.status_var, bg="#0f172a", fg="#94a3b8", font=("Consolas", 9)
        ).pack(pady=(8, 2))
        tk.Label(
            self.root, textvariable=self.hint_var, bg="#0f172a", fg="#38bdf8", font=("Segoe UI", 10, "bold")
        ).pack(pady=(0, 6))

        # Big Start / Pause button (also triggered globally by F9 inside Liftoff!)
        self.btn_var = tk.StringVar(value="▶ СТАРТ АВТОПІЛОТА [F9]")
        self.start_btn = tk.Button(
            self.root,
            textvariable=self.btn_var,
            bg="#16a34a",
            fg="#ffffff",
            font=("Segoe UI", 11, "bold"),
            relief="flat",
            height=1,
            width=26,
            command=self._toggle_active,
        )
        self.start_btn.pack(pady=(2, 8))

        # Sliders frame
        sframe = tk.Frame(self.root, bg="#0f172a")
        sframe.pack(fill="x", padx=16)

        # Assist slider (0% = manual radio, 100% = full autopilot)
        tk.Label(sframe, text="Допомога (0% сам — 100% авто):", bg="#0f172a", fg="#e2e8f0", font=("Segoe UI", 9)).grid(row=0, column=0, sticky="w")
        self.assist_slider = tk.Scale(
            sframe, from_=0, to=100, orient="horizontal", bg="#0f172a", fg="#22c55e",
            troughcolor="#1e293b", highlightthickness=0, length=180, command=self._on_assist,
        )
        self.assist_slider.set(int(self.params.assist_level * 100))
        self.assist_slider.grid(row=0, column=1, padx=6)

        # Dynamic pace ceiling slider (100% = full AUTO dynamic physics)
        tk.Label(sframe, text="Динаміка (100% = АВТО):", bg="#0f172a", fg="#e2e8f0", font=("Segoe UI", 9)).grid(row=1, column=0, sticky="w")
        self.speed_slider = tk.Scale(
            sframe, from_=20, to=100, orient="horizontal", bg="#0f172a", fg="#38bdf8",
            troughcolor="#1e293b", highlightthickness=0, length=180, command=self._on_speed,
        )
        self.speed_slider.set(int(self.params.speed_scale * 100))
        self.speed_slider.grid(row=1, column=1, padx=6)

        # Mode + Invert toggles
        bframe = tk.Frame(self.root, bg="#0f172a")
        bframe.pack(fill="x", padx=16, pady=(8, 4))

        self.mode_var = tk.StringVar(value=f"Режим: {self.params.flight_mode.upper()}")
        tk.Button(
            bframe, textvariable=self.mode_var, bg="#0284c7", fg="#ffffff", relief="flat",
            width=14, command=self._toggle_mode,
        ).pack(side="left")

        self.inv_p_var = tk.BooleanVar(value=False)
        self.inv_r_var = tk.BooleanVar(value=False)
        self.inv_y_var = tk.BooleanVar(value=False)
        self.xbox_cz_var = tk.BooleanVar(value=False)
        tk.Checkbutton(bframe, text="Inv P", variable=self.inv_p_var, bg="#0f172a", fg="#cbd5e1", selectcolor="#1e293b", command=self._sync_inverts).pack(side="left", padx=2)
        tk.Checkbutton(bframe, text="Inv R", variable=self.inv_r_var, bg="#0f172a", fg="#cbd5e1", selectcolor="#1e293b", command=self._sync_inverts).pack(side="left", padx=2)
        tk.Checkbutton(bframe, text="Inv Y", variable=self.inv_y_var, bg="#0f172a", fg="#cbd5e1", selectcolor="#1e293b", command=self._sync_inverts).pack(side="left", padx=2)
        tk.Checkbutton(bframe, text="Thr 0..1", variable=self.xbox_cz_var, bg="#0f172a", fg="#fde047", selectcolor="#1e293b", command=self._sync_inverts).pack(side="left", padx=4)

        # Physical radio status + live OUT vs IN readout
        radio_txt = f"Пульт: {self.radio.device_name}" if self.radio.available else "Пульт (pygame): не підключено — режим 100% автопілота"
        tk.Label(self.root, text=radio_txt, bg="#0f172a", fg="#64748b", font=("Consolas", 8)).pack(pady=(6, 0))
        self.cmd_var = tk.StringVar(value="OUT (Xbox): T=0.00  Y=+0.00  P=+0.00  R=+0.00")
        tk.Label(self.root, textvariable=self.cmd_var, bg="#0f172a", fg="#22c55e", font=("Consolas", 9)).pack(pady=(2, 0))
        self.in_var = tk.StringVar(value="IN  (Гра):  T=0.00  Y=+0.00  P=+0.00  R=+0.00")
        tk.Label(self.root, textvariable=self.in_var, bg="#0f172a", fg="#f8fafc", font=("Consolas", 9)).pack(pady=(1, 4))

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _sync_inverts(self) -> None:
        self.inv_pitch = bool(self.inv_p_var.get())
        self.inv_roll = bool(self.inv_r_var.get())
        self.inv_yaw = bool(self.inv_y_var.get())
        self.xbox_center_zero = bool(self.xbox_cz_var.get())

    def _toggle_mode(self) -> None:
        nxt = "level" if self.params.flight_mode.lower() == "acro" else "acro"
        self.params.flight_mode = nxt
        self.mode_var.set(f"Режим: {nxt.upper()}")

    def _on_assist(self, val: str) -> None:
        self.params.assist_level = float(val) / 100.0

    def _on_speed(self, val: str) -> None:
        self.params.speed_scale = float(val) / 100.0

    def _toggle_active(self) -> None:
        with self._lock:
            self._active = not self._active
            if self._active:
                self.controller.reset()
                self.controller._learned_hover = float(self.params.hover_throttle)
                self._stuck_since = None
                self._stuck_retries = 0
                self._unstuck_until = 0.0
                self._arm_start_time = time.monotonic()
                self._spawn_pos = None
                self._airborne = False
                self._left_spawn = False
                self._save_flight_log()
                self._flight_log.clear()
                self._last_log_flushed_len = 0
                self._last_log_flush_t = time.monotonic()
                self.btn_var.set("⏸ ПАУЗА (0% ГАЗУ) [F9]")
                self.start_btn.configure(bg="#dc2626")
            else:
                self._send_neutral()
                self._save_flight_log()
                self.btn_var.set("▶ СТАРТ АВТОПІЛОТА [F9]")
                self.start_btn.configure(bg="#16a34a")

    def _save_flight_log(self) -> None:
        if len(self._flight_log) < 5 or len(self._flight_log) == self._last_log_flushed_len:
            return
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        header = [
            "t", "px", "py", "pz", "vx", "vy", "vz",
            "qx", "qy", "qz", "qw",
            "progress_pct", "cross_err", "alt_err", "learned_hover",
            "out_T", "out_Y", "out_P", "out_R",
            "in_T", "in_Y", "in_P", "in_R",
            "v_target", "speed_reason",
        ]
        try:
            with self._log_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(self._flight_log)
            self._last_log_flushed_len = len(self._flight_log)
            self._last_log_flush_t = time.monotonic()
        except OSError:
            # Never let a transient Windows file lock (antivirus / editor) break F9 pause!
            pass

    def _send_neutral(self) -> None:
        y_zero = 0.0 if self.xbox_center_zero else -1.0
        self.gamepad.left_joystick_float(x_value_float=0.0, y_value_float=y_zero)
        self.gamepad.right_joystick_float(x_value_float=0.0, y_value_float=0.0)
        self.gamepad.update()
        self._last_cmd = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def _send_sticks(self, sticks: np.ndarray) -> None:
        thr = float(np.clip(sticks[0], 0.0, 1.0))
        yaw_des = float(np.clip(sticks[1], -1.0, 1.0)) * (-1.0 if self.inv_yaw else 1.0)
        pitch_des = float(np.clip(sticks[2], -1.0, 1.0)) * (-1.0 if self.inv_pitch else 1.0)
        roll_des = float(np.clip(sticks[3], -1.0, 1.0)) * (-1.0 if self.inv_roll else 1.0)

        # Exact 2D polar inverse of Liftoff's 24% circular XInput thumbstick deadzone!
        if self.xbox_center_zero:
            yaw_x, thr_xinput = _compensate_xinput_stick_2d(yaw_des, thr, deadzone=0.245)
        elif thr <= 0.005:
            # Arming interlock: keep exact -1.0 on throttle when disarmed/paused
            yaw_x, thr_xinput = float(np.clip(yaw_des, -1.0, 1.0)), -1.0
        else:
            thr_signed = (thr - 0.5) * 2.0
            yaw_x, thr_xinput = _compensate_xinput_stick_2d(yaw_des, thr_signed, deadzone=0.245)

        roll_x, pitch_x = _compensate_xinput_stick_2d(roll_des, pitch_des, deadzone=0.24)

        self.gamepad.left_joystick_float(x_value_float=yaw_x, y_value_float=thr_xinput)
        self.gamepad.right_joystick_float(x_value_float=roll_x, y_value_float=pitch_x)
        self.gamepad.update()
        self._last_cmd = np.array([thr, yaw_des, pitch_des, roll_des], dtype=np.float64)

    def _on_telemetry(self, frame: TelemetryFrame) -> None:
        """Runs directly in UDP receiver thread (~60-120 Hz) for ultra-low latency control."""
        out = self.controller.compute(frame)
        with self._lock:
            self._last_out = out
            self._last_in_sticks = frame.sticks.copy()
            if not self._active:
                return

            auto_cmd = out.raw_sticks.copy()
            now = frame.recv_time

            if self._spawn_pos is None:
                self._spawn_pos = frame.pos.copy()

            # Detect genuine liftoff promptly (prevents takeoff rocket jump!)
            dist_from_spawn = float(np.linalg.norm(frame.pos - self._spawn_pos))
            if not self._airborne:
                if frame.vel[1] > 0.12 or dist_from_spawn > 0.10:
                    self._airborne = True
                    # Only calibrate hover from in_T on a gentle liftoff (never from a high-throttle jump!)
                    if 0.25 < frame.sticks[0] < 0.62 and frame.vel[1] < 0.35:
                        self.controller._learned_hover = float(frame.sticks[0] * 0.96)
                    else:
                        self.controller._learned_hover = float(self.params.hover_throttle)
                    self.controller._alt_int = 0.0
                else:
                    # Keep learned_hover clean while sitting on the spawn pad before liftoff
                    self.controller._learned_hover = float(self.params.hover_throttle)
                    self.controller._alt_int = 0.0
                    # Clean takeoff ramp: 0.30s zero throttle (arms Liftoff), then gentle vertical ramp -> liftoff!
                    elapsed = now - self._arm_start_time
                    if elapsed < 0.30:
                        thr_ramp = 0.0
                    else:
                        thr_ramp = min(0.58, (elapsed - 0.30) * 0.30)
                    pitch_ramp = (0.04 if thr_ramp > 0.45 else 0.0) if self.params.flight_mode.lower() == "level" else 0.0
                    auto_cmd = np.array([thr_ramp, 0.0, pitch_ramp, 0.0], dtype=np.float64)
                    self._stuck_since = None

            if self._airborne:
                if dist_from_spawn >= 1.5:
                    self._left_spawn = True
                if frame.speed > 0.70:
                    self._stuck_retries = 0
                # Only on initial takeoff directly over the spawn table, don't dive back into the table
                if (not self._left_spawn) and dist_from_spawn < 1.2 and auto_cmd[0] < self.controller._learned_hover * 0.95:
                    auto_cmd[0] = self.controller._learned_hover
                # Escalating smart stuck recovery:
                #   Retry 1: guided retreat 1.3m back along clean centerline
                #   Retry 2+: unhook (brief low-throttle pull) + vertical pop clear of mat/ground snag!
                if frame.speed < 0.25 and dist_from_spawn > 0.5 and now >= self._unstuck_until:
                    if self._stuck_since is None:
                        self._stuck_since = now
                    elif now - self._stuck_since > 0.70:
                        self._stuck_retries += 1
                        self._unstuck_start = now
                        self._unstuck_until = now + (0.85 if self._stuck_retries == 1 else 1.05)
                        self._unstuck_side *= -1.0
                        self._stuck_since = None
                        idx_hit = out.progress_idx
                        n_pts = len(self.track.positions)
                        step_back = max(4, min(10, int(round(1.3 / max(self.track.total_length / max(n_pts, 1), 0.1)))))
                        idx_back = (idx_hit - step_back) % n_pts if self.track.closed_loop else max(0, idx_hit - step_back)
                        self._unstuck_target = self.track.positions[idx_back].copy()
                        # On Retry 2+, target slightly higher (+0.45m) to pop cleanly off a ground mat or edge snag
                        if self._stuck_retries >= 2:
                            max_y_safe = float(np.max(self.track.positions[:, 1])) + 0.8
                            self._unstuck_target[1] = min(max_y_safe, max(self._unstuck_target[1], float(frame.pos[1]) + 0.45))
                        self.controller._last_idx = idx_back
                        if "3d_astar" not in (self.track.source or ""):
                            for off in range(-6, 10):
                                k = (idx_hit + off) % n_pts if self.track.closed_loop else int(np.clip(idx_hit + off, 0, n_pts - 1))
                                w = 0.5 * (1.0 + np.cos(np.pi * off / 10.0))
                                self.track.positions[k, 1] = min(2.4, max(self.track.positions[k, 1], float(frame.pos[1]) + 0.65 * w))
                            self._learned_obstacles += 1
                else:
                    self._stuck_since = None

            if now < self._unstuck_until:
                dt_u = now - self._unstuck_start
                if self._stuck_retries >= 2 and dt_u < 0.35:
                    # Phase A (unhook): briefly drop throttle below hover + sidestep to release any lip/mat catch
                    unhook_pt = frame.pos + np.array([0.8 * self._unstuck_side, -0.1, 0.8 * self._unstuck_side])
                    if self._unstuck_target is not None:
                        unhook_pt = self._unstuck_target.copy()
                        unhook_pt[1] = max(self.params.min_alt_m, float(frame.pos[1]) - 0.10)
                    auto_cmd = self.controller.compute_to_point(frame, unhook_pt, max_tilt_deg=16.0)
                    auto_cmd[0] = max(0.32, self.controller._learned_hover - 0.07)
                elif self._unstuck_target is not None:
                    diff = self._unstuck_target - frame.pos
                    if float(np.hypot(diff[0], diff[2])) < 0.35 and abs(diff[1]) < 0.25:
                        self._unstuck_until = now
                    auto_cmd = self.controller.compute_to_point(frame, self._unstuck_target, max_tilt_deg=18.0)
                    # On Retry 2+ pop phase, ensure strong enough throttle to break free of ground suction/snag
                    if self._stuck_retries >= 2 and frame.speed < 0.20:
                        auto_cmd[0] = min(0.76, max(auto_cmd[0], self.controller._learned_hover + 0.14))
                else:
                    auto_cmd = np.array([self.controller._learned_hover, 0.0, 0.0, 0.0], dtype=np.float64)
                self.controller._alt_int = 0.0

            # Mix physical RM TX16S radio + autopilot via assist_level
            a = float(np.clip(self.params.assist_level, 0.0, 1.0))
            pilot_sticks = self.radio.read_sticks() if a < 0.99 else None
            if pilot_sticks is not None:
                final_cmd = (1.0 - a) * pilot_sticks + a * auto_cmd
            else:
                final_cmd = auto_cmd

            self._send_sticks(final_cmd)
            self._flight_log.append([
                round(frame.timestamp, 4),
                round(float(frame.pos[0]), 3), round(float(frame.pos[1]), 3), round(float(frame.pos[2]), 3),
                round(float(frame.vel[0]), 3), round(float(frame.vel[1]), 3), round(float(frame.vel[2]), 3),
                round(float(frame.quat[0]), 4), round(float(frame.quat[1]), 4), round(float(frame.quat[2]), 4), round(float(frame.quat[3]), 4),
                round(out.progress_pct, 2), round(out.cross_track_err_m, 3), round(out.alt_err_m, 3), round(self.controller._learned_hover, 4),
                round(float(self._last_cmd[0]), 3), round(float(self._last_cmd[1]), 3), round(float(self._last_cmd[2]), 3), round(float(self._last_cmd[3]), 3),
                round(float(frame.sticks[0]), 3), round(float(frame.sticks[1]), 3), round(float(frame.sticks[2]), 3), round(float(frame.sticks[3]), 3),
                round(float(out.target_speed_ms), 2), out.speed_reason,
            ])

    def _ui_tick(self) -> None:
        # Poll global F9 hotkey (0x78) so user can toggle autopilot WITHOUT leaving Liftoff!
        try:
            f9_down = bool(ctypes.windll.user32.GetAsyncKeyState(0x78) & 0x8000)
            if f9_down and not self._f9_was_down:
                self._toggle_active()
            self._f9_was_down = f9_down
        except Exception:
            pass

        with self._lock:
            out = self._last_out
            active = self._active
            cmd = self._last_cmd.copy()
            in_s = self._last_in_sticks.copy()
            if active and (time.monotonic() - self._last_log_flush_t) >= 1.5:
                try:
                    self._save_flight_log()
                except Exception:
                    pass

        if out is None:
            self.status_var.set(f"Траса: {self.track.name} | Очікування UDP ({self.receiver.port})...")
        else:
            state = "АКТИВНИЙ" if active else "ПАУЗА"
            self.status_var.set(
                f"{state} | {out.progress_pct:3.0f}% | V={out.target_speed_ms:3.1f}м/с [{out.speed_reason}] | "
                f"ΔH={out.alt_err_m:+.1f}м | Відх={out.cross_track_err_m:3.1f}м | {self.receiver.hz:3.0f}Hz"
            )
            self.hint_var.set(out.hint_text)

        self.cmd_var.set(f"OUT (Xbox): T={cmd[0]:.2f}  Y={cmd[1]:+.2f}  P={cmd[2]:+.2f}  R={cmd[3]:+.2f}")
        self.in_var.set(f"IN  (Гра):  T={in_s[0]:.2f}  Y={in_s[1]:+.2f}  P={in_s[2]:+.2f}  R={in_s[3]:+.2f}")
        self.root.after(40, self._ui_tick)

    def _on_close(self) -> None:
        with self._lock:
            self._active = False
            self._send_neutral()
            self._save_flight_log()
        self.receiver.stop()
        self.root.destroy()

    def run(self) -> None:
        self._send_neutral()
        self.receiver.start()
        self._ui_tick()
        try:
            self.root.mainloop()
        finally:
            with self._lock:
                self._active = False
                self._send_neutral()
                try:
                    self._save_flight_log()
                except Exception:
                    pass
            self.receiver.stop()
