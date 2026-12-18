from __future__ import annotations

import tkinter as tk
from typing import Optional

import numpy as np

from .controller import AutopilotController, ControllerParams, GuidanceOutput
from .telemetry import TelemetryFrame, UdpTelemetryReceiver
from .track_builder import TrackProfile


class GhostSticksOverlay:
    """Always-on-top translucent Ghost-Sticks HUD rendered over Liftoff (Windows)."""

    def __init__(
        self,
        track: TrackProfile,
        port: int = 9001,
        params: Optional[ControllerParams] = None,
    ) -> None:
        self.track = track
        self.controller = AutopilotController(track, params or ControllerParams())
        self.receiver = UdpTelemetryReceiver(port=port)

        self.root = tk.Tk()
        self.root.title("Liftoff AI Flight Coach")
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.86)
        self.root.configure(bg="#0f172a")
        self.root.geometry("460x260+40+40")
        self.root.resizable(False, False)

        # Header info
        self.status_var = tk.StringVar(value=f"Траса: {track.name} | Очікування UDP...")
        self.hint_var = tk.StringVar(value="ЗАПУСТІТЬ ПОЛІТ У LIFTOFF")

        header = tk.Label(
            self.root,
            textvariable=self.status_var,
            bg="#0f172a",
            fg="#94a3b8",
            font=("Consolas", 9),
        )
        header.pack(pady=(6, 0))

        hint_lbl = tk.Label(
            self.root,
            textvariable=self.hint_var,
            bg="#0f172a",
            fg="#38bdf8",
            font=("Segoe UI", 12, "bold"),
        )
        hint_lbl.pack(pady=(2, 4))

        # Canvas for 2 stick boxes (Left: Throttle/Yaw, Right: Pitch/Roll)
        self.canvas = tk.Canvas(self.root, width=440, height=160, bg="#0f172a", highlightthickness=0)
        self.canvas.pack()

        # Speed scale slider + Flight Mode toggle at bottom
        ctrl_frame = tk.Frame(self.root, bg="#0f172a")
        ctrl_frame.pack(fill="x", padx=14, pady=(2, 6))
        tk.Label(ctrl_frame, text="Темп:", bg="#0f172a", fg="#cbd5e1", font=("Segoe UI", 9)).pack(side="left")
        self.speed_slider = tk.Scale(
            ctrl_frame,
            from_=20,
            to=100,
            orient="horizontal",
            bg="#0f172a",
            fg="#e2e8f0",
            troughcolor="#1e293b",
            highlightthickness=0,
            length=130,
            command=self._on_speed_change,
        )
        self.speed_slider.set(int(self.controller.params.speed_scale * 100))
        self.speed_slider.pack(side="left", padx=4)

        self.mode_var = tk.StringVar(value=self.controller.params.flight_mode.upper())
        self.mode_btn = tk.Button(
            ctrl_frame,
            textvariable=self.mode_var,
            bg="#0284c7",
            fg="#ffffff",
            relief="flat",
            width=7,
            command=self._toggle_mode,
        )
        self.mode_btn.pack(side="left", padx=6)

        reset_btn = tk.Button(
            ctrl_frame,
            text="Скинути",
            bg="#1e293b",
            fg="#e2e8f0",
            relief="flat",
            command=self.controller.reset,
        )
        reset_btn.pack(side="right")

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _toggle_mode(self) -> None:
        cur = self.controller.params.flight_mode.lower()
        nxt = "level" if cur == "acro" else "acro"
        self.controller.params.flight_mode = nxt
        self.mode_var.set(nxt.upper())

    def _on_speed_change(self, val: str) -> None:
        self.controller.params.speed_scale = float(val) / 100.0

    def _on_close(self) -> None:
        self.receiver.stop()
        self.root.destroy()

    def _draw_stick_box(
        self,
        cx: int,
        cy: int,
        half: int,
        label: str,
        pilot_x: float,
        pilot_y: float,
        target_x: float,
        target_y: float,
        y_is_throttle: bool = False,
    ) -> None:
        c = self.canvas
        c.create_rectangle(cx - half, cy - half, cx + half, cy + half, outline="#334155", fill="#1e293b", width=2)
        c.create_line(cx - half, cy, cx + half, cy, fill="#334155", dash=(3, 3))
        c.create_line(cx, cy - half, cx, cy + half, fill="#334155", dash=(3, 3))
        c.create_text(cx, cy + half + 12, text=label, fill="#94a3b8", font=("Consolas", 8))

        def to_px(vx: float, vy: float) -> tuple[float, float]:
            px = cx + np.clip(vx, -1.0, 1.0) * (half - 6)
            if y_is_throttle:
                # Throttle 0..1 -> bottom..top
                ny = (np.clip(vy, 0.0, 1.0) * 2.0) - 1.0
            else:
                ny = np.clip(vy, -1.0, 1.0)
            py = cy - ny * (half - 6)
            return float(px), float(py)

        px, py = to_px(pilot_x, pilot_y)
        tx, ty = to_px(target_x, target_y)

        # Vector arrow from pilot stick -> target ghost stick
        c.create_line(px, py, tx, ty, fill="#22c55e", width=2, arrow=tk.LAST)
        # Target ghost stick (green ring)
        c.create_oval(tx - 8, ty - 8, tx + 8, ty + 8, outline="#22c55e", width=2)
        # Pilot actual stick (solid white dot)
        c.create_oval(px - 5, py - 5, px + 5, py + 5, fill="#f8fafc", outline="#0f172a")

    def _tick(self) -> None:
        frame: Optional[TelemetryFrame] = self.receiver.get_latest()
        self.canvas.delete("all")

        if frame is None:
            self._draw_stick_box(120, 74, 62, "LEFT (THR / YAW)", 0.0, 0.0, 0.0, 0.3, y_is_throttle=True)
            self._draw_stick_box(320, 74, 62, "RIGHT (PITCH / ROLL)", 0.0, 0.0, 0.0, 0.0, y_is_throttle=False)
        else:
            out: GuidanceOutput = self.controller.compute(frame)
            self.status_var.set(
                f"{out.progress_pct:4.0f}% | ΔH={out.alt_err_m:+.1f}м | Відх={out.cross_track_err_m:3.1f}м | "
                f"V={out.current_speed_ms:3.1f}/{out.target_speed_ms:3.1f} | Hov={self.controller._learned_hover:.2f}"
            )
            self.hint_var.set(out.hint_text)
            ps = frame.sticks           # [thr, yaw, pitch, roll]
            ts = out.recommended_sticks # [thr, yaw, pitch, roll]
            self._draw_stick_box(120, 74, 62, "LEFT (THR / YAW)", ps[1], ps[0], ts[1], ts[0], y_is_throttle=True)
            self._draw_stick_box(320, 74, 62, "RIGHT (PITCH / ROLL)", ps[3], ps[2], ts[3], ts[2], y_is_throttle=False)

        self.root.after(20, self._tick)  # ~50 FPS UI refresh

    def run(self) -> None:
        self.receiver.start()
        self._tick()
        self.root.mainloop()
