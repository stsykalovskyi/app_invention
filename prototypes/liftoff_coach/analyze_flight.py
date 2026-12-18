"""Analyze last_flight.csv against the target TrackProfile and generate a diagnostic PNG."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .track_builder import TrackProfile


def main() -> int:
    base = Path(__file__).resolve().parent
    log_path = base / "logs" / "last_flight.csv"
    track_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (base / "tracks" / "BasketballCourt_01_-_Gym_Class.json")
    if not log_path.exists():
        print("No last_flight.csv found.")
        return 1

    rows = list(csv.DictReader(log_path.open(encoding="utf-8")))
    print(f"Total rows: {len(rows)}")
    step = max(1, len(rows) // 25)
    for i in range(0, len(rows), step):
        r = rows[i]
        print(
            f"[{i:4d}] t={float(r['t']):6.2f} pos=({float(r['px']):6.2f},{float(r['py']):5.2f},{float(r['pz']):6.2f}) "
            f"v=({float(r['vx']):5.2f},{float(r['vy']):5.2f},{float(r['vz']):5.2f}) "
            f"prog={float(r['progress_pct']):5.1f}% err={float(r['cross_err']):4.2f} hov={float(r['learned_hover']):.3f} "
            f"out=({r['out_T']},{r['out_Y']},{r['out_P']},{r['out_R']}) "
            f"in=({r['in_T']},{r['in_Y']},{r['in_P']},{r['in_R']})"
        )

    track = TrackProfile.load(track_path)
    pos = np.array([[float(r["px"]), float(r["py"]), float(r["pz"])] for r in rows])
    t = np.array([float(r["t"]) for r in rows])
    out_t = np.array([float(r["out_T"]) for r in rows])
    in_t = np.array([float(r["in_T"]) for r in rows])
    out_p = np.array([float(r["out_P"]) for r in rows])
    in_p = np.array([float(r["in_P"]) for r in rows])
    out_r = np.array([float(r["out_R"]) for r in rows])
    in_r = np.array([float(r["in_R"]) for r in rows])
    out_y = np.array([float(r["out_Y"]) for r in rows])
    in_y = np.array([float(r["in_Y"]) for r in rows])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=130)
    fig.patch.set_facecolor("#12161f")
    for ax in axes:
        ax.set_facecolor("#1a202c")
        ax.tick_params(colors="#cbd5e1")
        ax.grid(True, alpha=0.2, color="white")

    # 1. Top-down X-Z
    ax = axes[0]
    ax.plot(track.positions[:, 0], track.positions[:, 2], color="#38bdf8", linewidth=2, label="Target Spline")
    if track.gates:
        g = np.array([gt["pos"] for gt in track.gates])
        ax.scatter(g[:, 0], g[:, 2], color="#38bdf8", s=50, edgecolors="white", zorder=5)
        for k, gt in enumerate(track.gates):
            ax.text(gt["pos"][0], gt["pos"][2], f" G{k+1}", color="white", fontsize=8)
    ax.plot(pos[:, 0], pos[:, 2], color="#f97316", linewidth=2.2, label="Actual Drone")
    ax.scatter(pos[0, 0], pos[0, 2], color="#22c55e", s=70, marker="^", label="Spawn", zorder=6)
    ax.scatter(pos[-1, 0], pos[-1, 2], color="#ef4444", s=70, marker="x", label="End", zorder=6)
    ax.set_title("Top-Down (X-Z)", color="white")
    ax.axis("equal")
    ax.legend(facecolor="#1a202c", labelcolor="white", fontsize=8)

    # 2. Altitude Y vs Time
    ax = axes[1]
    ax.plot(t - t[0], pos[:, 1], color="#f97316", linewidth=2, label="Actual Alt Y (m)")
    ax.axhline(0.58, color="#38bdf8", linestyle="--", label="Gate Alt (~0.58m)")
    ax.plot(t - t[0], out_t * 3.0, color="#22c55e", alpha=0.7, label="out_T * 3")
    ax.plot(t - t[0], in_t * 3.0, color="#a855f7", alpha=0.7, linestyle=":", label="in_T * 3")
    ax.set_title("Altitude & Throttle vs Time", color="white")
    ax.set_xlabel("Seconds", color="#cbd5e1")
    ax.legend(facecolor="#1a202c", labelcolor="white", fontsize=8)

    # 3. Pitch / Roll / Yaw OUT vs IN
    ax = axes[2]
    ax.plot(t - t[0], out_p, color="#38bdf8", label="out_P")
    ax.plot(t - t[0], in_p, color="#38bdf8", linestyle="--", label="in_P")
    ax.plot(t - t[0], out_r, color="#f97316", label="out_R")
    ax.plot(t - t[0], in_r, color="#f97316", linestyle="--", label="in_R")
    ax.plot(t - t[0], out_y, color="#22c55e", label="out_Y")
    ax.plot(t - t[0], in_y, color="#22c55e", linestyle="--", label="in_Y")
    ax.set_title("Sticks OUT vs IN", color="white")
    ax.set_xlabel("Seconds", color="#cbd5e1")
    ax.legend(facecolor="#1a202c", labelcolor="white", fontsize=7, ncol=2)

    out_png = base / "logs" / "last_flight_plot.png"
    plt.tight_layout()
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved plot: {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
