from __future__ import annotations

import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .config import DEFAULT_UDP_HOST, DEFAULT_UDP_PORT

# 20 float32 values = 80 bytes matching config.DEFAULT_STREAM_FORMAT
PACKET_STRUCT = struct.Struct("<20f")


@dataclass
class TelemetryFrame:
    """Single physics sample from Liftoff UDP telemetry (Unity Left-Handed, Y-Up)."""

    timestamp: float
    pos: np.ndarray       # [x_right, y_up, z_fwd] in meters
    quat: np.ndarray      # [qx, qy, qz, qw]
    vel: np.ndarray       # [vx, vy, vz] in m/s
    ang_vel: np.ndarray   # [pitch, roll, yaw] gyro rates in deg/s
    sticks: np.ndarray    # [throttle, yaw, pitch, roll]
    battery: np.ndarray   # [voltage, percentage]
    recv_time: float      # local monotonic wall time

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.vel))

    @classmethod
    def from_bytes(cls, data: bytes, recv_time: Optional[float] = None) -> "TelemetryFrame":
        if len(data) != PACKET_STRUCT.size:
            raise ValueError(
                f"Expected {PACKET_STRUCT.size} bytes (20 floats), got {len(data)} bytes. "
                "Verify TelemetryConfiguration.json StreamFormat."
            )
        vals = PACKET_STRUCT.unpack(data)
        # Empirically verified on live Liftoff Micro Drones UDP (last_flight.csv):
        # - vals[14] (Throttle) arrives in [-1.0 .. +1.0] (-1.0 = 0% throttle) -> normalize to [0.0 .. 1.0].
        # - vals[17] (Roll) arrives with +left/-right -> negate to standard +right.
        thr_norm = float(np.clip((vals[14] + 1.0) * 0.5, 0.0, 1.0))
        sticks = np.array([thr_norm, vals[15], vals[16], -vals[17]], dtype=np.float64)
        return cls(
            timestamp=float(vals[0]),
            pos=np.array(vals[1:4], dtype=np.float64),
            quat=np.array(vals[4:8], dtype=np.float64),
            vel=np.array(vals[8:11], dtype=np.float64),
            ang_vel=np.array(vals[11:14], dtype=np.float64),
            sticks=sticks,
            battery=np.array(vals[18:20], dtype=np.float64),
            recv_time=recv_time if recv_time is not None else time.monotonic(),
        )


def quat_to_rot_matrix(q: np.ndarray) -> np.ndarray:
    """Convert Liftoff Unity quaternion [qx, qy, qz, qw] to 3x3 body->world matrix.

    Empirically verified against real Liftoff airborne flight physics
    (0.9974 cosine similarity between R @ [0,1,0] and actual world thrust vector).
    """
    x, y, z, w = q
    norm = np.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-9:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


class UdpTelemetryReceiver:
    """Background UDP listener for Liftoff real-time telemetry."""

    def __init__(
        self,
        host: str = DEFAULT_UDP_HOST,
        port: int = DEFAULT_UDP_PORT,
        on_frame: Optional[Callable[[TelemetryFrame], None]] = None,
    ) -> None:
        self.host = host
        self.port = port
        self.on_frame = on_frame
        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.latest: Optional[TelemetryFrame] = None
        self.packet_count: int = 0
        self.raw_packet_count: int = 0
        self.last_error: Optional[str] = None
        self.hz: float = 0.0
        self._last_hz_time: float = time.monotonic()
        self._last_hz_count: int = 0

    def start(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self._sock.settimeout(0.2)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def get_latest(self) -> Optional[TelemetryFrame]:
        with self._lock:
            return self.latest

    def _loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                data, _ = self._sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            now = time.monotonic()
            self.raw_packet_count += 1
            try:
                frame = TelemetryFrame.from_bytes(data, recv_time=now)
                self.last_error = None
            except ValueError as exc:
                self.last_error = str(exc)
                continue
            with self._lock:
                self.latest = frame
                self.packet_count += 1
                dt = now - self._last_hz_time
                if dt >= 0.5:
                    self.hz = (self.packet_count - self._last_hz_count) / dt
                    self._last_hz_time = now
                    self._last_hz_count = self.packet_count
            if self.on_frame is not None:
                self.on_frame(frame)
