from __future__ import annotations

import base64
import json
import math
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline, splprep, splev

from .config import TRACKS_OUTPUT_DIR, GameProfile
from .telemetry import TelemetryFrame, UdpTelemetryReceiver


@dataclass
class GateWaypoint:
    """Single gate or waypoint extracted from a Liftoff track."""

    index: int
    name: str
    pos: np.ndarray              # [x, y, z] in Unity meters
    normal: Optional[np.ndarray] = None  # desired fly-through direction unit vector


@dataclass
class TrackProfile:
    """Normalized, smoothed 3D racing track with curvature-based speed profile."""

    name: str
    source: str                  # "track_xml" | "recording_xml" | "udp_record"
    environment: str
    closed_loop: bool
    arc_lengths: np.ndarray      # (N,) cumulative distance s in meters
    positions: np.ndarray        # (N, 3) smooth 3D centerline [x, y, z]
    tangents: np.ndarray         # (N, 3) unit forward vectors
    curvatures: np.ndarray       # (N,) 1/radius in 1/m
    target_speeds: np.ndarray    # (N,) recommended m/s at 100% pace
    ref_sticks: Optional[np.ndarray] = None  # (N, 4) optional [thr, yaw, pitch, roll]
    clearances: Optional[np.ndarray] = None  # (N,) optional 3D obstacle clearance in meters
    gates: List[Dict] = field(default_factory=list)
    obstacles: List[Dict] = field(default_factory=list)
    ribbons: List[List[List[float]]] = field(default_factory=list)
    _pathfinder_result: Optional[object] = field(default=None, repr=False, compare=False)

    @property
    def total_length(self) -> float:
        return float(self.arc_lengths[-1]) if len(self.arc_lengths) else 0.0

    def save(self, path: Optional[Path] = None) -> Path:
        TRACKS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out = path or (TRACKS_OUTPUT_DIR / f"{_safe_filename(self.name)}.json")
        payload = {
            "name": self.name,
            "source": self.source,
            "environment": self.environment,
            "closed_loop": bool(self.closed_loop),
            "total_length_m": round(self.total_length, 3),
            "num_samples": int(len(self.arc_lengths)),
            "arc_lengths": np.round(self.arc_lengths, 4).tolist(),
            "positions": np.round(self.positions, 4).tolist(),
            "tangents": np.round(self.tangents, 5).tolist(),
            "curvatures": np.round(self.curvatures, 5).tolist(),
            "target_speeds": np.round(self.target_speeds, 3).tolist(),
            "ref_sticks": (
                np.round(self.ref_sticks, 4).tolist()
                if self.ref_sticks is not None
                else None
            ),
            "clearances": (
                np.round(self.clearances, 3).tolist()
                if self.clearances is not None
                else None
            ),
            "gates": self.gates,
            "obstacles": self.obstacles,
            "ribbons": self.ribbons,
        }
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: Path) -> "TrackProfile":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        ref = data.get("ref_sticks")
        clr = data.get("clearances")
        return cls(
            name=data["name"],
            source=data.get("source", "unknown"),
            environment=data.get("environment", "unknown"),
            closed_loop=bool(data.get("closed_loop", False)),
            arc_lengths=np.array(data["arc_lengths"], dtype=np.float64),
            positions=np.array(data["positions"], dtype=np.float64),
            tangents=np.array(data["tangents"], dtype=np.float64),
            curvatures=np.array(data["curvatures"], dtype=np.float64),
            target_speeds=np.array(data["target_speeds"], dtype=np.float64),
            ref_sticks=np.array(ref, dtype=np.float64) if ref is not None else None,
            clearances=np.array(clr, dtype=np.float64) if clr is not None else None,
            gates=data.get("gates", []),
            obstacles=data.get("obstacles", []),
            ribbons=data.get("ribbons", []),
        )


def _safe_filename(name: str) -> str:
    cleaned = "".join(c if (c.isalnum() or c in "-_") else "_" for c in name.strip())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "track"


def _compute_geometry_and_speeds(
    positions: np.ndarray,
    closed_loop: bool = False,
    v_min: float = 4.0,
    v_max: float = 22.0,
    a_lat_max: float = 18.0,
    a_accel: float = 12.0,
    a_brake: float = 14.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute arc length, unit tangents, curvature, and physically feasible speed profile."""
    diffs = np.diff(positions, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg_lens)])

    # First & second derivatives w.r.t. arc length s
    dp_ds = np.gradient(positions, arc, axis=0, edge_order=2)
    tangent_norms = np.linalg.norm(dp_ds, axis=1, keepdims=True)
    tangents = dp_ds / np.maximum(tangent_norms, 1e-6)

    d2p_ds2 = np.gradient(tangents, arc, axis=0, edge_order=2)
    curvatures = np.linalg.norm(d2p_ds2, axis=1)

    # Curvature-limited speed: v <= sqrt(a_lat_max / kappa)
    v_curv = np.sqrt(a_lat_max / np.maximum(curvatures, 1e-4))
    speeds = np.clip(v_curv, v_min, v_max)

    # Forward acceleration pass
    n = len(speeds)
    passes = 2 if closed_loop else 1
    for _ in range(passes):
        for i in range(1, n):
            ds = max(arc[i] - arc[i - 1], 1e-4)
            v_allow = math.sqrt(speeds[i - 1] ** 2 + 2.0 * a_accel * ds)
            if speeds[i] > v_allow:
                speeds[i] = v_allow
        # Backward braking pass
        for i in range(n - 2, -1, -1):
            ds = max(arc[i + 1] - arc[i], 1e-4)
            v_allow = math.sqrt(speeds[i + 1] ** 2 + 2.0 * a_brake * ds)
            if speeds[i] > v_allow:
                speeds[i] = v_allow
        if closed_loop:
            v_wrap = min(speeds[0], speeds[-1])
            speeds[0] = speeds[-1] = v_wrap

    return arc, tangents, curvatures, speeds


def _centripetal_catmull_rom(points: np.ndarray, closed_loop: bool, step_m: float) -> np.ndarray:
    """Zero-overshoot centripetal Catmull-Rom 3D spline passing strictly through every waypoint."""
    pts = np.asarray(points, dtype=np.float64)
    # Remove closing duplicate if already repeated
    if closed_loop and len(pts) > 2 and np.linalg.norm(pts[0] - pts[-1]) < 0.25:
        pts = pts[:-1]
    n = len(pts)
    if n < 3:
        return pts

    def _seg(p0, p1, p2, p3, n_pts):
        def tj(ti, pi, pj):
            d = float(np.linalg.norm(pj - pi))
            return ti + max(d, 1e-4) ** 0.5  # alpha = 0.5 (centripetal -> zero loops/overshoot!)
        t0 = 0.0
        t1 = tj(t0, p0, p1)
        t2 = tj(t1, p1, p2)
        t3 = tj(t2, p2, p3)
        ts = np.linspace(t1, t2, max(n_pts, 3), endpoint=False)[:, None]
        A1 = (t1 - ts) / (t1 - t0) * p0 + (ts - t0) / (t1 - t0) * p1
        A2 = (t2 - ts) / (t2 - t1) * p1 + (ts - t1) / (t2 - t1) * p2
        A3 = (t3 - ts) / (t3 - t2) * p2 + (ts - t2) / (t3 - t2) * p3
        B1 = (t2 - ts) / (t2 - t0) * A1 + (ts - t0) / (t2 - t0) * A2
        B2 = (t3 - ts) / (t3 - t1) * A2 + (ts - t1) / (t3 - t1) * A3
        return (t2 - ts) / (t2 - t1) * B1 + (ts - t1) / (t2 - t1) * B2

    chunks = []
    if closed_loop:
        for i in range(n):
            p0 = pts[(i - 1) % n]
            p1 = pts[i]
            p2 = pts[(i + 1) % n]
            p3 = pts[(i + 2) % n]
            d = float(np.linalg.norm(p2 - p1))
            chunks.append(_seg(p0, p1, p2, p3, max(4, int(d / max(step_m, 0.1)))))
        chunks.append(pts[0:1])
    else:
        ext = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
        for i in range(n - 1):
            p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
            d = float(np.linalg.norm(p2 - p1))
            chunks.append(_seg(p0, p1, p2, p3, max(4, int(d / max(step_m, 0.1)))))
        chunks.append(pts[-1:])
    return np.vstack(chunks)


def _apply_obstacle_repulsion(
    positions: np.ndarray,
    obstacles: List[Dict],
    gates: List[Dict],
    closed_loop: bool,
    clearance_m: float = 1.25,
) -> np.ndarray:
    """Smoothly bend spline points away from solid track obstacles while anchoring gate centers."""
    if not obstacles:
        return positions
    pos = positions.copy()
    gate_pts = np.array([g["pos"] for g in gates], dtype=np.float64) if gates else np.zeros((0, 3))
    obs_pts = np.array([o["pos"] for o in obstacles], dtype=np.float64)
    n = len(pos)

    # Pin indices closest to actual gates so repulsion never drags the line out of a gate
    pinned = np.zeros(n, dtype=bool)
    for gp in gate_pts:
        idx = int(np.argmin(np.linalg.norm(pos - gp, axis=1)))
        for k in range(-1, 2):
            if closed_loop:
                pinned[(idx + k) % n] = True
            elif 0 <= idx + k < n:
                pinned[idx + k] = True

    for _ in range(18):
        # 1. Push points laterally away from nearby obstacles (X-Z horizontal clearance)
        for i in range(n):
            if pinned[i]:
                continue
            for ob in obs_pts:
                # Only collide if drone altitude is within obstacle vertical band (0 .. ob_y + 1.1m)
                if pos[i, 1] > ob[1] + 1.15:
                    continue
                dx = pos[i, 0] - ob[0]
                dz = pos[i, 2] - ob[2]
                dist_xz = math.hypot(dx, dz)
                if dist_xz < clearance_m:
                    push = (clearance_m - dist_xz) * 0.45
                    if dist_xz < 1e-4:
                        dx, dz, dist_xz = 1.0, 0.0, 1.0
                    pos[i, 0] += (dx / dist_xz) * push
                    pos[i, 2] += (dz / dist_xz) * push
        # 2. Gentle Laplacian smoothing so the bent detour stays silky-smooth
        new_pos = pos.copy()
        for i in range(n):
            if pinned[i]:
                continue
            prev_i = (i - 1) % n if closed_loop else max(0, i - 1)
            next_i = (i + 1) % n if closed_loop else min(n - 1, i + 1)
            new_pos[i] = 0.65 * pos[i] + 0.175 * (pos[prev_i] + pos[next_i])
        pos = new_pos
    return pos


def build_spline_from_points(
    raw_positions: np.ndarray,
    name: str,
    source: str,
    environment: str = "Unknown",
    closed_loop: bool = False,
    step_m: float = 0.5,
    min_pt_dist: float = 0.25,
    smoothing: float = 1.5,
    raw_sticks: Optional[np.ndarray] = None,
    gates: Optional[List[Dict]] = None,
    obstacles: Optional[List[Dict]] = None,
    v_min: float = 4.0,
    v_max: float = 22.0,
    a_lat_max: float = 18.0,
) -> TrackProfile:
    """Filter duplicates, fit a smooth 3D spline (zero-overshoot Catmull-Rom for gates), avoid obstacles, compute speeds."""
    if len(raw_positions) < 4:
        raise ValueError("Need at least 4 distinct 3D points to build a track spline.")

    # Remove near-duplicate points (e.g., sitting on launch pad)
    keep = [0]
    for i in range(1, len(raw_positions)):
        if np.linalg.norm(raw_positions[i] - raw_positions[keep[-1]]) >= min_pt_dist:
            keep.append(i)
    pts = raw_positions[keep]
    sticks_kept = raw_sticks[keep] if raw_sticks is not None else None

    if len(pts) < 4:
        raise ValueError(
            "Drone barely moved (< 4 distinct points >= 0.25 m apart). "
            "Record a longer flight path."
        )

    ref_sticks = None
    if smoothing <= 0.01 and sticks_kept is None:
        # Gate-based track: use centripetal Catmull-Rom (passes strictly through every gate with zero ballooning!)
        smooth_pos = _centripetal_catmull_rom(pts, closed_loop=closed_loop, step_m=step_m)
        if obstacles:
            clearance = 1.35 if v_max <= 10.0 else 2.5
            smooth_pos = _apply_obstacle_repulsion(
                smooth_pos, obstacles=obstacles, gates=gates or [], closed_loop=closed_loop, clearance_m=clearance
            )
    else:
        if closed_loop and np.linalg.norm(pts[0] - pts[-1]) > 0.5:
            pts = np.vstack([pts, pts[0:1]])
            if sticks_kept is not None:
                sticks_kept = np.vstack([sticks_kept, sticks_kept[0:1]])

        raw_diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        total_raw_len = float(np.sum(raw_diffs))
        num_samples = max(40, int(total_raw_len / max(step_m, 0.1)))

        k = min(3, len(pts) - 1)
        s_param = smoothing * len(pts) * 0.02 if smoothing > 0 else 0.0
        tck, u_orig = splprep([pts[:, 0], pts[:, 1], pts[:, 2]], s=s_param, k=k, per=closed_loop)
        u_new = np.linspace(0.0, 1.0, num_samples)
        xs, ys, zs = splev(u_new, tck)
        smooth_pos = np.column_stack([xs, ys, zs])
        if sticks_kept is not None:
            ref_sticks = np.column_stack(
                [np.interp(u_new, u_orig, sticks_kept[:, j]) for j in range(4)]
            )

    arc, tangents, curvatures, speeds = _compute_geometry_and_speeds(
        smooth_pos, closed_loop=closed_loop, v_min=v_min, v_max=v_max, a_lat_max=a_lat_max
    )

    return TrackProfile(
        name=name,
        source=source,
        environment=environment,
        closed_loop=closed_loop,
        arc_lengths=arc,
        positions=smooth_pos,
        tangents=tangents,
        curvatures=curvatures,
        target_speeds=speeds,
        ref_sticks=ref_sticks,
        gates=gates or [],
        obstacles=obstacles or [],
    )


def build_profile_from_planned_positions(
    positions: np.ndarray,
    name: str,
    source: str,
    environment: str = "Unknown",
    closed_loop: bool = False,
    gates: Optional[List[Dict]] = None,
    obstacles: Optional[List[Dict]] = None,
    ribbons: Optional[List[List[List[float]]]] = None,
    v_min: float = 1.35,
    v_max: float = 10.5,
    a_lat_max: float = 5.5,
    pathfinder_result: Optional[object] = None,
) -> TrackProfile:
    """Create a TrackProfile with automatic difficulty-based speed optimization.

    Easy wide-open straights run up to full v_max (e.g. 10.5 m/s micro / 28 m/s 5"), while
    narrow obstacle clearances, sharp corners, and steep vertical transitions automatically
    trigger realistic early braking down to precision speed so every gate is hit dead-center.
    """
    pos = np.asarray(positions, dtype=np.float64)
    is_micro_scale = v_max <= 14.0
    a_accel = 7.5 if is_micro_scale else 18.0
    a_brake = 3.2 if is_micro_scale else 10.5

    arc, tangents, curvatures, speeds = _compute_geometry_and_speeds(
        pos,
        closed_loop=closed_loop,
        v_min=v_min,
        v_max=v_max,
        a_lat_max=a_lat_max,
        a_accel=a_accel,
        a_brake=a_brake,
    )

    # 1. Vertical climb/dive speed cap (prevents vertical overshoot when hopping over a bench or diving into a low gate)
    max_vy = 1.65 if is_micro_scale else 4.5
    vy_slope = np.abs(tangents[:, 1])
    v_vert = np.where(vy_slope > 0.08, max_vy / np.maximum(vy_slope, 0.08), v_max)
    speeds = np.minimum(speeds, np.clip(v_vert, v_min, v_max))

    # 2. 3D Obstacle Clearance difficulty cap (surgical speed in ultra-tight gaps, FULL MAX in open air!)
    clr = getattr(pathfinder_result, "clearances_m", None)
    if clr is not None and len(clr) == len(speeds):
        clr_arr = np.asarray(clr, dtype=np.float64)
        c_hard = 0.26 if is_micro_scale else 0.65   # ultra-tight (e.g. horse legs) -> v_min (~1.35 m/s)
        c_open = 0.80 if is_micro_scale else 2.00   # wide-open corridor -> full v_max!
        frac = np.clip((clr_arr - c_hard) / max(c_open - c_hard, 0.05), 0.0, 1.0)
        # Smooth ramp: surgical in narrow box/horse gaps, explosive punch once clear!
        v_clr = v_min + (v_max - v_min) * (frac ** 1.55)
        speeds = np.minimum(speeds, v_clr)
    else:
        clr_arr = None

    # 3. Extra lookahead safety margin: smooth minimum over ±1 sample so a single narrow gate center
    #    is preceded by a calm precision zone, then run exact asymmetric braking/acceleration passes!
    n = len(speeds)
    if n >= 3:
        s_pad = np.pad(speeds, (1, 1), mode="wrap" if closed_loop else "edge")
        speeds = np.minimum(speeds, np.minimum(s_pad[:-2], s_pad[2:]))

    for _ in range(2 if closed_loop else 1):
        # Backward early-braking pass (realistic a_brake so drone arrives ALREADY slowed down!)
        for i in range(n - 2, -1, -1):
            ds = max(arc[i + 1] - arc[i], 1e-4)
            speeds[i] = min(speeds[i], math.sqrt(speeds[i + 1] ** 2 + 2.0 * a_brake * ds))
        # Forward full-punch acceleration pass on easy exits
        for i in range(1, n):
            ds = max(arc[i] - arc[i - 1], 1e-4)
            speeds[i] = min(speeds[i], math.sqrt(speeds[i - 1] ** 2 + 2.0 * a_accel * ds))
        if closed_loop:
            v_wrap = min(speeds[0], speeds[-1])
            speeds[0] = speeds[-1] = v_wrap

    return TrackProfile(
        name=name,
        source=source,
        environment=environment,
        closed_loop=closed_loop,
        arc_lengths=arc,
        positions=pos,
        tangents=tangents,
        curvatures=curvatures,
        target_speeds=speeds,
        clearances=clr_arr,
        gates=gates or [],
        obstacles=obstacles or [],
        ribbons=ribbons or [],
        _pathfinder_result=pathfinder_result,
    )


def extract_from_recording_xml(
    xml_path: Path,
    name: Optional[str] = None,
    smoothing: float = 1.5,
    v_max: float = 22.0,
) -> TrackProfile:
    """Extract a smoothed track profile from Liftoff's LocalGhostStatesRecording XML."""
    root = ET.parse(xml_path).getroot()
    rec_name = name or (root.findtext("name") or xml_path.stem)
    env = root.findtext("environment") or "Unknown"
    layout = root.findtext("stateLayout") or ""
    states_el = root.find("statesByte")
    if states_el is None or not states_el.text:
        raise ValueError(f"No <statesByte> found in recording: {xml_path}")

    raw_bytes = base64.b64decode(states_el.text)
    if layout == "POSITION_STICKS" or len(raw_bytes) % 48 == 0:
        arr = np.frombuffer(raw_bytes, dtype="<f4").reshape(-1, 12).astype(np.float64)
        positions = arr[:, 0:3]
        sticks = arr[:, 7:11]
    else:
        raise ValueError(f"Unsupported stateLayout='{layout}' (bytes={len(raw_bytes)})")

    # Trim stationary launchpad samples at start/end
    moved = np.linalg.norm(positions - positions[0], axis=1) > 0.3
    if np.any(moved):
        start_idx = max(0, int(np.argmax(moved)) - 1)
        positions = positions[start_idx:]
        sticks = sticks[start_idx:]

    closed = bool(np.linalg.norm(positions[0] - positions[-1]) < 8.0 and len(positions) > 30)
    return build_spline_from_points(
        raw_positions=positions,
        name=rec_name,
        source="recording_xml",
        environment=env,
        closed_loop=closed,
        smoothing=smoothing,
        raw_sticks=sticks,
        v_max=v_max,
    )


def _extract_vec3(elem: ET.Element) -> Optional[np.ndarray]:
    """Try common Unity/Liftoff XML vector3 layouts (<x><y><z>, posX/posY/posZ, attributes)."""
    # 1. Direct child <x>, <y>, <z>
    x, y, z = elem.findtext("x"), elem.findtext("y"), elem.findtext("z")
    if x is not None and y is not None and z is not None:
        return np.array([float(x), float(y), float(z)], dtype=np.float64)
    # 2. Child <position>
    pos_el = elem.find("position") or elem.find("Position")
    if pos_el is not None:
        v = _extract_vec3(pos_el)
        if v is not None:
            return v
    # 3. posX / posY / posZ
    px, py, pz = elem.findtext("posX"), elem.findtext("posY"), elem.findtext("posZ")
    if px is not None and py is not None and pz is not None:
        return np.array([float(px), float(py), float(pz)], dtype=np.float64)
    # 4. XML attributes
    if all(k in elem.attrib for k in ("x", "y", "z")):
        return np.array(
            [float(elem.attrib["x"]), float(elem.attrib["y"]), float(elem.attrib["z"])],
            dtype=np.float64,
        )
    return None


def extract_from_track_xml(
    xml_path: Path,
    name: Optional[str] = None,
    closed_loop: bool = True,
    v_max: float = 22.0,
) -> TrackProfile:
    """Extract ordered gate/checkpoint coordinates from a Liftoff .track / Track Builder XML."""
    root = ET.parse(xml_path).getroot()
    track_name = name or root.findtext("name") or root.findtext("Name") or xml_path.stem
    env = root.findtext("environment") or root.findtext("Environment") or "Unknown"

    # Liftoff XML tracks store checkpoints / gates inside <blueprints> or <checkpoints> / <flags>
    # Collect any element with checkpoint/gate metadata or ordered checkpoint references
    gates: List[GateWaypoint] = []
    checkpoint_tags = ("checkpoint", "gate", "startgrid", "finish")

    # Pass 1: explicit <checkpoints> container if present
    cp_container = root.find(".//checkpoints") or root.find(".//Checkpoints")
    candidates = list(cp_container) if cp_container is not None else list(root.iter())

    idx = 0
    for elem in candidates:
        tag_l = elem.tag.lower()
        type_text = (
            elem.findtext("itemID")
            or elem.findtext("type")
            or elem.findtext("blueprintID")
            or elem.findtext("id")
            or ""
        ).lower()
        is_gate = (
            cp_container is not None
            or any(k in tag_l for k in checkpoint_tags)
            or any(k in type_text for k in checkpoint_tags)
        )
        if not is_gate:
            continue
        pos = _extract_vec3(elem)
        if pos is None:
            continue
        # Gate center is typically ~1.5 m above ground base pivot unless already elevated
        gate_pos = pos.copy()
        if "gate" in type_text and gate_pos[1] < 1.0:
            gate_pos[1] += 1.5
        gates.append(GateWaypoint(index=idx, name=type_text or elem.tag, pos=gate_pos))
        idx += 1

    if len(gates) < 3:
        raise ValueError(
            f"Found only {len(gates)} gate/checkpoint coordinates in {xml_path}. "
            "Open the track in Liftoff Track Builder -> Save to generate an XML track, "
            "or use 'record' mode via UDP."
        )

    gate_positions = np.array([g.pos for g in gates], dtype=np.float64)
    gate_dicts = [
        {"index": g.index, "name": g.name, "pos": np.round(g.pos, 3).tolist()}
        for g in gates
    ]

    # Use smoothing=0 so the spline passes cleanly through every gate center!
    return build_spline_from_points(
        raw_positions=gate_positions,
        name=track_name,
        source="track_xml",
        environment=env,
        closed_loop=closed_loop,
        smoothing=0.0,
        gates=gate_dicts,
        v_max=v_max,
    )


def record_track_via_udp(
    name: str,
    port: int = 9001,
    closed_loop: bool = True,
    smoothing: float = 1.5,
    v_min: float = 4.0,
    v_max: float = 18.0,
    a_lat_max: float = 18.0,
    step_m: float = 0.5,
    min_pt_dist: float = 0.25,
) -> TrackProfile:
    """Record a track automatically via Liftoff UDP while flying slowly (e.g., Horizon/Level mode).

    Pressing R in Liftoff cleanly resets the current recording so crashes don't pollute the track.
    Press Ctrl+C when the lap is finished to smooth and save the track.
    """
    positions: List[np.ndarray] = []
    sticks: List[np.ndarray] = []
    last_ts: Optional[float] = None

    def _on_frame(frame: TelemetryFrame) -> None:
        nonlocal last_ts
        # Detect drone reset in Liftoff (timestamp jumps back near 0) -> start a fresh lap!
        if last_ts is not None and frame.timestamp < last_ts - 1.0:
            positions.clear()
            sticks.clear()
        last_ts = frame.timestamp
        if not positions or np.linalg.norm(frame.pos - positions[-1]) >= min_pt_dist:
            positions.append(frame.pos.copy())
            sticks.append(frame.sticks.copy())

    rx = UdpTelemetryReceiver(port=port, on_frame=_on_frame)
    rx.start()
    print(f"[UDP Recorder] Listening on 127.0.0.1:{port} (min_dist={min_pt_dist}m, vmax={v_max}m/s)")
    print("Fly one calm lap (press R in-game to restart recording if you crash). Press Ctrl+C when done.")
    try:
        while True:
            time.sleep(0.25)
            latest = rx.get_latest()
            if latest is None:
                print("\rWaiting for Liftoff UDP packets... (click inside game window & fly)", end="", flush=True)
            else:
                print(
                    f"\rRecorded pts={len(positions):4d} | Pos=({latest.pos[0]:6.2f}, {latest.pos[1]:5.2f}, {latest.pos[2]:6.2f}) "
                    f"| Speed={latest.speed:4.1f} m/s | {rx.hz:4.0f} Hz   ",
                    end="",
                    flush=True,
                )
    except KeyboardInterrupt:
        print("\nStopping recording and generating smooth racing spline...")
    finally:
        rx.stop()

    if len(positions) < 10:
        raise RuntimeError("Too few points recorded. Make sure Liftoff is running and you flew along the track.")

    return build_spline_from_points(
        raw_positions=np.array(positions, dtype=np.float64),
        name=name,
        source="udp_record",
        environment="Liftoff_Live",
        closed_loop=closed_loop,
        step_m=step_m,
        min_pt_dist=min_pt_dist,
        smoothing=smoothing,
        raw_sticks=np.array(sticks, dtype=np.float64),
        v_min=v_min,
        v_max=v_max,
        a_lat_max=a_lat_max,
    )


def scan_liftoff_files(profile: GameProfile) -> Dict[str, List[Path]]:
    """Discover local .track XML files and flight recordings for a game profile."""
    tracks: List[Path] = []
    recordings: List[Path] = []
    seen = set()

    for d in profile.track_search_dirs:
        if not d.exists():
            continue
        for ext in ("*.track", "*.xml"):
            for p in d.rglob(ext):
                if p.resolve() not in seen:
                    seen.add(p.resolve())
                    tracks.append(p)

    if profile.recordings_dir.exists():
        for p in profile.recordings_dir.rglob("*.xml"):
            if p.resolve() not in seen:
                seen.add(p.resolve())
                recordings.append(p)

    return {"tracks": sorted(tracks), "recordings": sorted(recordings)}


def render_track_preview(
    track: TrackProfile,
    out_png: Optional[Path] = None,
    pathfinder_result: Optional[object] = None,
) -> Path:
    """Save a crisp 3D + top-down speed-colored visualization of the extracted track."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    TRACKS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = out_png or (TRACKS_OUTPUT_DIR / f"{_safe_filename(track.name)}_preview.png")

    pos = track.positions
    spd = track.target_speeds
    pf = pathfinder_result if pathfinder_result is not None else getattr(track, "_pathfinder_result", None)

    fig = plt.figure(figsize=(13, 6.0), dpi=135)
    fig.patch.set_facecolor("#12161f")

    # Left: Top-Down (X-Z in Unity)
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.set_facecolor("#1a202c")
    if pf is not None and hasattr(pf, "occupied_topdown"):
        occ_td = pf.occupied_topdown
        nx, nz = occ_td.shape
        ext = [
            pf.grid_origin[0], pf.grid_origin[0] + nx * pf.voxel_size,
            pf.grid_origin[2], pf.grid_origin[2] + nz * pf.voxel_size,
        ]
        ax1.imshow(occ_td.T, origin="lower", extent=ext, cmap="Greys", alpha=0.55, aspect="equal", zorder=1)
    if track.ribbons:
        for idx_r, poly in enumerate(track.ribbons):
            if len(poly) >= 2:
                rarr = np.asarray(poly, dtype=np.float64)
                ax1.plot(
                    rarr[:, 0], rarr[:, 2], color="#facc15", linewidth=2.2, linestyle="--",
                    label="Ribbons (Tape)" if idx_r == 0 else None, zorder=3,
                )
    sc1 = ax1.scatter(pos[:, 0], pos[:, 2], c=spd, cmap="plasma", s=10, zorder=4)
    ax1.scatter(pos[0, 0], pos[0, 2], color="#00ff88", s=80, marker="^", label="Start", zorder=5)
    if track.obstacles:
        opts = np.array([o["pos"] for o in track.obstacles], dtype=np.float64)
        ax1.scatter(opts[:, 0], opts[:, 2], color="#ef4444", s=45, marker="s", edgecolors="white", label=f"XML Props ({len(opts)})", zorder=6)
    if track.gates:
        gpts = np.array([g["pos"] for g in track.gates], dtype=np.float64)
        ax1.scatter(gpts[:, 0], gpts[:, 2], color="#38bdf8", s=55, marker="o", edgecolors="white", label=f"Gates/Pts ({len(gpts)})", zorder=7)
        for idx_g, g in enumerate(track.gates):
            ax1.text(g["pos"][0], g["pos"][2], f" G{idx_g + 1}", color="#f8fafc", fontsize=8, fontweight="bold", zorder=8)
    ax1.set_title(f"{track.name} — Top-Down (X-Z)", color="white")
    ax1.set_xlabel("X Right (m)", color="#cbd5e1")
    ax1.set_ylabel("Z Forward (m)", color="#cbd5e1")
    ax1.axis("equal")
    ax1.grid(True, alpha=0.2, color="white")
    ax1.tick_params(colors="#cbd5e1")
    ax1.legend(facecolor="#1a202c", labelcolor="white", fontsize=8)
    cb = fig.colorbar(sc1, ax=ax1, shrink=0.8)
    cb.set_label("Target Speed (m/s)", color="white")
    cb.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(cb.ax.axes, "yticklabels"), color="white")

    # Right: 3D View (Unity X, Z, Y-Up)
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.set_facecolor("#1a202c")
    ax2.scatter(pos[:, 0], pos[:, 2], pos[:, 1], c=spd, cmap="plasma", s=8)
    ax2.plot(pos[:, 0], pos[:, 2], pos[:, 1], color="#64748b", alpha=0.35, linewidth=1)
    ax2.scatter(pos[0, 0], pos[0, 2], pos[0, 1], color="#00ff88", s=80, marker="^")
    if track.ribbons:
        for poly in track.ribbons:
            if len(poly) >= 2:
                rarr = np.asarray(poly, dtype=np.float64)
                ax2.plot(rarr[:, 0], rarr[:, 2], rarr[:, 1], color="#facc15", linewidth=1.8, linestyle="--")
    if track.obstacles:
        opts = np.array([o["pos"] for o in track.obstacles], dtype=np.float64)
        ax2.scatter(opts[:, 0], opts[:, 2], opts[:, 1], color="#ef4444", s=36, marker="s", edgecolors="white")
    if track.gates:
        gpts = np.array([g["pos"] for g in track.gates], dtype=np.float64)
        ax2.scatter(gpts[:, 0], gpts[:, 2], gpts[:, 1], color="#38bdf8", s=36, marker="o", edgecolors="white")
    ax2.set_title(f"3D Path ({track.total_length:.1f} m, Y={pos[:,1].min():.2f}..{pos[:,1].max():.2f}m)", color="white")
    ax2.set_xlabel("X (m)", color="#cbd5e1")
    ax2.set_ylabel("Z (m)", color="#cbd5e1")
    ax2.set_zlabel("Y Alt (m)", color="#cbd5e1")
    ax2.tick_params(colors="#cbd5e1")

    plt.tight_layout()
    fig.savefig(png_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return png_path
