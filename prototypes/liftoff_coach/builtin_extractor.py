"""Automatic built-in track & race extractor for Liftoff and Liftoff: Micro Drones."""
from __future__ import annotations

import re
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import GameProfile, get_game_profiles
from .pathfinder_3d import _euler_deg_to_rot_matrix_unity, plan_collision_free_path
from .scene_colliders import extract_scene_colliders
from .track_builder import TrackProfile, build_profile_from_planned_positions, build_spline_from_points

UNITY_FALLBACK_VERSION = "2022.3.62f3"


@dataclass
class BuiltinTrackRecord:
    track_id: str
    name: str
    environment: str
    contains_collectables: bool
    xml_text: str
    source_file: str


@dataclass
class BuiltinRaceRecord:
    race_id: str
    name: str
    track_id: str
    num_passages: int
    xml_text: str
    source_file: str


@dataclass
class ActiveTrackInfo:
    environment: str
    track_name: str
    track_id: str
    flags: str


def _parse_blueprint_map(track_root: ET.Element) -> Dict[str, dict]:
    """Map instanceID -> blueprint geometry dict from a Liftoff <Track> XML."""
    bps: Dict[str, dict] = {}
    for bp in track_root.findall("blueprints/TrackBlueprint"):
        iid = bp.findtext("instanceID")
        if iid is None:
            continue
        item_id = bp.findtext("itemID") or ""
        xsi_type = bp.attrib.get("{http://www.w3.org/2001/XMLSchema-instance}type", "")
        pos = np.array(
            [
                float(bp.findtext("position/x") or 0.0),
                float(bp.findtext("position/y") or 0.0),
                float(bp.findtext("position/z") or 0.0),
            ],
            dtype=np.float64,
        )
        rot = np.array(
            [
                float(bp.findtext("rotation/x") or 0.0),
                float(bp.findtext("rotation/y") or 0.0),
                float(bp.findtext("rotation/z") or 0.0),
            ],
            dtype=np.float64,
        )
        dim_el = bp.find("dimensions")
        dims = None
        if dim_el is not None:
            dims = np.array(
                [
                    float(dim_el.findtext("x") or 0.0),
                    float(dim_el.findtext("y") or 0.0),
                    float(dim_el.findtext("z") or 0.0),
                ],
                dtype=np.float64,
            )
        ribbon_pts: List[List[float]] = []
        for rap in bp.findall("attachPoints/RibbonAttachPoint"):
            p_el = rap.find("position")
            if p_el is not None:
                ribbon_pts.append([
                    round(float(p_el.findtext("x") or 0.0), 3),
                    round(float(p_el.findtext("y") or 0.0), 3),
                    round(float(p_el.findtext("z") or 0.0), 3),
                ])

        bps[iid] = {
            "instance_id": iid,
            "item_id": item_id,
            "xsi_type": xsi_type,
            "pos": pos,
            "rot": rot,
            "dims": dims,
            "ribbon_points": ribbon_pts,
        }
    return bps


def _extract_xml_obstacles_and_ribbons(
    bps: Dict[str, dict],
    skip_ids: Optional[set] = None,
) -> Tuple[List[dict], List[List[List[float]]]]:
    """Extract solid track XML props and caution-tape ribbon polylines (never treating gates as solid blocks)."""
    obstacles: List[dict] = []
    ribbons: List[List[List[float]]] = []
    skip_words = (
        "checkpoint", "spawn", "tape", "ribbon", "trigger", "balloon",
        "collectable", "arrow", "light", "sign", "airgate", "gateled", "hoop", "divegate",
    )
    skip_set = skip_ids or set()
    for bp in bps.values():
        if bp["instance_id"] in skip_set:
            continue
        item_l = bp["item_id"].lower()
        xsi_l = bp["xsi_type"].lower()
        if bp.get("ribbon_points") and len(bp["ribbon_points"]) >= 2:
            ribbons.append(bp["ribbon_points"])
            continue
        if any(w in item_l or w in xsi_l for w in skip_words):
            continue
        obs = {
            "name": bp["item_id"],
            "pos": np.round(bp["pos"], 3).tolist(),
            "rot": np.round(bp["rot"], 2).tolist(),
        }
        if bp["dims"] is not None:
            obs["dims"] = np.round(bp["dims"], 3).tolist()
        obstacles.append(obs)
    return obstacles, ribbons


# Exact Unity-measured trigger center offsets (local prefab frame) & opening dims (thin axis = fly-through axis)
# for all 11 fixed-size gate prefabs across Liftoff: Micro Drones built-in races.
_FIXED_GATE_SPECS: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {
    "airgatepopupcircle01":             ((0.0, +0.281, 0.0), (0.42, 0.42, 0.02)),
    "airgatepopupcirclestanding01":     ((0.0, +0.313, 0.0), (0.42, 0.42, 0.02)),
    "airgatepopupcirclehanging01":      ((0.0, -0.359, 0.0), (0.42, 0.42, 0.02)),
    "airgatepopuprectanglestanding01":  ((0.0, +0.313, 0.0), (0.42, 0.42, 0.02)),
    "gateledhoopd72cm01":               ((0.0, +0.385, 0.0), (0.02, 0.72, 0.72)),
    "gateledhoopd48cm01":               ((0.0, +0.270, 0.0), (0.02, 0.49, 0.49)),
    "gateledhexagon48cm01":             ((0.0, +0.273, 0.0), (0.55, 0.49, 0.02)),
    "watercheckpoint01":                ((0.0, +0.850, 0.0), (1.10, 0.94, 1.10)),
    "watercheckpoint02":                ((0.0, +0.730, 0.0), (1.14, 0.73, 1.16)),
    "watercheckpoint04":                ((0.0, +0.841, 0.0), (0.90, 0.73, 0.06)),
}


def _apply_fixed_gate_geometry(
    pos: np.ndarray,
    rot: np.ndarray,
    item_id: str,
    is_micro: bool,
    is_second_pass: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Shift a fixed-size gate pivot to its real Unity trigger opening center and return its opening dims."""
    item_l = item_id.lower()
    R = _euler_deg_to_rot_matrix_unity(float(rot[0]), float(rot[1]), float(rot[2]))
    if "watercheckpoint03" in item_l:
        # Double-decker floating pontoon: Pass 1 upper opening (X-axis, +1.83m), Pass 2 lower (Z-axis, +0.85m)
        if is_second_pass:
            off = np.array([0.0, 0.850, 0.017], dtype=np.float64)
            dims = np.array([1.10, 0.94, 0.12], dtype=np.float64)
        else:
            off = np.array([0.0, 1.826, 0.017], dtype=np.float64)
            dims = np.array([0.12, 0.94, 1.10], dtype=np.float64)
        return pos + R @ off, dims
    spec = _FIXED_GATE_SPECS.get(item_l)
    if spec is not None:
        off_t, dims_t = spec
        off = np.array(off_t, dtype=np.float64)
        dims = np.array(dims_t, dtype=np.float64)
        return pos + R @ off, dims
    if pos[1] < 0.25:
        out = pos.copy()
        out[1] += 0.85 if is_micro else 1.6
        return out, None
    return pos, None


def load_builtin_catalog(
    game_key: str = "micro",
    max_bundle_mb: float = 2.0,
    include_bundles: Optional[bool] = None,
) -> Tuple[Dict[str, BuiltinTrackRecord], Dict[str, BuiltinRaceRecord]]:
    """Read built-in <Track> and <Race> XML assets from Liftoff / Micro Drones via UnityPy."""
    try:
        import UnityPy
        import UnityPy.config
    except ImportError as exc:
        raise RuntimeError(
            "UnityPy is required to extract built-in game tracks. "
            "Install it with: python -m pip install UnityPy"
        ) from exc

    UnityPy.config.FALLBACK_UNITY_VERSION = UNITY_FALLBACK_VERSION
    warnings.filterwarnings("ignore")

    prof: GameProfile = get_game_profiles()[game_key]
    data_dirs = list(prof.steam_dir.glob("*_Data"))
    if not data_dirs:
        raise FileNotFoundError(f"Could not find *_Data folder in {prof.steam_dir}")
    data_dir = data_dirs[0]

    candidate_files: List[Path] = []
    # 1. resources.assets holds nearly all Micro Drones built-in tracks & races in ~0.5s
    res_assets = data_dir / "resources.assets"
    if res_assets.exists():
        candidate_files.append(res_assets)

    # 2. Small Addressables bundles (<= max_bundle_mb) hold Liftoff's 85 tracks & 85 races + tutorials
    scan_bundles = (game_key != "micro") if include_bundles is None else include_bundles
    aa_dir = data_dir / "StreamingAssets" / "aa" / "StandaloneWindows64"
    max_bytes = int(max_bundle_mb * 1024 * 1024)
    if scan_bundles and aa_dir.exists():
        for bpath in sorted(aa_dir.glob("*.bundle"), key=lambda p: p.stat().st_size):
            if bpath.stat().st_size <= max_bytes:
                candidate_files.append(bpath)

    tracks: Dict[str, BuiltinTrackRecord] = {}
    races: Dict[str, BuiltinRaceRecord] = {}

    for fpath in candidate_files:
        try:
            env = UnityPy.load(str(fpath))
        except Exception:
            continue
        for obj in env.objects:
            if obj.type.name != "TextAsset":
                continue
            try:
                ta = obj.read()
                raw = getattr(ta, "m_Script", b"")
                text = raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw)
                head = text[:300]
                if "<Track " in head:
                    root = ET.fromstring(text)
                    tid = root.findtext("localID/str")
                    if tid and tid not in tracks:
                        tracks[tid] = BuiltinTrackRecord(
                            track_id=tid,
                            name=root.findtext("name") or tid,
                            environment=root.findtext("environment") or "Unknown",
                            contains_collectables=(root.findtext("containsCollectableItems") or "").lower() == "true",
                            xml_text=text,
                            source_file=fpath.name,
                        )
                elif "<Race " in head:
                    root = ET.fromstring(text)
                    rid = root.findtext("localID/str")
                    dep = root.findtext("dependencies/dependency/str") or ""
                    if rid and rid not in races:
                        races[rid] = BuiltinRaceRecord(
                            race_id=rid,
                            name=root.findtext("name") or rid,
                            track_id=dep,
                            num_passages=len(root.findall("checkPointPassages/RaceCheckpointPassage")),
                            xml_text=text,
                            source_file=fpath.name,
                        )
            except Exception:
                continue

    return tracks, races


def detect_active_track_from_log(game_key: str = "micro") -> Optional[ActiveTrackInfo]:
    """Parse the most recent 'Level setup:' block from Liftoff / Micro Drones Player.log."""
    prof = get_game_profiles()[game_key]
    log_path = prof.appdata_dir / "Player.log"
    if not log_path.exists():
        return None

    text = log_path.read_text(encoding="utf-8", errors="ignore")
    blocks = text.split("Level setup:")
    if len(blocks) < 2:
        return None

    last_block = blocks[-1][:1200]
    env_m = re.search(r"Environment:\s*(.+)", last_block)
    flags_m = re.search(r"Flags:\s*(.+)", last_block)
    # Find the Type: TRACK section specifically (ignore Type: DRONE above it)
    track_m = re.search(
        r"Type:\s*TRACK\s*\r?\n\s*Name:\s*(.+?)\s*\r?\n\s*Status:.*?\r?\n\s*Local ID:\s*([0-9a-fA-F-]+)",
        last_block,
        re.DOTALL,
    )
    if not track_m:
        return None

    return ActiveTrackInfo(
        environment=(env_m.group(1).strip() if env_m else "Unknown"),
        track_name=track_m.group(1).strip(),
        track_id=track_m.group(2).strip(),
        flags=(flags_m.group(1).strip() if flags_m else ""),
    )


def _solve_balloon_tour(start_pos: Optional[np.ndarray], points: np.ndarray) -> List[int]:
    """Compute a clean short 3D tour through collectable balloons (Nearest-Neighbor + 2-opt)."""
    n = len(points)
    if n <= 2:
        return list(range(n))

    # Pick starting point closest to spawn pad (if present), else index 0
    if start_pos is not None:
        first = int(np.argmin(np.linalg.norm(points - start_pos, axis=1)))
    else:
        first = 0

    unvisited = set(range(n))
    order = [first]
    unvisited.remove(first)
    while unvisited:
        curr = points[order[-1]]
        nxt = min(unvisited, key=lambda idx: float(np.linalg.norm(points[idx] - curr)))
        order.append(nxt)
        unvisited.remove(nxt)

    # 2-opt local refinement to eliminate ugly crossings
    def path_len(seq: List[int]) -> float:
        p = points[seq]
        return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))

    improved = True
    while improved:
        improved = False
        best_dist = path_len(order)
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                cand = order[:i] + order[i : j + 1][::-1] + order[j + 1 :]
                d = path_len(cand)
                if d + 1e-4 < best_dist:
                    order = cand
                    best_dist = d
                    improved = True
    return order


def build_profile_from_builtin_race(
    race: BuiltinRaceRecord,
    track: BuiltinTrackRecord,
    is_micro: bool = True,
    v_max: Optional[float] = None,
    game_key: Optional[str] = None,
    use_3d_map: bool = True,
) -> TrackProfile:
    """Follow <Race><checkPointPassages> linked list and compute 3D collision-free racing spline."""
    race_root = ET.fromstring(race.xml_text)
    track_root = ET.fromstring(track.xml_text)
    bps = _parse_blueprint_map(track_root)

    passages = {}
    start_uid = None
    for p in race_root.findall("checkPointPassages/RaceCheckpointPassage"):
        uid = p.findtext("uniqueId") or ""
        ptype = p.findtext("passageType") or ""
        cid = p.findtext("checkPointID") or ""
        nxts = [el.text for el in p.findall("nextPassageIDs/string") if el.text]
        passages[uid] = {
            "uid": uid,
            "type": ptype,
            "cid": cid,
            "next": nxts,
            "dir": p.findtext("directionality") or "",
        }
        if ptype == "Start" and start_uid is None:
            start_uid = uid

    if start_uid is None and passages:
        start_uid = next(iter(passages))

    # Walk the checkpoint linked list in exact race order
    ordered_gates: List[dict] = []
    visited = set()
    cur_uid = start_uid
    closed_loop = False
    while cur_uid and cur_uid in passages:
        if cur_uid in visited:
            closed_loop = True
            break
        visited.add(cur_uid)
        p = passages[cur_uid]
        bp = bps.get(p["cid"])
        if bp is not None:
            pos = bp["pos"].copy()
            dims = bp["dims"].copy() if bp["dims"] is not None else None
            if dims is None:
                is_second_pass = bool(ordered_gates and ordered_gates[-1].get("cid") == p["cid"])
                pos, dims = _apply_fixed_gate_geometry(
                    pos=pos,
                    rot=bp["rot"],
                    item_id=bp["item_id"],
                    is_micro=is_micro,
                    is_second_pass=is_second_pass,
                )
            gate_entry = {
                "index": len(ordered_gates),
                "cid": p["cid"],
                "name": f"{p['type']}#{p['cid']} ({bp['item_id']})",
                "pos": np.round(pos, 3).tolist(),
                "rot": np.round(bp["rot"], 2).tolist(),
                "passage_type": p["type"],
                "directionality": p["dir"],
            }
            if dims is not None:
                gate_entry["dims"] = np.round(dims, 3).tolist()
            ordered_gates.append(gate_entry)
        cur_uid = p["next"][0] if p["next"] else None

    if len(ordered_gates) < 3:
        raise ValueError(f"Race '{race.name}' resolved only {len(ordered_gates)} gate coordinates.")

    gate_pts = np.array([g["pos"] for g in ordered_gates], dtype=np.float64)
    gate_meta: List[dict] = list(ordered_gates)

    # Check if Finish gate is close to Start or if race has requiredLaps > 1
    req_laps = int(race_root.findtext("requiredLaps") or 1)
    if req_laps > 1 or np.linalg.norm(gate_pts[0] - gate_pts[-1]) < (12.0 if is_micro else 30.0):
        closed_loop = True

    # Deduplicate closing Finish gate when it shares the exact Start checkpoint
    if closed_loop and len(ordered_gates) > 3 and np.linalg.norm(gate_pts[0] - gate_pts[-1]) < 0.35:
        ordered_gates = ordered_gates[:-1]
        gate_pts = gate_pts[:-1]
        gate_meta = gate_meta[:-1]

    # If the track is open (or 1 lap), prepend SpawnPoint if distinct from first gate
    spawn_id = race_root.findtext("spawnPointID")
    if not closed_loop and spawn_id and spawn_id in bps:
        sp = bps[spawn_id]["pos"].copy()
        sp[1] = max(sp[1], 0.4)
        if np.linalg.norm(sp - gate_pts[0]) > 1.0:
            gate_pts = np.vstack([sp[None, :], gate_pts])
            gate_meta = [{}] + gate_meta

    checkpoint_ids = {p["cid"] for p in passages.values()}
    obstacles, ribbons = _extract_xml_obstacles_and_ribbons(bps, skip_ids=checkpoint_ids)
    vmax_eff = (10.5 if is_micro else 28.0) if v_max is None else v_max
    gkey = game_key or ("micro" if is_micro else "liftoff")

    # Stage 3D A* collision-free planning using exact Unity room colliders + XML props + tape ribbons!
    if use_3d_map:
        scene_data = extract_scene_colliders(track.environment, game_key=gkey)
        room_cols = scene_data["colliders"] if scene_data else []
        if room_cols or obstacles or ribbons:
            pf = plan_collision_free_path(
                gate_positions=gate_pts,
                room_colliders=room_cols,
                gate_meta=gate_meta,
                track_obstacles=obstacles,
                ribbons=ribbons,
                closed_loop=closed_loop,
                is_micro=is_micro,
                step_m=0.18 if is_micro else 0.50,
            )
            return build_profile_from_planned_positions(
                positions=pf.positions,
                name=f"{track.environment}_{race.name}",
                source="builtin_race_3d_astar",
                environment=track.environment,
                closed_loop=closed_loop,
                gates=ordered_gates,
                obstacles=obstacles,
                ribbons=ribbons,
                v_min=1.35 if is_micro else 4.0,
                v_max=vmax_eff,
                a_lat_max=3.6 if is_micro else 15.0,
                pathfinder_result=pf,
            )

    return build_spline_from_points(
        raw_positions=gate_pts,
        name=f"{track.environment}_{race.name}",
        source="builtin_race_xml",
        environment=track.environment,
        closed_loop=closed_loop,
        step_m=0.20 if is_micro else 0.50,
        min_pt_dist=0.10 if is_micro else 0.25,
        smoothing=0.0,
        gates=ordered_gates,
        obstacles=obstacles,
        v_min=1.5 if is_micro else 4.0,
        v_max=vmax_eff,
        a_lat_max=8.0 if is_micro else 18.0,
    )


def build_profile_from_builtin_track(
    track: BuiltinTrackRecord,
    is_micro: bool = True,
    v_max: Optional[float] = None,
    balloon_y_offset: float = 0.65,
    game_key: Optional[str] = None,
    use_3d_map: bool = True,
) -> TrackProfile:
    """Build a 3D collision-free spline from a standalone <Track> XML (e.g., Balloons / Collectable track)."""
    track_root = ET.fromstring(track.xml_text)
    bps = _parse_blueprint_map(track_root)
    obstacles, ribbons = _extract_xml_obstacles_and_ribbons(bps)
    gkey = game_key or ("micro" if is_micro else "liftoff")

    spawn_pos = None
    collectables: List[dict] = []
    checkpoints: List[dict] = []

    for bp in bps.values():
        item_l = bp["item_id"].lower()
        xsi_l = bp["xsi_type"].lower()
        if "spawn" in xsi_l or "spawn" in item_l:
            spawn_pos = bp["pos"].copy()
        elif "collectable" in item_l or "balloon" in item_l:
            if "penalty" in item_l or "bonus" in item_l:
                continue
            pos = bp["pos"].copy()
            if "balloon" in item_l:
                pos[1] += balloon_y_offset
            collectables.append({"item_id": bp["item_id"], "pos": pos})
        elif "checkpoint" in xsi_l or "checkpoint" in item_l or "gate" in item_l:
            checkpoints.append({"item_id": bp["item_id"], "pos": bp["pos"].copy(), "rot": bp["rot"], "dims": bp["dims"]})

    if len(collectables) >= 3:
        pts_raw = np.array([c["pos"] for c in collectables], dtype=np.float64)
        order = _solve_balloon_tour(spawn_pos, pts_raw)
        ordered_pts = pts_raw[order]
        gates = [
            {
                "index": k,
                "name": f"Balloon#{k + 1}",
                "pos": np.round(ordered_pts[k], 3).tolist(),
            }
            for k in range(len(order))
        ]
        if spawn_pos is not None and np.linalg.norm(spawn_pos - ordered_pts[0]) > 0.5:
            sp = spawn_pos.copy()
            sp[1] = max(sp[1], 0.5)
            ordered_pts = np.vstack([sp[None, :], ordered_pts])
        vmax_eff = (6.0 if is_micro else 18.0) if v_max is None else v_max
        if use_3d_map:
            scene_data = extract_scene_colliders(track.environment, game_key=gkey)
            room_cols = scene_data["colliders"] if scene_data else []
            if room_cols or obstacles or ribbons:
                pf = plan_collision_free_path(
                    gate_positions=ordered_pts,
                    room_colliders=room_cols,
                    gate_meta=None,
                    track_obstacles=obstacles,
                    ribbons=ribbons,
                    closed_loop=False,
                    is_micro=is_micro,
                    step_m=0.18 if is_micro else 0.50,
                )
                return build_profile_from_planned_positions(
                    positions=pf.positions,
                    name=f"{track.environment}_{track.name}",
                    source="builtin_balloons_3d_astar",
                    environment=track.environment,
                    closed_loop=False,
                    gates=gates,
                    obstacles=obstacles,
                    ribbons=ribbons,
                    v_min=1.2 if is_micro else 4.0,
                    v_max=vmax_eff,
                    a_lat_max=6.0 if is_micro else 16.0,
                    pathfinder_result=pf,
                )
        return build_spline_from_points(
            raw_positions=ordered_pts,
            name=f"{track.environment}_{track.name}",
            source="builtin_balloons_xml",
            environment=track.environment,
            closed_loop=False,
            step_m=0.15 if is_micro else 0.50,
            min_pt_dist=0.10 if is_micro else 0.25,
            smoothing=0.0,
            gates=gates,
            v_min=1.2 if is_micro else 4.0,
            v_max=vmax_eff,
            a_lat_max=6.0 if is_micro else 16.0,
        )

    if len(checkpoints) >= 3:
        pts_raw = np.array([c["pos"] for c in checkpoints], dtype=np.float64)
        gates = [
            {"index": k, "name": checkpoints[k]["item_id"], "pos": np.round(pts_raw[k], 3).tolist()}
            for k in range(len(checkpoints))
        ]
        vmax_eff = (8.0 if is_micro else 22.0) if v_max is None else v_max
        return build_spline_from_points(
            raw_positions=pts_raw,
            name=f"{track.environment}_{track.name}",
            source="builtin_track_xml",
            environment=track.environment,
            closed_loop=True,
            step_m=0.20 if is_micro else 0.50,
            min_pt_dist=0.10 if is_micro else 0.25,
            smoothing=0.0,
            gates=gates,
            v_min=1.5 if is_micro else 4.0,
            v_max=vmax_eff,
            a_lat_max=8.0 if is_micro else 18.0,
        )

    raise ValueError(
        f"Track '{track.name}' in {track.environment} has no race gates or collectables "
        f"(likely a free-flight default layout)."
    )
