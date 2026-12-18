"""Fast 3D room collider extractor for Liftoff and Liftoff: Micro Drones Unity scene bundles.

Uses selective LZ4 UnityFS block decompression to read ONLY the small serialized scene/mesh
nodes (skipping gigabytes of .resS texture/audio streams) and caches extracted 3D colliders
(oriented boxes, capsules, spheres) per environment so subsequent runs are instantaneous.
"""
from __future__ import annotations

import json
import re
import struct
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import get_game_profiles

UNITY_FALLBACK_VERSION = "2022.3.62f3"
CACHE_DIR = Path(__file__).resolve().parent / "cache"


# ---------------------------------------------------------------------------
# Fast selective UnityFS reader (reads only requested CAB node, skips .resS)
# ---------------------------------------------------------------------------

def _inspect_unityfs_header(path: Path) -> Optional[dict]:
    """Parse only the UnityFS block & node directory (typically <0.5 ms per bundle)."""
    import lz4.block

    try:
        with open(path, "rb") as f:
            sig = b""
            while len(sig) < 16:
                ch = f.read(1)
                if not ch or ch == b"\x00":
                    break
                sig += ch
            if sig != b"UnityFS":
                return None
            version = struct.unpack(">I", f.read(4))[0]
            for _ in range(2):
                while True:
                    c = f.read(1)
                    if not c or c == b"\x00":
                        break
            _size, comp_info_sz, uncomp_info_sz, flags = struct.unpack(">QIII", f.read(20))
            if version >= 7:
                rem = f.tell() % 16
                if rem:
                    f.read(16 - rem)
            header_end = f.tell()
            comp_type = flags & 0x3F
            if flags & 0x80:
                f.seek(-comp_info_sz, 2)
            comp_data = f.read(comp_info_sz)
            if comp_type == 0:
                info = comp_data
            elif comp_type in (2, 3):
                info = lz4.block.decompress(comp_data, uncompressed_size=uncomp_info_sz)
            else:
                return None
    except Exception:
        return None

    off = 16  # skip 16-byte uncompressedDataHash
    block_count = struct.unpack_from(">i", info, off)[0]
    off += 4
    blocks = [struct.unpack_from(">IIH", info, off + i * 10) for i in range(block_count)]
    off += block_count * 10

    node_count = struct.unpack_from(">i", info, off)[0]
    off += 4
    nodes = []
    for _ in range(node_count):
        n_off, n_sz, n_flags = struct.unpack_from(">QQI", info, off)
        off += 20
        end = info.index(b"\x00", off)
        name = info[off:end].decode("utf-8", errors="ignore")
        off = end + 1
        nodes.append((name, n_off, n_sz, n_flags))

    data_start = header_end if (flags & 0x80) else (header_end + comp_info_sz)
    if version >= 7 and (flags & 0x200):
        rem = data_start % 16
        if rem:
            data_start += 16 - rem

    return {"blocks": blocks, "nodes": nodes, "data_start": data_start}


def _extract_unityfs_node(path: Path, meta: dict, node_name: str) -> bytes:
    """Decompress ONLY the LZ4 blocks overlapping the requested internal node."""
    import lz4.block

    target = next(((n[1], n[2]) for n in meta["nodes"] if n[0] == node_name), None)
    if target is None:
        raise KeyError(f"Node '{node_name}' not found in {path.name}")
    t_start, t_len = target
    t_end = t_start + t_len

    out = bytearray()
    uncomp_cur = 0
    comp_cur = meta["data_start"]
    with open(path, "rb") as f:
        for uncomp_sz, comp_sz, bflags in meta["blocks"]:
            blk_start = uncomp_cur
            blk_end = uncomp_cur + uncomp_sz
            if blk_end > t_start and blk_start < t_end:
                f.seek(comp_cur)
                raw = f.read(comp_sz)
                ctype = bflags & 0x3F
                if ctype == 0:
                    dec = raw
                elif ctype in (2, 3):
                    dec = lz4.block.decompress(raw, uncompressed_size=uncomp_sz)
                else:
                    raise RuntimeError(f"Unsupported UnityFS block compression {ctype}")
                sl_s = max(0, t_start - blk_start)
                sl_e = min(uncomp_sz, t_end - blk_start)
                out.extend(dec[sl_s:sl_e])
            uncomp_cur = blk_end
            comp_cur += comp_sz
            if uncomp_cur >= t_end:
                break
    return bytes(out)


def _get_game_data_dir(game_key: str) -> Path:
    prof = get_game_profiles()[game_key]
    data_dirs = list(prof.steam_dir.glob("*_Data"))
    if not data_dirs:
        raise FileNotFoundError(f"Could not find *_Data folder in {prof.steam_dir}")
    return data_dirs[0]


# ---------------------------------------------------------------------------
# Scene Bundle Indexer (maps environment name -> .bundle path, cached to JSON)
# ---------------------------------------------------------------------------

# Known XML <environment> -> Unity Scene name aliases
_ENV_ALIASES = {
    "sawdustinc": "woodworkshop",
    "sawdustincnight": "woodworkshopnight",
    "sawdustincempty": "woodworkshopempty",
}


def _normalize_env_key(name: str) -> str:
    k = re.sub(r"[^a-z0-9]+", "", name.lower())
    return _ENV_ALIASES.get(k, k)


def _extract_active_scene_guid_from_log(game_key: str) -> Tuple[Optional[str], Optional[str]]:
    """Read (environment_name, scene_guid) from the most recent Level setup in Player.log."""
    prof = get_game_profiles()[game_key]
    log_path = prof.appdata_dir / "Player.log"
    if not log_path.exists():
        return None, None
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    blocks = text.split("Level setup:")
    if len(blocks) < 2:
        return None, None
    last = blocks[-1][:2500]
    env_m = re.search(r"Environment:\s*(.+)", last)
    # Unity Addressables prints "Loading scene <32-hex>" or "Unloading ... <32-hex>" or similar
    guid_m = re.search(r"\b([0-9a-f]{32})\b", last)
    env_name = env_m.group(1).strip() if env_m else None
    guid = guid_m.group(1).strip() if guid_m else None
    return env_name, guid


def build_scene_index(game_key: str = "micro", force_rebuild: bool = False) -> dict:
    """Build (or load cached) mapping of environment names & scene GUIDs -> .bundle filenames."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"scene_index_{game_key}.json"
    if cache_path.exists() and not force_rebuild:
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if data.get("version") == 1 and data.get("guid_to_bundle"):
                return data
        except Exception:
            pass

    import UnityPy
    import UnityPy.config

    UnityPy.config.FALLBACK_UNITY_VERSION = UNITY_FALLBACK_VERSION
    warnings.filterwarnings("ignore")

    data_dir = _get_game_data_dir(game_key)
    aa_dir = data_dir / "StreamingAssets" / "aa" / "StandaloneWindows64"
    if not aa_dir.exists():
        return {"version": 1, "env_to_bundle": {}, "guid_to_bundle": {}, "cab_to_bundle": {}}

    # Step 1: Ultra-fast header scan across all bundles to index:
    #   - scene bundles (contain .sharedAssets)
    #   - CAB-<hash> -> bundle filename (for external MeshCollider resolution!)
    scene_bundles: List[Tuple[Path, dict, str]] = []
    cab_to_bundle: Dict[str, str] = {}
    for bp in sorted(aa_dir.glob("*.bundle"), key=lambda x: x.stat().st_size):
        meta = _inspect_unityfs_header(bp)
        if not meta:
            continue
        sh_name = None
        for n_name, _no, _ns, _nf in meta["nodes"]:
            if n_name.startswith("CAB-") and "." not in n_name:
                cab_to_bundle[n_name] = bp.name
            elif n_name.endswith(".sharedAssets"):
                sh_name = n_name
        if sh_name is not None:
            scene_bundles.append((bp, meta, sh_name))

    # Step 2: Read AssetBundle.m_Container[0][0] from each scene bundle's small .sharedAssets -> scene_guid
    guid_to_bundle: Dict[str, str] = {}
    for bp, meta, sh_name in scene_bundles:
        try:
            sh_bytes = _extract_unityfs_node(bp, meta, sh_name)
            env = UnityPy.load(sh_bytes)
            for obj in env.objects:
                if obj.type.name == "AssetBundle":
                    d = obj.read_typetree()
                    cont = d.get("m_Container", [])
                    if cont:
                        guid = str(cont[0][0]).strip().lower()
                        if len(guid) == 32:
                            guid_to_bundle[guid] = bp.name
                    break
        except Exception:
            continue

    # Step 3: Resolve scene_guid -> environment_name via:
    #   (a) catalog.bin / catalog.json (strings immediately before GUID)
    #   (b) sharedassets*.assets in *_Data/
    #   (c) small Addressables bundles (<= 3.5 MB) holding Environment ScriptableObjects
    env_to_bundle: Dict[str, str] = {}
    remaining = set(guid_to_bundle.keys())

    def _record_match(guid: str, env_name: str) -> None:
        if not env_name or len(env_name) < 3 or len(env_name) > 48:
            return
        bname = guid_to_bundle.get(guid)
        if not bname:
            return
        env_to_bundle[env_name] = bname
        env_to_bundle[_normalize_env_key(env_name)] = bname
        remaining.discard(guid)

    # 3a. Scan sharedassets*.assets + level* (fast binary search)
    for p in sorted(data_dir.iterdir()):
        if not p.is_file() or p.stat().st_size > 120_000_000:
            continue
        if not (p.name.startswith("sharedassets") or p.name.startswith("level") or p.name == "resources.assets"):
            continue
        raw = p.read_bytes()
        for g in list(remaining):
            idx = raw.find(g.encode("ascii"))
            if idx != -1:
                after = raw[idx + 32 : idx + 120]
                toks = [t.decode("ascii") for t in re.findall(rb"[A-Za-z][A-Za-z0-9_]{2,40}", after)]
                if toks:
                    _record_match(g, toks[0])

    # 3b. Scan catalog.bin (for scenes where environment name appears directly before GUID)
    cat_bin = data_dir / "StreamingAssets" / "aa" / "catalog.bin"
    if remaining and cat_bin.exists():
        raw_cat = cat_bin.read_bytes()
        for g in list(remaining):
            idx = raw_cat.find(g.encode("ascii"))
            if idx != -1:
                before = raw_cat[max(0, idx - 64) : idx]
                toks = [t.decode("ascii") for t in re.findall(rb"[A-Za-z][A-Za-z0-9_]{3,40}", before)]
                # Only trust tokens that look like scene names (not random asset/icon paths)
                if toks:
                    cand = toks[-1]
                    if not any(bad in cand.lower() for bad in ("icon", "asset", "bundle", "tif", "png", "mat", "fbx", "wav")):
                        _record_match(g, cand)

    # 3c. Scan small bundles (<= 10 MB) for Environment ScriptableObjects referencing scene GUIDs
    if remaining:
        for bp in sorted(aa_dir.glob("*.bundle"), key=lambda x: x.stat().st_size):
            if not remaining or bp.stat().st_size > 10_000_000:
                break
            try:
                env = UnityPy.load(str(bp))
                for obj in env.objects:
                    if obj.type.name != "MonoBehaviour":
                        continue
                    raw_obj = obj.get_raw_data()
                    for g in list(remaining):
                        gb = g.encode("ascii")
                        idx = raw_obj.find(gb)
                        if idx != -1:
                            after = raw_obj[idx + 32 : idx + 120]
                            toks = [t.decode("ascii") for t in re.findall(rb"[A-Za-z][A-Za-z0-9_]{2,40}", after)]
                            if toks:
                                _record_match(g, toks[0])
            except Exception:
                continue

    index = {
        "version": 1,
        "game": game_key,
        "env_to_bundle": env_to_bundle,
        "guid_to_bundle": guid_to_bundle,
        "cab_to_bundle": cab_to_bundle,
    }
    cache_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    return index


def resolve_scene_bundle(environment: str, game_key: str = "micro") -> Optional[Path]:
    """Find the Unity .bundle file for a given Liftoff environment name."""
    data_dir = _get_game_data_dir(game_key)
    aa_dir = data_dir / "StreamingAssets" / "aa" / "StandaloneWindows64"
    index = build_scene_index(game_key)
    env_map = index.get("env_to_bundle", {})
    guid_map = index.get("guid_to_bundle", {})

    # 1. Exact or normalized match in cached index
    key = _normalize_env_key(environment)
    bname = env_map.get(environment) or env_map.get(key)
    if bname and (aa_dir / bname).exists():
        return aa_dir / bname

    # 2. Check Player.log for currently loaded scene GUID if environment matches
    log_env, log_guid = _extract_active_scene_guid_from_log(game_key)
    if log_guid and log_guid in guid_map:
        if not log_env or _normalize_env_key(log_env) == key:
            bname = guid_map[log_guid]
            if (aa_dir / bname).exists():
                return aa_dir / bname

    # 3. Partial normalized match (e.g., "BasketballCourt" vs "BasketBallCourt")
    for k, v in env_map.items():
        if _normalize_env_key(k) == key and (aa_dir / v).exists():
            return aa_dir / v

    return None


# ---------------------------------------------------------------------------
# 3D Collider Extraction (BoxCollider OBBs, CapsuleColliders, SphereColliders, MeshColliders)
# ---------------------------------------------------------------------------

def _quat_to_mat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def _world_obb_from_local_box(M: np.ndarray, local_center: np.ndarray, local_half: np.ndarray) -> Optional[dict]:
    """Convert local box (center, half_size) + 4x4 world matrix M -> exact world OBB + tight AABB."""
    if np.any(local_half < 1e-4):
        return None
    # Transform all 8 corners for tight AABB
    sx = np.array([-1, -1, -1, -1, 1, 1, 1, 1], dtype=np.float64)
    sy = np.array([-1, -1, 1, 1, -1, -1, 1, 1], dtype=np.float64)
    sz = np.array([-1, 1, -1, 1, -1, 1, -1, 1], dtype=np.float64)
    local_corners = np.column_stack([
        local_center[0] + sx * local_half[0],
        local_center[1] + sy * local_half[1],
        local_center[2] + sz * local_half[2],
        np.ones(8, dtype=np.float64),
    ])
    wc = (M @ local_corners.T).T[:, :3]
    bmin = wc.min(axis=0)
    bmax = wc.max(axis=0)

    # Extract orthonormal world axes + scaled half-extents (for exact OBB rasterization)
    center_w = (M @ np.array([local_center[0], local_center[1], local_center[2], 1.0]))[:3]
    A = M[:3, :3]
    col_norms = np.linalg.norm(A, axis=0)
    if np.any(col_norms < 1e-5):
        return None
    axes = A / col_norms[None, :]  # columns are world X, Y, Z unit axes of the box
    half_w = local_half * col_norms
    # Guard against sheared/non-orthogonal transforms: if not orthogonal, fall back to AABB
    gram = axes.T @ axes
    if np.max(np.abs(gram - np.eye(3))) > 0.08:
        center_w = 0.5 * (bmin + bmax)
        half_w = 0.5 * (bmax - bmin)
        axes = np.eye(3, dtype=np.float64)

    return {
        "type": "obb",
        "center": np.round(center_w, 4).tolist(),
        "half": np.round(half_w, 4).tolist(),
        "axes": np.round(axes, 5).tolist(),  # 3x3, columns = local basis in world coords
        "min": np.round(bmin, 4).tolist(),
        "max": np.round(bmax, 4).tolist(),
    }


def _load_external_mesh_bounds(
    externals: list,
    needed_refs: set,
    cab_to_bundle: Dict[str, str],
    aa_dir: Path,
    local_meshes: Dict[int, Tuple[np.ndarray, np.ndarray]],
    shared_bytes: Optional[bytes] = None,
) -> Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]:
    """Resolve (m_FileID, m_PathID) -> (local_center, local_extent) for referenced MeshColliders."""
    import UnityPy

    bounds: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    for pid, b in local_meshes.items():
        bounds[(0, pid)] = b

    # Group needed PathIDs by FileID
    by_fid: Dict[int, set] = {}
    for fid, pid in needed_refs:
        if fid == 0 or pid == 0:
            continue
        by_fid.setdefault(fid, set()).add(pid)

    for fid, pids in by_fid.items():
        ext_idx = fid - 1
        if ext_idx < 0 or ext_idx >= len(externals):
            continue
        ext_path = getattr(externals[ext_idx], "path", "")
        cab_m = re.search(r"(CAB-[0-9a-f]+(?:\.sharedAssets)?)", ext_path)
        if not cab_m:
            continue
        cab_name = cab_m.group(1)

        env_ext = None
        if cab_name.endswith(".sharedAssets") and shared_bytes is not None:
            env_ext = UnityPy.load(shared_bytes)
        else:
            bname = cab_to_bundle.get(cab_name)
            if not bname:
                continue
            bpath = aa_dir / bname
            if not bpath.exists():
                continue
            meta = _inspect_unityfs_header(bpath)
            if not meta:
                continue
            try:
                node_bytes = _extract_unityfs_node(bpath, meta, cab_name)
                env_ext = UnityPy.load(node_bytes)
            except Exception:
                continue

        if env_ext is None:
            continue
        for obj in env_ext.objects:
            if obj.path_id in pids and obj.type.name == "Mesh":
                try:
                    d = obj.read_typetree()
                    aabb = d.get("m_LocalAABB")
                    if aabb:
                        c = aabb["m_Center"]
                        e = aabb["m_Extent"]
                        bounds[(fid, obj.path_id)] = (
                            np.array([c["x"], c["y"], c["z"]], dtype=np.float64),
                            np.array([abs(e["x"]), abs(e["y"]), abs(e["z"])], dtype=np.float64),
                        )
                except Exception:
                    continue
    return bounds


def extract_scene_colliders(
    environment: str,
    game_key: str = "micro",
    force_rebuild: bool = False,
) -> Optional[dict]:
    """Extract (or load cached) all active non-trigger 3D colliders for an environment."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe_env = re.sub(r"[^A-Za-z0-9_-]+", "_", environment).strip("_") or "env"
    cache_path = CACHE_DIR / f"{game_key}_{safe_env}_colliders.json"
    if cache_path.exists() and not force_rebuild:
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if data.get("version") == 1 and "colliders" in data:
                return data
        except Exception:
            pass

    bundle_path = resolve_scene_bundle(environment, game_key=game_key)
    if bundle_path is None or not bundle_path.exists():
        return None

    import UnityPy
    import UnityPy.config

    UnityPy.config.FALLBACK_UNITY_VERSION = UNITY_FALLBACK_VERSION
    warnings.filterwarnings("ignore")

    meta = _inspect_unityfs_header(bundle_path)
    if not meta:
        return None
    scene_node = next((n[0] for n in meta["nodes"] if n[0].startswith("CAB-") and "." not in n[0]), None)
    sh_node = next((n[0] for n in meta["nodes"] if n[0].endswith(".sharedAssets")), None)
    if scene_node is None:
        return None

    cab_bytes = _extract_unityfs_node(bundle_path, meta, scene_node)
    sh_bytes = _extract_unityfs_node(bundle_path, meta, sh_node) if sh_node else None
    env = UnityPy.load(cab_bytes)

    transforms: Dict[int, tuple] = {}
    go_info: Dict[int, Tuple[str, bool]] = {}
    box_list: List[dict] = []
    cap_list: List[dict] = []
    sph_list: List[dict] = []
    mesh_c_list: List[dict] = []
    local_meshes: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    for obj in env.objects:
        t = obj.type.name
        if t == "Transform":
            try:
                d = obj.read_typetree()
                lp, lr, ls = d["m_LocalPosition"], d["m_LocalRotation"], d["m_LocalScale"]
                transforms[obj.path_id] = (
                    np.array([lp["x"], lp["y"], lp["z"]], dtype=np.float64),
                    np.array([lr["x"], lr["y"], lr["z"], lr["w"]], dtype=np.float64),
                    np.array([ls["x"], ls["y"], ls["z"]], dtype=np.float64),
                    d["m_Father"]["m_PathID"],
                    d["m_GameObject"]["m_PathID"],
                )
            except Exception:
                pass
        elif t == "GameObject":
            try:
                d = obj.read_typetree()
                go_info[obj.path_id] = (d.get("m_Name", ""), bool(d.get("m_IsActive", 1)))
            except Exception:
                pass
        elif t == "BoxCollider":
            try:
                d = obj.read_typetree()
                if d.get("m_Enabled", 1) and not d.get("m_IsTrigger", 0):
                    box_list.append(d)
            except Exception:
                pass
        elif t == "CapsuleCollider":
            try:
                d = obj.read_typetree()
                if d.get("m_Enabled", 1) and not d.get("m_IsTrigger", 0):
                    cap_list.append(d)
            except Exception:
                pass
        elif t == "SphereCollider":
            try:
                d = obj.read_typetree()
                if d.get("m_Enabled", 1) and not d.get("m_IsTrigger", 0):
                    sph_list.append(d)
            except Exception:
                pass
        elif t == "MeshCollider":
            try:
                d = obj.read_typetree()
                if d.get("m_Enabled", 1) and not d.get("m_IsTrigger", 0):
                    mesh_c_list.append(d)
            except Exception:
                pass
        elif t == "Mesh":
            try:
                d = obj.read_typetree()
                aabb = d.get("m_LocalAABB")
                if aabb:
                    c, e = aabb["m_Center"], aabb["m_Extent"]
                    local_meshes[obj.path_id] = (
                        np.array([c["x"], c["y"], c["z"]], dtype=np.float64),
                        np.array([abs(e["x"]), abs(e["y"]), abs(e["z"])], dtype=np.float64),
                    )
            except Exception:
                pass

    go_to_tr = {v[4]: k for k, v in transforms.items()}
    wcache: Dict[int, np.ndarray] = {}
    acache: Dict[int, bool] = {}

    def get_world(tr_pid: int) -> Tuple[np.ndarray, bool]:
        if tr_pid in wcache:
            return wcache[tr_pid], acache[tr_pid]
        if tr_pid not in transforms:
            return np.eye(4, dtype=np.float64), True
        lp, lr, ls, father, go_pid = transforms[tr_pid]
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = _quat_to_mat(lr[0], lr[1], lr[2], lr[3]) * ls[None, :]
        M[:3, 3] = lp
        is_act = go_info.get(go_pid, ("", True))[1]
        if father and father in transforms:
            Mp, pact = get_world(father)
            M = Mp @ M
            is_act = is_act and pact
        wcache[tr_pid] = M
        acache[tr_pid] = is_act
        return M, is_act

    def get_short_name(tr_pid: int) -> str:
        parts = []
        cur = tr_pid
        for _ in range(4):
            if cur not in transforms:
                break
            _, _, _, father, go_pid = transforms[cur]
            nm = go_info.get(go_pid, ("", True))[0]
            if nm:
                parts.append(nm)
            if not father or father not in transforms:
                break
            cur = father
        return "/".join(reversed(parts))

    colliders: List[dict] = []

    # 1. BoxColliders -> exact oriented bounding boxes (OBBs)
    for bc in box_list:
        tr_pid = go_to_tr.get(bc["m_GameObject"]["m_PathID"])
        if tr_pid is None:
            continue
        M, is_act = get_world(tr_pid)
        if not is_act:
            continue
        c, s = bc["m_Center"], bc["m_Size"]
        obb = _world_obb_from_local_box(
            M,
            np.array([c["x"], c["y"], c["z"]], dtype=np.float64),
            np.array([abs(s["x"]) * 0.5, abs(s["y"]) * 0.5, abs(s["z"]) * 0.5], dtype=np.float64),
        )
        if obb is not None:
            obb["name"] = get_short_name(tr_pid)
            colliders.append(obb)

    # 2. CapsuleColliders -> exact 3D capsules (p0, p1, radius)
    for cc in cap_list:
        tr_pid = go_to_tr.get(cc["m_GameObject"]["m_PathID"])
        if tr_pid is None:
            continue
        M, is_act = get_world(tr_pid)
        if not is_act:
            continue
        c = cc["m_Center"]
        lc = np.array([c["x"], c["y"], c["z"]], dtype=np.float64)
        radius = abs(float(cc.get("m_Radius", 0.1)))
        height = abs(float(cc.get("m_Height", 0.2)))
        axis_idx = int(cc.get("m_Direction", 1))  # 0=X, 1=Y, 2=Z
        col_norms = np.linalg.norm(M[:3, :3], axis=0)
        axis_scale = col_norms[axis_idx]
        other_scales = [col_norms[i] for i in range(3) if i != axis_idx]
        rad_w = radius * max(other_scales)
        half_cyl = max(0.0, 0.5 * height * axis_scale - rad_w)
        axis_dir = M[:3, axis_idx] / max(axis_scale, 1e-6)
        center_w = (M @ np.array([lc[0], lc[1], lc[2], 1.0]))[:3]
        p0 = center_w - axis_dir * half_cyl
        p1 = center_w + axis_dir * half_cyl
        bmin = np.minimum(p0, p1) - rad_w
        bmax = np.maximum(p0, p1) + rad_w
        if rad_w > 1e-4:
            colliders.append({
                "type": "capsule",
                "p0": np.round(p0, 4).tolist(),
                "p1": np.round(p1, 4).tolist(),
                "radius": round(float(rad_w), 4),
                "min": np.round(bmin, 4).tolist(),
                "max": np.round(bmax, 4).tolist(),
                "name": get_short_name(tr_pid),
            })

    # 3. SphereColliders -> exact 3D spheres
    for sc in sph_list:
        tr_pid = go_to_tr.get(sc["m_GameObject"]["m_PathID"])
        if tr_pid is None:
            continue
        M, is_act = get_world(tr_pid)
        if not is_act:
            continue
        c = sc["m_Center"]
        center_w = (M @ np.array([c["x"], c["y"], c["z"], 1.0]))[:3]
        rad_w = abs(float(sc.get("m_Radius", 0.1))) * float(np.max(np.linalg.norm(M[:3, :3], axis=0)))
        if rad_w > 1e-4:
            colliders.append({
                "type": "sphere",
                "center": np.round(center_w, 4).tolist(),
                "radius": round(float(rad_w), 4),
                "min": np.round(center_w - rad_w, 4).tolist(),
                "max": np.round(center_w + rad_w, 4).tolist(),
                "name": get_short_name(tr_pid),
            })

    # 4. MeshColliders -> resolve Mesh m_LocalAABB from local/external bundles (compact prop hulls only!)
    needed_refs = set()
    active_mcs = []
    for mc in mesh_c_list:
        tr_pid = go_to_tr.get(mc["m_GameObject"]["m_PathID"])
        if tr_pid is None:
            continue
        M, is_act = get_world(tr_pid)
        if not is_act:
            continue
        mref = mc.get("m_Mesh", {})
        fid, pid = int(mref.get("m_FileID", 0)), int(mref.get("m_PathID", 0))
        if pid != 0:
            needed_refs.add((fid, pid))
            active_mcs.append((tr_pid, M, fid, pid, bool(mc.get("m_Convex", 0))))

    if active_mcs:
        index = build_scene_index(game_key)
        aa_dir = _get_game_data_dir(game_key) / "StreamingAssets" / "aa" / "StandaloneWindows64"
        externals = []
        for sf in env.files.values():
            exts = getattr(sf, "externals", None)
            if exts:
                externals = exts
                break
        mesh_bounds = _load_external_mesh_bounds(
            externals=externals,
            needed_refs=needed_refs,
            cab_to_bundle=index.get("cab_to_bundle", {}),
            aa_dir=aa_dir,
            local_meshes=local_meshes,
            shared_bytes=sh_bytes,
        )
        for tr_pid, M, fid, pid, is_convex in active_mcs:
            mb = mesh_bounds.get((fid, pid))
            if mb is None:
                continue
            obb = _world_obb_from_local_box(M, mb[0], mb[1])
            if obb is None:
                continue
            # Safety guard: skip huge non-convex MeshCollider bounding boxes (e.g. hollow building shells)
            ext = np.array(obb["max"]) - np.array(obb["min"])
            if not is_convex and np.sum(ext > 8.0) >= 2:
                continue
            obb["type"] = "mesh_obb"
            obb["name"] = get_short_name(tr_pid)
            colliders.append(obb)

    payload = {
        "version": 1,
        "game": game_key,
        "environment": environment,
        "bundle": bundle_path.name,
        "count": len(colliders),
        "colliders": colliders,
    }
    cache_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload
