"""3D collision-free pathfinder (Voxel Grid + Euclidean Distance Transform + 3D A* + EDT-verified Spline).

Automatically computes a silky-smooth, physically flyable 3D racing trajectory through ordered
gates/waypoints while avoiding:
  1. Static 3D room colliders (OBBs, capsules, spheres, convex mesh colliders from Unity scenes)
  2. Track XML props/obstacles (PlyoBoxes, chairs, barriers, etc.)
  3. Track XML course ribbons (TapeYellowBlack01 barrier walls)
  4. Enforcing clean perpendicular fly-through alignment on directional gates/tunnels
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt


@dataclass
class PathfinderResult:
    """Computed collision-free 3D waypoints + diagnostic clearance metrics."""

    positions: np.ndarray           # (M, 3) smooth collision-checked 3D spline
    raw_astar_points: np.ndarray    # (K, 3) pruned corner waypoints from 3D A*
    clearances_m: np.ndarray        # (M,) 3D EDT obstacle clearance at each spline sample
    min_clearance_m: float          # minimum 3D EDT clearance along final spline
    p05_clearance_m: float          # 5th-percentile clearance along final spline
    grid_origin: np.ndarray         # [x0, y0, z0]
    voxel_size: float
    occupied_topdown: np.ndarray    # (nx, nz) bool projection for visualization
    failed_legs: int = 0


def _euler_deg_to_rot_matrix_unity(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Unity Euler angles (Z, then X, then Y intrinsic: R = Ry @ Rx @ Rz)."""
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Ry @ Rx @ Rz


def _point_inside_collider(pt: np.ndarray, col: dict, margin: float = 0.0) -> bool:
    """Check if a 3D world point lies strictly inside a collider dict."""
    bmin = np.asarray(col["min"], dtype=np.float64)
    bmax = np.asarray(col["max"], dtype=np.float64)
    if np.any(pt < bmin - margin) or np.any(pt > bmax + margin):
        return False
    ctype = col["type"]
    if ctype in ("obb", "mesh_obb"):
        c = np.asarray(col["center"], dtype=np.float64)
        h = np.asarray(col["half"], dtype=np.float64)
        axes = np.asarray(col["axes"], dtype=np.float64)
        local = (pt - c) @ axes
        return bool(np.all(np.abs(local) <= h + margin))
    if ctype == "sphere":
        c = np.asarray(col["center"], dtype=np.float64)
        r = float(col["radius"]) + margin
        return bool(np.sum((pt - c) ** 2) <= r * r)
    if ctype == "capsule":
        p0 = np.asarray(col["p0"], dtype=np.float64)
        p1 = np.asarray(col["p1"], dtype=np.float64)
        r = float(col["radius"]) + margin
        ab = p1 - p0
        ab2 = float(np.dot(ab, ab))
        t = 0.0 if ab2 < 1e-8 else float(np.clip(np.dot(pt - p0, ab) / ab2, 0.0, 1.0))
        closest = p0 + t * ab
        return bool(np.sum((pt - closest) ** 2) <= r * r)
    return True


def _rasterize_colliders(
    grid_shape: Tuple[int, int, int],
    origin: np.ndarray,
    vs: float,
    room_colliders: List[dict],
    track_obstacles: List[dict],
    gate_pts: np.ndarray,
    is_micro: bool,
) -> np.ndarray:
    """Rasterize exact 3D OBBs, capsules, spheres, and XML prop obstacles into a boolean voxel grid."""
    nx, ny, nz = grid_shape
    occ = np.zeros((nx, ny, nz), dtype=bool)
    gmin = origin
    gmax = origin + np.array([nx, ny, nz], dtype=np.float64) * vs
    half_v = 0.5 * vs

    xs = origin[0] + (np.arange(nx, dtype=np.float64) + 0.5) * vs
    ys = origin[1] + (np.arange(ny, dtype=np.float64) + 0.5) * vs
    zs = origin[2] + (np.arange(nz, dtype=np.float64) + 0.5) * vs

    def _slice_bounds(bmin: np.ndarray, bmax: np.ndarray, pad: float = 0.0):
        ix0 = max(0, int(math.floor((bmin[0] - pad - origin[0]) / vs)))
        ix1 = min(nx, int(math.ceil((bmax[0] + pad - origin[0]) / vs)))
        iy0 = max(0, int(math.floor((bmin[1] - pad - origin[1]) / vs)))
        iy1 = min(ny, int(math.ceil((bmax[1] + pad - origin[1]) / vs)))
        iz0 = max(0, int(math.floor((bmin[2] - pad - origin[2]) / vs)))
        iz1 = min(nz, int(math.ceil((bmax[2] + pad - origin[2]) / vs)))
        if ix0 >= ix1 or iy0 >= iy1 or iz0 >= iz1:
            return None
        return ix0, ix1, iy0, iy1, iz0, iz1

    # 1. Static room colliders (floor is handled via grid lower bound, NOT solid occupancy,
    #    so EDT never pushes low-gate routes upward into a rollercoaster!)
    floor_skip_y = origin[1] - 0.02
    min_half_thin = 0.52 * vs
    for col in room_colliders:
        cname_l = str(col.get("name", "")).lower()
        if "collisionrotating" in cname_l or "/rotator/" in cname_l:
            continue
        bmin = np.asarray(col["min"], dtype=np.float64)
        bmax = np.asarray(col["max"], dtype=np.float64)
        if bmax[1] < floor_skip_y or np.any(bmax < gmin) or np.any(bmin > gmax):
            continue
        if any(_point_inside_collider(gp, col, margin=-0.02) for gp in gate_pts):
            continue

        sl = _slice_bounds(bmin, bmax, pad=half_v)
        if sl is None:
            continue
        ix0, ix1, iy0, iy1, iz0, iz1 = sl
        ctype = col["type"]

        if ctype in ("obb", "mesh_obb"):
            axes = np.asarray(col["axes"], dtype=np.float64)
            c = np.asarray(col["center"], dtype=np.float64)
            # Only pad paper-thin walls/glass so they never leak through voxels;
            # avoid double-inflating thick furniture/cabinets (EDT hard_radius already adds clearance!).
            h_raw = np.asarray(col["half"], dtype=np.float64)
            h = np.maximum(h_raw + 0.02, min_half_thin)
            if np.allclose(np.abs(axes), np.eye(3), atol=0.02):
                mx = np.abs(xs[ix0:ix1] - c[0]) <= h[0]
                my = np.abs(ys[iy0:iy1] - c[1]) <= h[1]
                mz = np.abs(zs[iz0:iz1] - c[2]) <= h[2]
                occ[ix0:ix1, iy0:iy1, iz0:iz1] |= mx[:, None, None] & my[None, :, None] & mz[None, None, :]
                continue

            dx = xs[ix0:ix1] - c[0]
            dy = ys[iy0:iy1] - c[1]
            dz = zs[iz0:iz1] - c[2]
            mask = np.ones((ix1 - ix0, iy1 - iy0, iz1 - iz0), dtype=bool)
            for k in range(3):
                proj = (
                    dx[:, None, None] * axes[0, k]
                    + dy[None, :, None] * axes[1, k]
                    + dz[None, None, :] * axes[2, k]
                )
                mask &= np.abs(proj) <= h[k]
            occ[ix0:ix1, iy0:iy1, iz0:iz1] |= mask

        elif ctype == "sphere":
            c = np.asarray(col["center"], dtype=np.float64)
            r2 = (float(col["radius"]) + half_v) ** 2
            d2 = (
                (xs[ix0:ix1] - c[0])[:, None, None] ** 2
                + (ys[iy0:iy1] - c[1])[None, :, None] ** 2
                + (zs[iz0:iz1] - c[2])[None, None, :] ** 2
            )
            occ[ix0:ix1, iy0:iy1, iz0:iz1] |= d2 <= r2

        elif ctype == "capsule":
            p0 = np.asarray(col["p0"], dtype=np.float64)
            p1 = np.asarray(col["p1"], dtype=np.float64)
            r2 = (float(col["radius"]) + half_v) ** 2
            ab = p1 - p0
            ab2 = float(np.dot(ab, ab))
            px = xs[ix0:ix1][:, None, None] - p0[0]
            py = ys[iy0:iy1][None, :, None] - p0[1]
            pz = zs[iz0:iz1][None, None, :] - p0[2]
            if ab2 < 1e-8:
                d2 = px * px + py * py + pz * pz
            else:
                t = np.clip((px * ab[0] + py * ab[1] + pz * ab[2]) / ab2, 0.0, 1.0)
                rx = px - t * ab[0]
                ry = py - t * ab[1]
                rz = pz - t * ab[2]
                d2 = rx * rx + ry * ry + rz * rz
            occ[ix0:ix1, iy0:iy1, iz0:iz1] |= d2 <= r2

    # 2. Track XML solid props (PlyoBox, FoldingChair, Barrels, CardboardBoxes, Cones, etc.)
    for ob in track_obstacles:
        pos = np.asarray(ob["pos"], dtype=np.float64)
        name_l = str(ob.get("name", "")).lower()
        dims = ob.get("dims")
        if dims is not None and len(dims) == 3 and all(d > 0.05 for d in dims):
            hx, hy, hz = dims[0] * 0.5, dims[1] * 0.5, dims[2] * 0.5
            cy = pos[1] + hy
        elif "plyobox" in name_l:
            hx, hy, hz = 0.34, 0.32, 0.34
            cy = pos[1] + hy
        elif "chair" in name_l:
            hx, hy, hz = 0.30, 0.44, 0.30
            cy = pos[1] + hy
        elif "cone" in name_l:
            hx, hy, hz = 0.16, 0.28, 0.16
            cy = pos[1] + hy
        elif "cardboard" in name_l:
            hx, hy, hz = 0.24, 0.22, 0.24
            cy = pos[1] + hy
        elif "barrel" in name_l:
            hx, hy, hz = 0.28, 0.44, 0.28
            cy = pos[1] + hy
        else:
            s = 0.32 if is_micro else 0.90
            hx, hy, hz = s, s * 1.05, s
            cy = pos[1] + hy

        c = np.array([pos[0], cy, pos[2]], dtype=np.float64)
        rot = ob.get("rot")
        axes = _euler_deg_to_rot_matrix_unity(rot[0], rot[1], rot[2]) if rot is not None else np.eye(3)
        h = np.array([hx, hy, hz], dtype=np.float64)
        # Skip if an estimated XML prop overlaps a gate center (e.g. frame boxes stacked beside a gate opening)
        if any(np.all(np.abs((gp - c) @ axes) <= h + (0.18 if is_micro else 0.45)) for gp in gate_pts):
            continue
        rad = float(np.linalg.norm(h))
        sl = _slice_bounds(c - rad, c + rad, pad=half_v)
        if sl is None:
            continue
        ix0, ix1, iy0, iy1, iz0, iz1 = sl
        dx = xs[ix0:ix1] - c[0]
        dy = ys[iy0:iy1] - c[1]
        dz = zs[iz0:iz1] - c[2]
        mask = np.ones((ix1 - ix0, iy1 - iy0, iz1 - iz0), dtype=bool)
        for k in range(3):
            proj = (
                dx[:, None, None] * axes[0, k]
                + dy[None, :, None] * axes[1, k]
                + dz[None, None, :] * axes[2, k]
            )
            mask &= np.abs(proj) <= h[k] + half_v
        occ[ix0:ix1, iy0:iy1, iz0:iz1] |= mask

    return occ


def _rasterize_ribbons(
    grid_shape: Tuple[int, int, int],
    origin: np.ndarray,
    vs: float,
    ribbons: List[List[List[float]]],
    gate_pts: np.ndarray,
    full_height: bool = False,
    is_micro: bool = True,
) -> np.ndarray:
    """Rasterize TrackBlueprintRibbon (TapeYellowBlack01) segments as real 3D physical tape tubes.

    When full_height=False (default), ribbons occupy ONLY their true 3D height band (e.g. hanging at
    Y=0.9..1.2m), allowing 3D A* to duck cleanly UNDER high caution tape or glide OVER low tape
    along the true shortest obstacle-free racing trajectory!
    """
    nx, ny, nz = grid_shape
    mask = np.zeros((nx, ny, nz), dtype=bool)
    if not ribbons:
        return mask

    xs = origin[0] + (np.arange(nx, dtype=np.float64) + 0.5) * vs
    ys = origin[1] + (np.arange(ny, dtype=np.float64) + 0.5) * vs
    zs = origin[2] + (np.arange(nz, dtype=np.float64) + 0.5) * vs

    thickness = ((0.12 if full_height else 0.04) if is_micro else (0.30 if full_height else 0.12)) + 0.5 * vs
    extra_top = (3.0 if is_micro else 8.0) if full_height else 0.0

    for poly in ribbons:
        if len(poly) < 2:
            continue
        pts = np.asarray(poly, dtype=np.float64)
        for i in range(len(pts) - 1):
            a = pts[i]
            b = pts[i + 1]
            if full_height:
                ab_xz = np.array([b[0] - a[0], b[2] - a[2]], dtype=np.float64)
                seg_len2 = float(np.dot(ab_xz, ab_xz))
                if seg_len2 < 1e-6:
                    continue
                y_top = max(a[1], b[1]) + extra_top
                ix0 = max(0, int(math.floor((min(a[0], b[0]) - thickness - origin[0]) / vs)))
                ix1 = min(nx, int(math.ceil((max(a[0], b[0]) + thickness - origin[0]) / vs)))
                iy0 = 0
                iy1 = min(ny, int(math.ceil((y_top - origin[1]) / vs)))
                iz0 = max(0, int(math.floor((min(a[2], b[2]) - thickness - origin[2]) / vs)))
                iz1 = min(nz, int(math.ceil((max(a[2], b[2]) + thickness - origin[2]) / vs)))
                if ix0 >= ix1 or iy0 >= iy1 or iz0 >= iz1:
                    continue
                px = xs[ix0:ix1][:, None] - a[0]
                pz = zs[iz0:iz1][None, :] - a[2]
                t = np.clip((px * ab_xz[0] + pz * ab_xz[1]) / seg_len2, 0.0, 1.0)
                rx = px - t * ab_xz[0]
                rz = pz - t * ab_xz[1]
                wall_xz = (rx * rx + rz * rz) <= (thickness * thickness)
                mask[ix0:ix1, iy0:iy1, iz0:iz1] |= wall_xz[:, None, :]
            else:
                # True 3D hanging ribbon segment (capsule of radius=thickness around 3D line a->b!)
                ab = b - a
                ab2 = float(np.dot(ab, ab))
                if ab2 < 1e-6:
                    continue
                ix0 = max(0, int(math.floor((min(a[0], b[0]) - thickness - origin[0]) / vs)))
                ix1 = min(nx, int(math.ceil((max(a[0], b[0]) + thickness - origin[0]) / vs)))
                iy0 = max(0, int(math.floor((min(a[1], b[1]) - thickness - origin[1]) / vs)))
                iy1 = min(ny, int(math.ceil((max(a[1], b[1]) + thickness - origin[1]) / vs)))
                iz0 = max(0, int(math.floor((min(a[2], b[2]) - thickness - origin[2]) / vs)))
                iz1 = min(nz, int(math.ceil((max(a[2], b[2]) + thickness - origin[2]) / vs)))
                if ix0 >= ix1 or iy0 >= iy1 or iz0 >= iz1:
                    continue
                px = xs[ix0:ix1][:, None, None] - a[0]
                py = ys[iy0:iy1][None, :, None] - a[1]
                pz = zs[iz0:iz1][None, None, :] - a[2]
                t = np.clip((px * ab[0] + py * ab[1] + pz * ab[2]) / ab2, 0.0, 1.0)
                rx = px - t * ab[0]
                ry = py - t * ab[1]
                rz = pz - t * ab[2]
                mask[ix0:ix1, iy0:iy1, iz0:iz1] |= (rx * rx + ry * ry + rz * rz) <= (thickness * thickness)

    gate_clear_r = 0.45 if is_micro else 1.2
    for gp in gate_pts:
        ix0 = max(0, int(math.floor((gp[0] - gate_clear_r - origin[0]) / vs)))
        ix1 = min(nx, int(math.ceil((gp[0] + gate_clear_r - origin[0]) / vs)))
        iy0 = max(0, int(math.floor((gp[1] - gate_clear_r - origin[1]) / vs)))
        iy1 = min(ny, int(math.ceil((gp[1] + gate_clear_r - origin[1]) / vs)))
        iz0 = max(0, int(math.floor((gp[2] - gate_clear_r - origin[2]) / vs)))
        iz1 = min(nz, int(math.ceil((gp[2] + gate_clear_r - origin[2]) / vs)))
        if ix0 < ix1 and iy0 < iy1 and iz0 < iz1:
            d2 = (
                (xs[ix0:ix1] - gp[0])[:, None, None] ** 2
                + (ys[iy0:iy1] - gp[1])[None, :, None] ** 2
                + (zs[iz0:iz1] - gp[2])[None, None, :] ** 2
            )
            mask[ix0:ix1, iy0:iy1, iz0:iz1] &= d2 > (gate_clear_r * gate_clear_r)

    return mask


def _sample_edt_trilinear(edt: np.ndarray, origin: np.ndarray, vs: float, pts: np.ndarray) -> np.ndarray:
    """Fast vectorized trilinear interpolation of 3D EDT clearance at arbitrary world points (N, 3)."""
    nx, ny, nz = edt.shape
    f = (pts - origin) / vs - 0.5
    fx = np.clip(f[:, 0], 0.0, nx - 1.0001)
    fy = np.clip(f[:, 1], 0.0, ny - 1.0001)
    fz = np.clip(f[:, 2], 0.0, nz - 1.0001)
    ix = fx.astype(np.int32)
    iy = fy.astype(np.int32)
    iz = fz.astype(np.int32)
    tx = fx - ix
    ty = fy - iy
    tz = fz - iz

    c000 = edt[ix, iy, iz]
    c001 = edt[ix, iy, iz + 1]
    c010 = edt[ix, iy + 1, iz]
    c011 = edt[ix, iy + 1, iz + 1]
    c100 = edt[ix + 1, iy, iz]
    c101 = edt[ix + 1, iy, iz + 1]
    c110 = edt[ix + 1, iy + 1, iz]
    c111 = edt[ix + 1, iy + 1, iz + 1]

    c00 = c000 * (1.0 - tz) + c001 * tz
    c01 = c010 * (1.0 - tz) + c011 * tz
    c10 = c100 * (1.0 - tz) + c101 * tz
    c11 = c110 * (1.0 - tz) + c111 * tz
    c0 = c00 * (1.0 - ty) + c01 * ty
    c1 = c10 * (1.0 - ty) + c11 * ty
    return c0 * (1.0 - tx) + c1 * tx


def _compute_gate_portals(
    gates: np.ndarray,
    gate_meta: Optional[List[dict]],
    edt: np.ndarray,
    origin: np.ndarray,
    vs: float,
    closed_loop: bool,
    is_micro: bool,
) -> List[Tuple[List[np.ndarray], np.ndarray, List[np.ndarray]]]:
    """Infer clean (entry_pts, center_pt, exit_pts) perpendicular portal runways for every gate.

    For extra-tight tunnels (e.g. under GymVaultingHorse01 legs where EDT < 0.28m), creates a
    longer straight 2-point approach runway so the drone cancels all lateral drift before entry!
    """
    n = len(gates)
    portal_offset = 1.10 if is_micro else 2.5
    portals: List[Tuple[List[np.ndarray], np.ndarray, List[np.ndarray]]] = []

    for i in range(n):
        gp = gates[i].copy()
        meta = gate_meta[i] if (gate_meta and i < len(gate_meta)) else {}
        dims = meta.get("dims")
        rot = meta.get("rot")

        if is_micro:
            # Never shift small hoops/gates (<= 0.60m tall, e.g. 42cm AirGatePopUpCircle01) away from dead-center!
            gate_h = float(dims[1]) if (dims is not None and len(dims) == 3 and dims[1] > 0.05) else 1.0
            max_y_shift = 0.0 if gate_h <= 0.60 else min(0.16, 0.20 * gate_h)
            if max_y_shift > 0.02:
                y_cands = np.linspace(max(origin[1] + 0.08, gp[1] - max_y_shift), gp[1] + max_y_shift, 7)
                pts_y = np.tile(gp, (len(y_cands), 1))
                pts_y[:, 1] = y_cands
                clrs_y = _sample_edt_trilinear(edt, origin, vs, pts_y)
                best_yi = int(np.argmax(clrs_y))
                if clrs_y[best_yi] > _sample_edt_trilinear(edt, origin, vs, gp[None, :])[0] + 0.03:
                    gp[1] = float(y_cands[best_yi])

        R = _euler_deg_to_rot_matrix_unity(rot[0], rot[1], rot[2]) if rot is not None else np.eye(3)
        ax_x = np.array([R[0, 0], 0.0, R[2, 0]], dtype=np.float64)
        ax_z = np.array([R[0, 2], 0.0, R[2, 2]], dtype=np.float64)
        ax_x /= max(float(np.linalg.norm(ax_x)), 1e-6)
        ax_z /= max(float(np.linalg.norm(ax_z)), 1e-6)

        probe_d = 0.90 if is_micro else 2.0
        def axis_openness(ax: np.ndarray) -> Tuple[float, float]:
            s_neg = np.array([gp - ax * probe_d, gp - ax * (0.5 * probe_d)])
            s_pos = np.array([gp + ax * (0.5 * probe_d), gp + ax * probe_d])
            o_neg = float(np.min(_sample_edt_trilinear(edt, origin, vs, s_neg)))
            o_pos = float(np.min(_sample_edt_trilinear(edt, origin, vs, s_pos)))
            return min(o_neg, o_pos), max(o_neg, o_pos)

        open_x, max_x = axis_openness(ax_x)
        open_z, max_z = axis_openness(ax_z)

        chosen_ax: Optional[np.ndarray] = None
        if dims is not None and len(dims) == 3 and dims[0] > 0 and dims[2] > 0:
            dx_g, dz_g = float(dims[0]), float(dims[2])
            if dx_g < 0.65 * dz_g and (open_x >= 0.16 or (dx_g < 0.35 * dz_g and max_x >= 0.16)):
                chosen_ax = ax_x
            elif dz_g < 0.65 * dx_g and (open_z >= 0.16 or (dz_g < 0.35 * dx_g and max_z >= 0.16)):
                chosen_ax = ax_z
            else:
                if abs(open_x - open_z) > 0.15:
                    chosen_ax = ax_x if open_x > open_z else ax_z

        if chosen_ax is None:
            portals.append(([], gp, []))
            continue

        v_in = np.zeros(3, dtype=np.float64)
        v_out = np.zeros(3, dtype=np.float64)
        if i > 0 or closed_loop:
            d_in = gp - gates[(i - 1) % n]
            d_in[1] = 0.0
            n_in = float(np.linalg.norm(d_in))
            if n_in > 0.2:
                v_in = d_in / n_in
        if i < n - 1 or closed_loop:
            d_out = gates[(i + 1) % n] - gp
            d_out[1] = 0.0
            n_out = float(np.linalg.norm(d_out))
            if n_out > 0.2:
                v_out = d_out / n_out

        flow_dot = float(np.dot(v_in + v_out, chosen_ax))
        if abs(flow_dot) < 1e-3:
            flow_dot = float(np.dot(v_in, chosen_ax))
        fly_dir = chosen_ax if flow_dot >= 0.0 else -chosen_ax

        seg_min_clr = 0.14 if is_micro else 0.35
        gate_stop_off = 0.22 if is_micro else 0.55

        def safe_anchor(sign: float, dist_m: float, min_clr: float) -> Optional[np.ndarray]:
            for frac in (1.0, 0.84, 0.68, 0.50):
                d_eff = dist_m * frac
                cand = gp + (sign * d_eff) * fly_dir
                if float(_sample_edt_trilinear(edt, origin, vs, cand[None, :])[0]) < min_clr:
                    continue
                # Verify the straight approach/exit segment does not punch through a tilted window/wall!
                near_gp = gp + (sign * min(gate_stop_off, 0.35 * d_eff)) * fly_dir
                if not _segment_clearance_ok(cand, near_gp, edt, origin, vs, seg_min_clr):
                    continue
                return cand
            return None

        min_clr_req = 0.19 if is_micro else 0.55
        center_clr = float(_sample_edt_trilinear(edt, origin, vs, gp[None, :])[0])
        # Any gate flanked by close walls/boxes (<= ~1.0m gap for micro, e.g. G5 boxes & G6 horse)
        # gets a straight lead-in runway so high-speed turns never drift sideways into a box!
        is_tight_tunnel = center_clr < (0.48 if is_micro else 1.25)

        entry_pts: List[np.ndarray] = []
        exit_pts: List[np.ndarray] = []

        en = safe_anchor(-1.0, portal_offset, min_clr_req)
        if is_tight_tunnel and en is not None:
            pre_dist = 2.05 if is_micro else 4.8
            pre_en = safe_anchor(-1.0, pre_dist, min_clr=0.35 if is_micro else 0.90)
            if pre_en is not None and _segment_clearance_ok(pre_en, en, edt, origin, vs, 0.25 if is_micro else 0.65):
                if float(np.linalg.norm(en - pre_en)) > (0.40 if is_micro else 1.0):
                    entry_pts.append(pre_en)
        if en is not None:
            entry_pts.append(en)
        elif is_micro:
            # Horizontal entry blocked (e.g. tilted-open hopper window glass!):
            # Try a straight over-the-top centerline ramp strictly aligned with fly_dir so the drone
            # approaches dead-center in X-Z and never swings sideways into the solid wall beside the window!
            ramp_found = False
            for dy_pre, d_pre, dy_lip, d_lip, dy_w, d_w in (
                (+0.58, 0.92, +0.49, 0.46, +0.29, 0.20),
                (+0.52, 0.85, +0.44, 0.42, +0.25, 0.18),
                (+0.64, 1.00, +0.54, 0.50, +0.32, 0.22),
            ):
                pre_hi = gp - d_pre * fly_dir + np.array([0.0, dy_pre, 0.0], dtype=np.float64)
                lip_hi = gp - d_lip * fly_dir + np.array([0.0, dy_lip, 0.0], dtype=np.float64)
                wedge_hi = gp - d_w * fly_dir + np.array([0.0, dy_w, 0.0], dtype=np.float64)
                c_pre = float(_sample_edt_trilinear(edt, origin, vs, pre_hi[None, :])[0])
                c_lip = float(_sample_edt_trilinear(edt, origin, vs, lip_hi[None, :])[0])
                c_w = float(_sample_edt_trilinear(edt, origin, vs, wedge_hi[None, :])[0])
                if (
                    c_pre >= 0.28
                    and c_lip >= 0.16
                    and c_w >= 0.14
                    and _segment_clearance_ok(pre_hi, lip_hi, edt, origin, vs, 0.14)
                    and _segment_clearance_ok(lip_hi, wedge_hi, edt, origin, vs, 0.12)
                    and _segment_clearance_ok(wedge_hi, gp, edt, origin, vs, 0.12)
                ):
                    lead_hi = gp - 1.65 * fly_dir + np.array([0.0, dy_pre, 0.0], dtype=np.float64)
                    if (
                        float(_sample_edt_trilinear(edt, origin, vs, lead_hi[None, :])[0]) >= 0.35
                        and _segment_clearance_ok(lead_hi, pre_hi, edt, origin, vs, 0.24)
                    ):
                        entry_pts.append(lead_hi)
                    entry_pts.extend([pre_hi, lip_hi, wedge_hi])
                    ramp_found = True
                    break
            if not ramp_found:
                for dy_mid, d_mid, dy_pre, d_pre in ((+0.26, 0.24, +0.52, 0.85), (+0.22, 0.20, +0.46, 0.78)):
                    mid_hi = gp - d_mid * fly_dir + np.array([0.0, dy_mid, 0.0], dtype=np.float64)
                    pre_hi = gp - d_pre * fly_dir + np.array([0.0, dy_pre, 0.0], dtype=np.float64)
                    if (
                        float(_sample_edt_trilinear(edt, origin, vs, mid_hi[None, :])[0]) >= 0.15
                        and float(_sample_edt_trilinear(edt, origin, vs, pre_hi[None, :])[0]) >= 0.28
                        and _segment_clearance_ok(pre_hi, mid_hi, edt, origin, vs, 0.14)
                        and _segment_clearance_ok(mid_hi, gp, edt, origin, vs, 0.14)
                    ):
                        entry_pts.extend([pre_hi, mid_hi])
                        break

        ex = safe_anchor(+1.0, portal_offset, min_clr_req)
        if ex is not None:
            exit_pts.append(ex)

        portals.append((entry_pts, gp, exit_pts))

    return portals


# Precomputed 26-neighbor offsets (dx, dy, dz, step_len_in_voxels)
_NEIGHBORS_26 = [
    (dx, dy, dz, math.sqrt(dx * dx + dy * dy + dz * dz))
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if not (dx == 0 and dy == 0 and dz == 0)
]


def _astar_3d(
    edt: np.ndarray,
    start_ijk: Tuple[int, int, int],
    goal_ijk: Tuple[int, int, int],
    vs: float,
    hard_radius: float,
    safe_radius: float,
    pref_clearance: float,
    start_world_y: float,
    goal_world_y: float,
    origin_y: float,
    heuristic_weight: float = 2.0,
    max_expansions: int = 80_000,
) -> Optional[List[Tuple[int, int, int]]]:
    """Fast 26-connected clearance-aware weighted 3D A* on a flat-indexed voxel grid."""
    nx, ny, nz = edt.shape
    stride_x = ny * nz
    stride_y = nz

    sx, sy, sz = start_ijk
    gx, gy, gz = goal_ijk
    start_id = sx * stride_x + sy * stride_y + sz
    goal_id = gx * stride_x + gy * stride_y + gz
    if start_id == goal_id:
        return [start_ijk]

    edt_flat = edt.ravel()
    goal_radius_vox = max(2, int(round(0.45 / vs)))

    nb_info = [
        (dx, dy, dz, dx * stride_x + dy * stride_y + dz, dist_v * vs)
        for dx, dy, dz, dist_v in _NEIGHBORS_26
    ]

    # Precomputed voxel traversal cost multiplier:
    #   - Wide open corridor (>= pref_clearance): 1.0x
    #   - Near obstacle (safe_radius .. pref_clearance): smooth 1.0x -> 3.0x corridor centering
    #   - Tight squeeze (hard_radius .. safe_radius): steep 3.0x -> 18.0x repulsion
    cost_mult = np.ones_like(edt_flat, dtype=np.float64)
    in_pref = edt_flat < pref_clearance
    if np.any(in_pref):
        denom_p = max(pref_clearance - safe_radius, 0.05)
        u_p = np.clip((pref_clearance - edt_flat[in_pref]) / denom_p, 0.0, 1.0)
        cost_mult[in_pref] += 2.0 * (u_p * u_p)
    in_tight = edt_flat < safe_radius
    if np.any(in_tight):
        denom_t = max(safe_radius - hard_radius, 0.03)
        u_t = np.clip((safe_radius - edt_flat[in_tight]) / denom_t, 0.0, 2.0)
        cost_mult[in_tight] += 15.0 * (u_t * u_t)
    blocked = edt_flat < hard_radius

    # Balanced 3D vertical cost: prefers staying flat when horizontal detour is short,
    # but freely glides OVER low obstacles (e.g. a 1.1m bench) when it yields a much shorter,
    # straighter, faster 3D racing line into the next gate!
    y_mid = 0.5 * (start_world_y + goal_world_y)
    y_band = max(0.25, 0.5 * abs(goal_world_y - start_world_y) + 0.15)
    y_coords = origin_y + (np.arange(ny, dtype=np.float64) + 0.5) * vs
    y_pen = 0.95 * np.maximum(0.0, np.abs(y_coords - y_mid) - y_band)

    g_score = np.full(nx * ny * nz, np.inf, dtype=np.float64)
    came_from = np.full(nx * ny * nz, -1, dtype=np.int32)
    closed = np.zeros(nx * ny * nz, dtype=bool)

    g_score[start_id] = 0.0
    h0 = math.sqrt((gx - sx) ** 2 + (gy - sy) ** 2 + (gz - sz) ** 2) * vs
    open_heap: List[Tuple[float, int]] = [(heuristic_weight * h0, start_id)]

    expansions = 0
    while open_heap and expansions < max_expansions:
        _f, cur = heapq.heappop(open_heap)
        if closed[cur]:
            continue
        if cur == goal_id:
            path: List[Tuple[int, int, int]] = []
            node = cur
            while node != -1:
                ix = node // stride_x
                rem = node - ix * stride_x
                iy = rem // stride_y
                iz = rem - iy * stride_y
                path.append((ix, iy, iz))
                node = int(came_from[node])
            path.reverse()
            return path

        closed[cur] = True
        expansions += 1

        cx = cur // stride_x
        rem = cur - cx * stride_x
        cy = rem // stride_y
        cz = rem - cy * stride_y
        cur_g = g_score[cur]

        for dx, dy, dz, delta, step_m in nb_info:
            nx_i = cx + dx
            ny_i = cy + dy
            nz_i = cz + dz
            if nx_i < 0 or nx_i >= nx or ny_i < 0 or ny_i >= ny or nz_i < 0 or nz_i >= nz:
                continue
            nb = cur + delta
            if closed[nb]:
                continue
            # Prevent 26-neighbor diagonal tunneling across thin tilted walls/glass panes (e.g. hopper windows!)
            if dx != 0 and dy != 0 and edt_flat[cur + dx * stride_x] <= 0.0 and edt_flat[cur + dy * stride_y] <= 0.0:
                continue
            if dy != 0 and dz != 0 and edt_flat[cur + dy * stride_y] <= 0.0 and edt_flat[cur + dz] <= 0.0:
                continue
            if dx != 0 and dz != 0 and edt_flat[cur + dx * stride_x] <= 0.0 and edt_flat[cur + dz] <= 0.0:
                continue
            if blocked[nb]:
                if nb == goal_id:
                    mult = 10.0
                else:
                    near_s = abs(nx_i - sx) <= goal_radius_vox and abs(ny_i - sy) <= goal_radius_vox and abs(nz_i - sz) <= goal_radius_vox
                    near_g = abs(nx_i - gx) <= goal_radius_vox and abs(ny_i - gy) <= goal_radius_vox and abs(nz_i - gz) <= goal_radius_vox
                    if not (near_s or near_g) or edt_flat[nb] <= 0.0:
                        continue
                    mult = 45.0
            else:
                mult = cost_mult[nb]

            vert_extra = 0.90 * abs(dy) * vs
            tentative_g = cur_g + step_m * (mult + y_pen[ny_i]) + vert_extra
            if tentative_g < g_score[nb]:
                g_score[nb] = tentative_g
                came_from[nb] = cur
                h = math.sqrt((gx - nx_i) ** 2 + (gy - ny_i) ** 2 + (gz - nz_i) ** 2) * vs
                heapq.heappush(open_heap, (tentative_g + heuristic_weight * h, nb))

    return None


def _segment_clearance_ok(
    p0: np.ndarray,
    p1: np.ndarray,
    edt: np.ndarray,
    origin: np.ndarray,
    vs: float,
    min_req: float,
) -> bool:
    """Check if every sampled point along 3D segment p0->p1 maintains >= min_req clearance."""
    dist = float(np.linalg.norm(p1 - p0))
    if dist < 1e-4:
        return True
    n = max(3, int(math.ceil(dist / (0.45 * vs))) + 1)
    ts = np.linspace(0.0, 1.0, n)[:, None]
    pts = (1.0 - ts) * p0[None, :] + ts * p1[None, :]
    clr = _sample_edt_trilinear(edt, origin, vs, pts)
    if len(clr) > 2:
        endpoint_floor = min(min_req, float(min(clr[0], clr[-1])))
        return bool(np.min(clr[1:-1]) >= endpoint_floor - 0.01 and np.min(clr) >= max(0.12, endpoint_floor - 0.03))
    return bool(np.min(clr) >= min_req)


def _prune_astar_path(
    world_pts: np.ndarray,
    edt: np.ndarray,
    origin: np.ndarray,
    vs: float,
    safe_clearance: float,
    max_seg_len: float = 3.2,
) -> np.ndarray:
    """Greedy collision-checked 3D line-of-sight shortcutting to turn grid steps into clean racing corners."""
    n = len(world_pts)
    if n <= 2:
        return world_pts
    kept = [world_pts[0]]
    i = 0
    while i < n - 1:
        best_j = i + 1
        for j in range(n - 1, i, -1):
            seg_d = float(np.linalg.norm(world_pts[j] - world_pts[i]))
            if seg_d > max_seg_len and j > i + 1:
                continue
            local_min = float(np.min(_sample_edt_trilinear(edt, origin, vs, world_pts[i : j + 1])))
            req = min(safe_clearance, max(0.18, local_min - 0.02))
            if _segment_clearance_ok(world_pts[i], world_pts[j], edt, origin, vs, req):
                best_j = j
                break
        kept.append(world_pts[best_j])
        i = best_j
    return np.asarray(kept, dtype=np.float64)


def _centripetal_catmull_rom_dense(points: np.ndarray, closed_loop: bool, step_m: float) -> np.ndarray:
    """Zero-overshoot centripetal Catmull-Rom spline passing strictly through every anchor waypoint."""
    pts = np.asarray(points, dtype=np.float64)
    # Remove consecutive near-duplicates (< 0.12m) so tangent derivatives stay clean
    keep = [0]
    for k in range(1, len(pts)):
        if float(np.linalg.norm(pts[k] - pts[keep[-1]])) >= 0.12:
            keep.append(k)
    pts = pts[keep]
    if closed_loop and len(pts) > 2 and np.linalg.norm(pts[0] - pts[-1]) < 0.15:
        pts = pts[:-1]
    n = len(pts)
    if n < 3:
        return pts

    def _seg(p0, p1, p2, p3, n_pts):
        def tj(ti, pi, pj):
            return ti + max(float(np.linalg.norm(pj - pi)), 1e-4) ** 0.5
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
            p0, p1, p2, p3 = pts[(i - 1) % n], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
            d = float(np.linalg.norm(p2 - p1))
            chunks.append(_seg(p0, p1, p2, p3, max(3, int(round(d / max(step_m, 0.08))))))
        chunks.append(pts[0:1])
    else:
        ext = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
        for i in range(n - 1):
            p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
            d = float(np.linalg.norm(p2 - p1))
            chunks.append(_seg(p0, p1, p2, p3, max(3, int(round(d / max(step_m, 0.08))))))
        chunks.append(pts[-1:])
    return np.vstack(chunks)


def _refine_spline_with_edt(
    positions: np.ndarray,
    pinned_pts: np.ndarray,
    edt: np.ndarray,
    origin: np.ndarray,
    vs: float,
    closed_loop: bool,
    target_clearance: float,
    min_alt: float,
    max_alt: float,
) -> np.ndarray:
    """Push any spline sample encroaching on an obstacle strictly ORTHOGONALLY along +∇EDT while pinning gates.

    Projecting +∇EDT orthogonal to the local curve tangent prevents points from sliding longitudinally
    past pinned gate centers (which otherwise creates 180-degree backwards knots in narrow doorways!).
    """
    pos = positions.copy()
    orig_pos = positions.copy()
    n = len(pos)
    if n < 4:
        return pos

    pinned = np.zeros(n, dtype=bool)
    for gp in pinned_pts:
        idx = int(np.argmin(np.linalg.norm(pos - gp, axis=1)))
        pinned[idx] = True

    eps = vs * 0.65
    ex = np.array([eps, 0.0, 0.0])
    ey = np.array([0.0, eps, 0.0])
    ez = np.array([0.0, 0.0, eps])
    max_disp = max(0.35, 1.8 * vs)

    def _neighbors(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if closed_loop:
            # pos[-1] duplicates pos[0]; wrap around active loop indices 0..n-2
            core = arr[:-1]
            prev_c = np.roll(core, 1, axis=0)
            next_c = np.roll(core, -1, axis=0)
            prev_p = np.vstack([prev_c, core[-1:]])
            next_p = np.vstack([next_c, core[0:1]])
            return prev_p, next_p
        prev_p = np.roll(arr, 1, axis=0)
        next_p = np.roll(arr, -1, axis=0)
        prev_p[0] = arr[0]
        next_p[-1] = arr[-1]
        return prev_p, next_p

    def _cosine_at(pt: np.ndarray, prev_p: np.ndarray, next_p: np.ndarray) -> np.ndarray:
        v1 = pt - prev_p
        v2 = next_p - pt
        n1 = np.linalg.norm(v1, axis=1)
        n2 = np.linalg.norm(v2, axis=1)
        return np.sum(v1 * v2, axis=1) / np.maximum(n1 * n2, 1e-9)

    for _it in range(42):
        if closed_loop:
            pos[-1] = pos[0]
        clr = _sample_edt_trilinear(edt, origin, vs, pos)
        prev_p, next_p = _neighbors(pos)
        tang = next_p - prev_p
        tnorm = np.linalg.norm(tang, axis=1, keepdims=True)
        t_hat = tang / np.maximum(tnorm, 1e-6)

        bad = (~pinned) & (clr < target_clearance)
        if np.any(bad):
            b_idx = np.where(bad)[0]
            b_pts = pos[b_idx]
            gx = (_sample_edt_trilinear(edt, origin, vs, b_pts + ex) - _sample_edt_trilinear(edt, origin, vs, b_pts - ex)) / (2.0 * eps)
            gy = (_sample_edt_trilinear(edt, origin, vs, b_pts + ey) - _sample_edt_trilinear(edt, origin, vs, b_pts - ey)) / (2.0 * eps)
            gz = (_sample_edt_trilinear(edt, origin, vs, b_pts + ez) - _sample_edt_trilinear(edt, origin, vs, b_pts - ez)) / (2.0 * eps)
            grad = np.column_stack([gx, gy * 0.45, gz])
            # Strictly remove tangential component so samples can NEVER overtake neighbors or fold backwards!
            bt = t_hat[b_idx]
            grad_perp = grad - np.sum(grad * bt, axis=1, keepdims=True) * bt
            gnorm = np.linalg.norm(grad_perp, axis=1, keepdims=True)
            valid_g = gnorm[:, 0] > 1e-4
            if np.any(valid_g):
                v_idx = b_idx[valid_g]
                step = np.minimum(0.10, (target_clearance - clr[v_idx]) * 0.45)[:, None]
                cand_v = pos[v_idx] + (grad_perp[valid_g] / gnorm[valid_g]) * step
                cand_v[:, 1] = np.clip(cand_v[:, 1], min_alt, max_alt)
                # Cap total drift from original A* spline & prevent folding
                disp = cand_v - orig_pos[v_idx]
                dlen = np.linalg.norm(disp, axis=1, keepdims=True)
                over = dlen[:, 0] > max_disp
                if np.any(over):
                    cand_v[over] = orig_pos[v_idx[over]] + disp[over] * (max_disp / dlen[over])
                cos_old = _cosine_at(pos[v_idx], prev_p[v_idx], next_p[v_idx])
                cos_new = _cosine_at(cand_v, prev_p[v_idx], next_p[v_idx])
                ok = (cos_new >= 0.25) | (cos_new >= cos_old - 0.02)
                # Also verify moving point i never folds its left (i-1) or right (i+1) neighbor (e.g. a pinned gate!)
                n_core = (n - 1) if closed_loop else n
                for k_loc, idx_i in enumerate(v_idx):
                    if not ok[k_loc]:
                        continue
                    idx_l = (idx_i - 1) % n_core if closed_loop else max(0, idx_i - 1)
                    idx_r = (idx_i + 1) % n_core if closed_loop else min(n - 1, idx_i + 1)
                    # Check angle at idx_l when its next becomes cand_v[k_loc]
                    if closed_loop or idx_i > 1:
                        v1l = pos[idx_l] - prev_p[idx_l]
                        v2l_old = pos[idx_i] - pos[idx_l]
                        v2l_new = cand_v[k_loc] - pos[idx_l]
                        cl_old = float(np.dot(v1l, v2l_old)) / max(float(np.linalg.norm(v1l) * np.linalg.norm(v2l_old)), 1e-9)
                        cl_new = float(np.dot(v1l, v2l_new)) / max(float(np.linalg.norm(v1l) * np.linalg.norm(v2l_new)), 1e-9)
                        if cl_new < 0.25 and cl_new < cl_old - 0.02:
                            ok[k_loc] = False
                            continue
                    # Check angle at idx_r when its prev becomes cand_v[k_loc]
                    if closed_loop or idx_i < n - 2:
                        v2r = next_p[idx_r] - pos[idx_r]
                        v1r_old = pos[idx_r] - pos[idx_i]
                        v1r_new = pos[idx_r] - cand_v[k_loc]
                        cr_old = float(np.dot(v1r_old, v2r)) / max(float(np.linalg.norm(v1r_old) * np.linalg.norm(v2r)), 1e-9)
                        cr_new = float(np.dot(v1r_new, v2r)) / max(float(np.linalg.norm(v1r_new) * np.linalg.norm(v2r)), 1e-9)
                        if cr_new < 0.25 and cr_new < cr_old - 0.02:
                            ok[k_loc] = False
                pos[v_idx[ok]] = cand_v[ok]

        # Elastic-string tightening: pulls trajectory toward shortest smooth racing line
        # while strictly refusing any move that violates obstacle clearance or creates a kink!
        if closed_loop:
            pos[-1] = pos[0]
        clr = _sample_edt_trilinear(edt, origin, vs, pos)
        prev_p, next_p = _neighbors(pos)
        cand = 0.62 * pos + 0.19 * (prev_p + next_p)
        cand[pinned] = pos[pinned]
        cand[:, 1] = np.clip(cand[:, 1], min_alt, max_alt)
        cand_clr = _sample_edt_trilinear(edt, origin, vs, cand)
        cos_old = _cosine_at(pos, prev_p, next_p)
        cos_new = _cosine_at(cand, prev_p, next_p)
        accept = (~pinned) & ((cand_clr >= target_clearance * 0.96) | (cand_clr >= clr)) & ((cos_new >= 0.20) | (cos_new >= cos_old))
        pos[accept] = cand[accept]

    if closed_loop:
        pos[-1] = pos[0]
    return pos


def plan_collision_free_path(
    gate_positions: np.ndarray,
    room_colliders: List[dict],
    gate_meta: Optional[List[dict]] = None,
    track_obstacles: Optional[List[dict]] = None,
    ribbons: Optional[List[List[List[float]]]] = None,
    closed_loop: bool = True,
    is_micro: bool = True,
    step_m: Optional[float] = None,
) -> PathfinderResult:
    """Compute a smooth, 3D collision-free racing path through all ordered gate centers."""
    gates = np.asarray(gate_positions, dtype=np.float64)
    if closed_loop and len(gates) > 2 and np.linalg.norm(gates[0] - gates[-1]) < 0.25:
        gates = gates[:-1]

    all_pts = [gates]
    if ribbons:
        for poly in ribbons:
            if poly:
                all_pts.append(np.asarray(poly, dtype=np.float64))
    stacked = np.vstack(all_pts)

    pad_xz = 6.5 if is_micro else 18.0
    min_y_gate = float(np.min(gates[:, 1]))
    max_y_gate = float(np.max(gates[:, 1]))

    # Auto-detect elevated floor slab directly beneath the lowest gates (e.g. InTransit Mezzanine at Y=2.76m)
    # so the floor becomes the grid's natural lower boundary instead of an EDT obstacle pushing low gates up!
    detected_floor_y: Optional[float] = None
    gate_x0, gate_x1 = float(np.min(gates[:, 0])), float(np.max(gates[:, 0]))
    gate_z0, gate_z1 = float(np.min(gates[:, 2])), float(np.max(gates[:, 2]))
    for col in room_colliders:
        bmin = col["min"]
        bmax = col["max"]
        span_x = bmax[0] - bmin[0]
        span_y = bmax[1] - bmin[1]
        span_z = bmax[2] - bmin[2]
        if (
            span_x >= 3.5 and span_z >= 3.5 and span_y <= 0.45
            and bmax[1] <= min_y_gate - (0.20 if is_micro else 0.50)
            and bmax[1] >= min_y_gate - (1.20 if is_micro else 3.00)
            and bmax[0] >= gate_x0 and bmin[0] <= gate_x1
            and bmax[2] >= gate_z0 and bmin[2] <= gate_z1
        ):
            if detected_floor_y is None or bmax[1] > detected_floor_y:
                detected_floor_y = float(bmax[1])

    if detected_floor_y is not None:
        min_alt = min(min_y_gate - (0.04 if is_micro else 0.15), detected_floor_y + (0.16 if is_micro else 0.45))
        min_alt = max(min_alt, detected_floor_y + (0.05 if is_micro else 0.20))
    elif min_y_gate >= 0.0:
        min_alt = max(0.20, min(0.28, min_y_gate - 0.04)) if is_micro else max(0.6, min_y_gate - 0.3)
    else:
        # Negative-Y maps (e.g. Sealand water gates at Y=-0.56m, basements): allow grid below Y=0!
        min_alt = min_y_gate - (0.35 if is_micro else 0.80)
    max_alt = (max_y_gate + 2.4) if is_micro else (max_y_gate + 8.0)

    x0 = float(np.min(stacked[:, 0])) - pad_xz
    x1 = float(np.max(stacked[:, 0])) + pad_xz
    z0 = float(np.min(stacked[:, 2])) - pad_xz
    z1 = float(np.max(stacked[:, 2])) + pad_xz
    # Grid starts at min_alt so floor is a natural lower boundary (NOT a solid EDT obstacle!)
    y0 = min_alt
    y1 = max_alt + 0.4

    span_xz = max(x1 - x0, z1 - z0)
    vs = min(0.25, max(0.20, span_xz / 200.0)) if is_micro else min(0.60, max(0.45, span_xz / 200.0))

    nx = int(math.ceil((x1 - x0) / vs))
    ny = max(6, int(math.ceil((y1 - y0) / vs)))
    nz = int(math.ceil((z1 - z0) / vs))
    origin = np.array([x0, y0, z0], dtype=np.float64)

    # 1. Rasterize solid room colliders + XML props (excluding floor!)
    occ_solid = _rasterize_colliders(
        grid_shape=(nx, ny, nz),
        origin=origin,
        vs=vs,
        room_colliders=room_colliders,
        track_obstacles=track_obstacles or [],
        gate_pts=gates,
        is_micro=is_micro,
    )

    # 2. Rasterize caution-tape ribbons as their REAL 3D hanging geometry (can duck cleanly UNDER high tape!)
    occ_ribbons_full = _rasterize_ribbons(
        (nx, ny, nz), origin, vs, ribbons or [], gates, full_height=False, is_micro=is_micro
    )
    occ_full = occ_solid | occ_ribbons_full

    # 3. 3D Euclidean Distance Transform (purely obstacle/wall/ribbon distance in meters!)
    edt_full = distance_transform_edt(~occ_full) * vs
    edt_relaxed: Optional[np.ndarray] = None

    hard_radius = 0.18 if is_micro else 0.45
    safe_radius = 0.45 if is_micro else 1.20
    pref_clearance = 1.00 if is_micro else 2.80

    # 4. Compute clean perpendicular (entry, center, exit) gate portals!
    portals = _compute_gate_portals(
        gates=gates,
        gate_meta=gate_meta,
        edt=edt_full,
        origin=origin,
        vs=vs,
        closed_loop=closed_loop,
        is_micro=is_micro,
    )

    def world_to_ijk(pt: np.ndarray) -> Tuple[int, int, int]:
        ix = int(np.clip(math.floor((pt[0] - origin[0]) / vs), 0, nx - 1))
        iy = int(np.clip(math.floor((pt[1] - origin[1]) / vs), 0, ny - 1))
        iz = int(np.clip(math.floor((pt[2] - origin[2]) / vs), 0, nz - 1))
        return (ix, iy, iz)

    def snap_passable(ijk: Tuple[int, int, int], edt_grid: np.ndarray) -> Tuple[int, int, int]:
        """If a portal voxel grazed a solid surface (edt == 0), snap to the nearest clear voxel."""
        if edt_grid[ijk] >= hard_radius:
            return ijk
        bx, by, bz = ijk
        best = ijk
        best_score = -1.0
        for rad in (1, 2, 3, 4):
            x0i, x1i = max(0, bx - rad), min(nx, bx + rad + 1)
            y0i, y1i = max(0, by - rad), min(ny, by + rad + 1)
            z0i, z1i = max(0, bz - rad), min(nz, bz + rad + 1)
            sub = edt_grid[x0i:x1i, y0i:y1i, z0i:z1i]
            if float(np.max(sub)) > 0.0:
                idx_max = np.unravel_index(int(np.argmax(sub)), sub.shape)
                val = float(sub[idx_max])
                if val > best_score:
                    best_score = val
                    best = (x0i + int(idx_max[0]), y0i + int(idx_max[1]), z0i + int(idx_max[2]))
                if val >= hard_radius:
                    return best
        return best

    def ijk_to_world(ijk: Tuple[int, int, int]) -> np.ndarray:
        return origin + (np.array(ijk, dtype=np.float64) + 0.5) * vs

    # 5. Run fast weighted 3D A* from exit_i -> first entry_{i+1}, threading straight through every gate runway!
    n_gates = len(gates)
    n_legs = n_gates if closed_loop else (n_gates - 1)
    combined_anchors: List[np.ndarray] = []
    pinned_gate_centers: List[np.ndarray] = []
    failed_legs = 0

    for leg_idx in range(n_legs):
        entry_list_cur, center_cur, exit_list_cur = portals[leg_idx]
        entry_list_nxt, center_nxt, _exit_list_nxt = portals[(leg_idx + 1) % n_gates]
        pinned_gate_centers.append(center_cur)

        # Always add gate pass-through runway anchors: [pre_entry, entry] -> center -> [exit]
        if leg_idx == 0:
            for ep in entry_list_cur:
                combined_anchors.append(ep)
                pinned_gate_centers.append(ep)
        combined_anchors.append(center_cur)
        for xp in exit_list_cur:
            combined_anchors.append(xp)
            pinned_gate_centers.append(xp)

        astar_start = exit_list_cur[-1] if exit_list_cur else center_cur

        # Filter next gate's entry runway so close consecutive gates never overlap backwards!
        eff_entry_nxt = list(entry_list_nxt)
        seg_vec = center_nxt - astar_start
        seg_dist = float(np.linalg.norm(seg_vec))
        while eff_entry_nxt:
            first_ep = eff_entry_nxt[0]
            d_ep_to_nxt = float(np.linalg.norm(center_nxt - first_ep))
            ahead = float(np.dot(first_ep - astar_start, seg_vec)) > 0.0
            if (not ahead) or (d_ep_to_nxt >= seg_dist - (0.35 if is_micro else 0.90)):
                eff_entry_nxt.pop(0)
            else:
                break

        astar_goal = eff_entry_nxt[0] if eff_entry_nxt else center_nxt

        s_ijk = snap_passable(world_to_ijk(astar_start), edt_full)
        e_ijk = snap_passable(world_to_ijk(astar_goal), edt_full)

        path_ijk = _astar_3d(
            edt=edt_full,
            start_ijk=s_ijk,
            goal_ijk=e_ijk,
            vs=vs,
            hard_radius=hard_radius,
            safe_radius=safe_radius,
            pref_clearance=pref_clearance,
            start_world_y=float(astar_start[1]),
            goal_world_y=float(astar_goal[1]),
            origin_y=origin[1],
        )
        active_edt = edt_full

        # Fallback if full-height ribbons completely sealed this leg
        if path_ijk is None and ribbons:
            if edt_relaxed is None:
                occ_rib_phys = _rasterize_ribbons(
                    (nx, ny, nz), origin, vs, ribbons, gates, full_height=False, is_micro=is_micro
                )
                edt_relaxed = distance_transform_edt(~(occ_solid | occ_rib_phys)) * vs
            path_ijk = _astar_3d(
                edt=edt_relaxed,
                start_ijk=s_ijk,
                goal_ijk=e_ijk,
                vs=vs,
                hard_radius=hard_radius * 0.75,
                safe_radius=safe_radius * 0.80,
                pref_clearance=pref_clearance,
                start_world_y=float(astar_start[1]),
                goal_world_y=float(astar_goal[1]),
                origin_y=origin[1],
            )
            active_edt = edt_relaxed

        if path_ijk is None:
            failed_legs += 1
            leg_mid = np.zeros((0, 3), dtype=np.float64)
        else:
            raw_w = np.array([ijk_to_world(ijk) for ijk in path_ijk], dtype=np.float64)
            raw_w[0] = astar_start
            raw_w[-1] = astar_goal
            pruned = _prune_astar_path(
                raw_w,
                edt=active_edt,
                origin=origin,
                vs=vs,
                safe_clearance=safe_radius,
                max_seg_len=3.2 if is_micro else 8.0,
            )
            leg_mid = pruned[1:-1] if len(pruned) > 2 else np.zeros((0, 3), dtype=np.float64)

        for pt in leg_mid:
            combined_anchors.append(pt)

        # Add next gate's entry runway anchors (except when wrapping back to leg 0, added at start)
        if not (closed_loop and leg_idx == n_legs - 1):
            # If two consecutive gates form a double-decker tower (same X-Z, different Y),
            # swing cleanly around the outside corner of the tower instead of clipping its diagonal!
            if (
                float(np.hypot(center_nxt[0] - center_cur[0], center_nxt[2] - center_cur[2])) < 0.6
                and abs(float(center_nxt[1] - center_cur[1])) > 0.45
                and exit_list_cur
                and eff_entry_nxt
            ):
                ex_dir = exit_list_cur[-1] - center_cur
                en_dir = eff_entry_nxt[0] - center_nxt
                swing = np.array([
                    center_cur[0] + 1.65 * ex_dir[0] + 1.65 * en_dir[0],
                    0.5 * (center_cur[1] + center_nxt[1]),
                    center_cur[2] + 1.65 * ex_dir[2] + 1.65 * en_dir[2],
                ], dtype=np.float64)
                combined_anchors.append(swing)
                pinned_gate_centers.append(swing)
            for ep in eff_entry_nxt:
                combined_anchors.append(ep)
                pinned_gate_centers.append(ep)

    if not closed_loop:
        combined_anchors.append(portals[-1][1])
        pinned_gate_centers.append(portals[-1][1])

    anchors_arr = np.asarray(combined_anchors, dtype=np.float64)
    pinned_arr = np.asarray(pinned_gate_centers, dtype=np.float64)

    # 6. Fit zero-overshoot centripetal Catmull-Rom spline + EDT-gradient clearance guarantee!
    step_eff = (0.18 if is_micro else 0.50) if step_m is None else step_m
    smooth = _centripetal_catmull_rom_dense(anchors_arr, closed_loop=closed_loop, step_m=step_eff)
    edt_verify = edt_full if edt_relaxed is None else edt_relaxed
    smooth = _refine_spline_with_edt(
        positions=smooth,
        pinned_pts=pinned_arr,
        edt=edt_verify,
        origin=origin,
        vs=vs,
        closed_loop=closed_loop,
        target_clearance=safe_radius * 0.92,
        min_alt=min_alt,
        max_alt=max_alt,
    )

    final_clr = _sample_edt_trilinear(edt_verify, origin, vs, smooth)
    iy_hi = min(ny, int(math.ceil((2.0 if is_micro else 5.0 - origin[1]) / vs)))
    topdown = np.any(occ_solid[:, :max(1, iy_hi), :], axis=1)

    return PathfinderResult(
        positions=smooth,
        raw_astar_points=anchors_arr,
        clearances_m=final_clr,
        min_clearance_m=float(np.min(final_clr)) if len(final_clr) else 0.0,
        p05_clearance_m=float(np.percentile(final_clr, 5)) if len(final_clr) else 0.0,
        grid_origin=origin,
        voxel_size=vs,
        occupied_topdown=topdown,
        failed_legs=failed_legs,
    )
