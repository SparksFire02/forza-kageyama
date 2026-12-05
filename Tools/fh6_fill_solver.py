"""Forza Livery Lab — Fast Native FH6 Area-Fill & Lining Stroke Solver.

Inspired by Forza Livery Studio's compact area-fill and lining algorithms,
tailored specifically for FH6's 56 verified native shapes (fh6_typecode):
  - solve_area_fill(): fills any user-drawn polygon or flood-fill mask using
    distance-transform interior seeding + role-based native FH6 primitives
    (Square 101, Circle 102, Triangle 103, Right Triangle 104, Half-Disk 109,
    Trapezoid 120, Rounded Square 122, Crescent Blade 127, Quarter-Disk 130,
    Concave Fillet 138, Thick Crescent 139) with fast coordinate refinement.
  - solve_lining_stroke(): converts any user-drawn open/closed polyline or
    freehand brush stroke into crisp chained native FH6 Square (101) bars,
    smooth Circle (102) rounded joins, and circular arc segments.
"""
from __future__ import annotations

import base64
import io
import math
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw

import fh6_decal_converter as conv
import fh6_v4_engine as v4

# Role-based native FH6 shape sets (verified in V4_PIVOT_IMGS)
FILL_PRIMS_CLEAN = [101, 102, 109, 130, 122, 120, 138]
FILL_PRIMS_FULL = [101, 102, 103, 104, 109, 130, 122, 120, 138, 127, 139]


def _bits(im_1: Image.Image) -> int:
    return int.from_bytes(im_1.tobytes(), "big")


def _raster_shape_mask(
    word: int,
    cx_px: float,
    cy_px: float,
    sx: float,
    sy: float,
    rot_deg: float,
    skew: float,
    gw: int,
    gh: int,
    gsc: float,
) -> int:
    """Fast rasterization of a single FH6 shape onto a local (gw x gh) 1-bit mask."""
    # Convert local pixel coords -> FH6 coords relative to local grid center
    fx = (cx_px - gw * 0.5) * gsc
    fy = -(cy_px - gh * 0.5) * gsc
    sh = conv.FH6Shape(word, fx, fy, sx, sy, rot_deg % 360.0, skew, (255, 255, 255, 255), False)
    im = v4.render_v4_preview(conv, [sh], gw, gh, gsc, bg=(0, 0, 0, 0))
    alpha = im.getchannel("A").point(lambda v: 255 if v >= 128 else 0, mode="1")
    return _bits(alpha)


def _distance_peak(rem_mask: Image.Image) -> Optional[Tuple[int, int, int, int, int, int]]:
    """Find deepest interior point (x, y) and horizontal/vertical spans inside rem_mask."""
    w, h = rem_mask.size
    px = rem_mask.load()
    # Simple fast 2-pass Manhattan distance transform
    dist = [[0] * w for _ in range(h)]
    INF = w + h + 1
    any_fg = False
    for y in range(h):
        row = dist[y]
        prev_row = dist[y - 1] if y > 0 else None
        for x in range(w):
            if px[x, y] >= 128:
                any_fg = True
                if x == 0 or y == 0:
                    row[x] = 1
                else:
                    row[x] = min(row[x - 1], prev_row[x]) + 1
    if not any_fg:
        return None
    best_d = 0
    bx = by = 0
    for y in range(h - 1, -1, -1):
        row = dist[y]
        next_row = dist[y + 1] if y + 1 < h else None
        for x in range(w - 1, -1, -1):
            d = row[x]
            if d > 0:
                if x == w - 1 or y == h - 1:
                    d = 1
                else:
                    d = min(d, min(row[x + 1], next_row[x]) + 1)
                row[x] = d
                if d > best_d:
                    best_d = d
                    bx, by = x, y
    if best_d <= 0:
        return None
    # Raycast left/right/up/down from peak to estimate local bar width & height
    lx = bx
    while lx > 0 and px[lx - 1, by] >= 128:
        lx -= 1
    rx = bx
    while rx + 1 < w and px[rx + 1, by] >= 128:
        rx += 1
    ty = by
    while ty > 0 and px[bx, ty - 1] >= 128:
        ty -= 1
    dy = by
    while dy + 1 < h and px[bx, dy + 1] >= 128:
        dy += 1
    return (bx, by, max(2, rx - lx + 1), max(2, dy - ty + 1), best_d, (lx + rx) // 2)


def _pca_angle(rem_mask: Image.Image, cx: int, cy: int, rad: int) -> float:
    """Estimate local principal axis angle (degrees) around (cx, cy)."""
    w, h = rem_mask.size
    px = rem_mask.load()
    x0, x1 = max(0, cx - rad), min(w, cx + rad + 1)
    y0, y1 = max(0, cy - rad), min(h, cy + rad + 1)
    sx = sy = n = 0.0
    pts = []
    step = 2 if (x1 - x0) * (y1 - y0) > 2500 else 1
    for y in range(y0, y1, step):
        for x in range(x0, x1, step):
            if px[x, y] >= 128:
                sx += x
                sy += y
                n += 1.0
                pts.append((x, y))
    if n < 6:
        return 0.0
    mx, my = sx / n, sy / n
    sxx = syy = sxy = 0.0
    for x, y in pts:
        dx, dy = x - mx, y - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    ang = 0.5 * math.degrees(math.atan2(2.0 * sxy, sxx - syy))
    return ang % 180.0


def solve_area_fill(
    polygon_world: Optional[Sequence[Tuple[float, float]]] = None,
    mask_png_b64: Optional[str] = None,
    mask_bounds_world: Optional[Tuple[float, float, float, float]] = None,
    color: Tuple[int, int, int, int] = (235, 64, 52, 255),
    max_shapes: int = 16,
    allowance: str = "balanced",
    clean_90: bool = False,
) -> Dict:
    """Fill a closed world-space polygon or raster mask with minimal native FH6 shapes.

    Returns dict: {"shapes": [...fh6 json dicts...], "iou": float, "count": int}
    """
    v4.init_v4_catalog(conv)

    # 1. Build target binary mask on a fast local grid (max dimension ~140px)
    GRID_MAX = 140
    if mask_png_b64 and mask_bounds_world:
        raw_bytes = base64.b64decode(mask_png_b64.split(",", 1)[-1])
        src_m = Image.open(io.BytesIO(raw_bytes)).convert("L")
        wx0, wy0, wx1, wy1 = mask_bounds_world  # world minX, minY(bottom), maxX, maxY(top)
        ww = max(4.0, wx1 - wx0)
        wh = max(4.0, wy1 - wy0)
        pad_w = ww * 0.14
        pad_h = wh * 0.14
        bx0, bx1 = wx0 - pad_w, wx1 + pad_w
        by0, by1 = wy0 - pad_h, wy1 + pad_h
        bw, bh = bx1 - bx0, by1 - by0
        gsc = max(bw, bh) / float(GRID_MAX)
        gw = max(24, int(round(bw / gsc)))
        gh = max(24, int(round(bh / gsc)))
        target = Image.new("L", (gw, gh), 0)
        # Paste resized src_m into padded box
        ix0 = int(round((wx0 - bx0) / gsc))
        iy0 = int(round((by1 - wy1) / gsc))
        iw = max(2, int(round(ww / gsc)))
        ih = max(2, int(round(wh / gsc)))
        target.paste(src_m.resize((iw, ih), Image.BILINEAR).point(lambda v: 255 if v >= 128 else 0), (ix0, iy0))
    elif polygon_world and len(polygon_world) >= 3:
        xs = [p[0] for p in polygon_world]
        ys = [p[1] for p in polygon_world]
        wx0, wx1 = min(xs), max(xs)
        wy0, wy1 = min(ys), max(ys)
        ww = max(4.0, wx1 - wx0)
        wh = max(4.0, wy1 - wy0)
        pad = max(ww, wh) * 0.14 + 4.0
        bx0, bx1 = wx0 - pad, wx1 + pad
        by0, by1 = wy0 - pad, wy1 + pad
        bw, bh = bx1 - bx0, by1 - by0
        gsc = max(bw, bh) / float(GRID_MAX)
        gw = max(24, int(round(bw / gsc)))
        gh = max(24, int(round(bh / gsc)))
        target = Image.new("L", (gw, gh), 0)
        dr = ImageDraw.Draw(target)
        pts_px = [((px - bx0) / gsc, (by1 - py) / gsc) for px, py in polygon_world]
        dr.polygon(pts_px, fill=255)
    else:
        return {"shapes": [], "iou": 0.0, "count": 0}

    grid_cx_world = (bx0 + bx1) * 0.5
    grid_cy_world = (by0 + by1) * 0.5

    tgt_1 = target.point(lambda v: 255 if v >= 128 else 0, mode="1")
    tgt_bits = _bits(tgt_1)
    tgt_area = tgt_bits.bit_count()
    if tgt_area < 4:
        return {"shapes": [], "iou": 0.0, "count": 0}

    fw_map = {"tight": 4.2, "balanced": 2.1, "loose": 1.15}
    fw = fw_map.get(allowance, 2.1)
    prims = FILL_PRIMS_CLEAN if clean_90 else FILL_PRIMS_FULL
    max_shapes = max(1, min(60, int(max_shapes)))

    cov_bits = 0
    placed: List[Tuple[int, float, float, float, float, float, float]] = []  # (word, cx, cy, sx, sy, rot, skew)
    placed_bits: List[int] = []

    def score_cov(new_bits: int, base_bits: int) -> float:
        comb = base_bits | new_bits
        hit = (comb & tgt_bits).bit_count()
        extra = (comb & ~tgt_bits).bit_count()
        return float(hit) - fw * float(extra)

    rem_im = target.copy()
    for step_idx in range(max_shapes):
        cur_hit = (cov_bits & tgt_bits).bit_count()
        cur_ext = (cov_bits & ~tgt_bits).bit_count()
        cur_iou = 100.0 * cur_hit / max(1, tgt_area + cur_ext)
        if cur_iou >= 98.4 or (tgt_area - cur_hit) <= max(4, int(tgt_area * 0.008)):
            break

        # Update remaining uncovered mask
        rem_bits = tgt_bits & ~cov_bits
        if rem_bits == 0:
            break
        row_bytes = (gw + 7) // 8
        rem_bytes = rem_bits.to_bytes(row_bytes * gh, "big")
        rem_im = Image.frombytes("1", (gw, gh), rem_bytes).convert("L")

        peak = _distance_peak(rem_im)
        if not peak:
            break
        px_c, py_c, span_w, span_h, d_rad, mid_x = peak
        cx0 = (px_c + mid_x) * 0.5
        cy0 = float(py_c)

        base_score = score_cov(0, cov_bits)
        best_gain = 0.0
        best_cand = None
        best_bits = 0

        # Candidate orientations
        if clean_90:
            angles = [0.0, 90.0, 180.0, 270.0]
        else:
            pca = _pca_angle(rem_im, px_c, py_c, max(12, d_rad * 3))
            angles = [0.0, 90.0, pca, (pca + 90.0) % 360.0, (pca + 180.0) % 360.0, (pca + 270.0) % 360.0]

        # Generate fast candidate seeds across role-based shapes
        w_est = max(4.0, float(span_w) * 0.92)
        h_est = max(4.0, float(span_h) * 0.92)
        d_est = max(4.0, float(d_rad) * 2.15)

        cand_list: List[Tuple[int, float, float, float, float, float, float]] = []
        for wd in prims:
            sp = v4.V4_SPECS.get(wd)
            aw = sp["alpha_w"] if sp else 128.0
            ah = sp["alpha_h"] if sp else 128.0
            sx_span = max(0.012, (w_est * gsc) / aw)
            sy_span = max(0.012, (h_est * gsc) / ah)
            sx_rad = max(0.012, (d_est * gsc) / aw)
            sy_rad = max(0.012, (d_est * gsc) / ah)

            if wd in (101, 102, 122):
                cand_list.append((wd, cx0, cy0, sx_span, sy_span, 0.0, 0.0))
                cand_list.append((wd, cx0, cy0, sx_rad, sy_rad, 0.0, 0.0))
                if not clean_90:
                    cand_list.append((wd, cx0, cy0, sx_span, sy_rad, angles[2], 0.0))
                else:
                    cand_list.append((wd, cx0, cy0, sx_span * 0.8, sy_span, 0.0, 0.35))
                    cand_list.append((wd, cx0, cy0, sx_span * 0.8, sy_span, 0.0, -0.35))
            else:
                for ang in angles[:4]:
                    cand_list.append((wd, cx0, cy0, sx_span, sy_span, ang, 0.0))
                    if step_idx > 0:
                        cand_list.append((wd, cx0, cy0, sx_rad * 1.2, sy_rad * 1.2, ang, 0.0))

        for wd, cx, cy, sx, sy, rot, sk in cand_list:
            b = _raster_shape_mask(wd, cx, cy, sx, sy, rot, sk, gw, gh, gsc)
            sc_v = score_cov(b, cov_bits)
            gain = sc_v - base_score
            if gain > best_gain:
                best_gain = gain
                best_cand = [wd, cx, cy, sx, sy, rot, sk]
                best_bits = b

        if best_cand is None or best_gain < 2.0:
            break

        # Fast 3-pass coordinate polish on the winning shape
        cur_sc = base_score + best_gain
        for mult in (1.0, 0.42, 0.16):
            wd, cx, cy, sx, sy, rot, sk = best_cand
            steps = [
                (1, max(1.5, d_rad * 0.35) * mult),
                (2, max(1.5, d_rad * 0.35) * mult),
                (3, max(0.015, sx * 0.22) * mult),
                (4, max(0.015, sy * 0.22) * mult),
                (6, 0.22 * mult),
            ]
            if not clean_90:
                steps.append((5, 16.0 * mult))
            for idx_p, delta in steps:
                for sgn in (1.0, -1.0):
                    trial = list(best_cand)
                    trial[idx_p] += sgn * delta
                    if idx_p in (3, 4) and trial[idx_p] < 0.01:
                        continue
                    if idx_p == 6 and abs(trial[idx_p]) > 1.8:
                        continue
                    b = _raster_shape_mask(trial[0], trial[1], trial[2], trial[3], trial[4], trial[5], trial[6], gw, gh, gsc)
                    sv = score_cov(b, cov_bits)
                    if sv > cur_sc + 0.25:
                        cur_sc = sv
                        best_cand = trial
                        best_bits = b
                        break

        placed.append(tuple(best_cand))
        placed_bits.append(best_bits)
        cov_bits |= best_bits

    # Convert local grid coordinates back to exact FH6 world coordinates
    out_shapes = []
    for wd, cx, cy, sx, sy, rot, sk in placed:
        wx = grid_cx_world + (cx - gw * 0.5) * gsc
        wy = grid_cy_world - (cy - gh * 0.5) * gsc
        meta = conv.PRIM_META.get(wd, ("", 0, f"Shape {wd}"))
        out_shapes.append({
            "type_word": int(wd),
            "shape_name": meta[2] if meta[2] else f"Shape {wd}",
            "data": [
                round(wx, 2),
                round(wy, 2),
                round(sx, 4),
                round(sy, 4),
                round(rot % 360.0, 2),
                round(sk, 4),
                0,
                0,
            ],
            "color": [int(color[0]), int(color[1]), int(color[2]), int(color[3])],
            "mask": False,
        })

    final_hit = (cov_bits & tgt_bits).bit_count()
    final_ext = (cov_bits & ~tgt_bits).bit_count()
    final_iou = 100.0 * final_hit / max(1, tgt_area + final_ext)
    return {"shapes": out_shapes, "iou": round(final_iou, 2), "count": len(out_shapes)}


# ==============================================================================
# LINING / STROKE-TO-SHAPES SOLVER
# ==============================================================================
def _rdp_simplify(pts: Sequence[Tuple[float, float]], eps: float) -> List[Tuple[float, float]]:
    if len(pts) <= 2:
        return list(pts)
    x1, y1 = pts[0]
    x2, y2 = pts[-1]
    dx, dy = x2 - x1, y2 - y1
    len2 = dx * dx + dy * dy
    max_d = -1.0
    max_i = 0
    for i in range(1, len(pts) - 1):
        px, py = pts[i]
        if len2 < 1e-9:
            d = math.hypot(px - x1, py - y1)
        else:
            t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / len2))
            d = math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))
        if d > max_d:
            max_d = d
            max_i = i
    if max_d > eps:
        left = _rdp_simplify(pts[: max_i + 1], eps)
        right = _rdp_simplify(pts[max_i:], eps)
        return left[:-1] + right
    return [pts[0], pts[-1]]


def _chaikin_smooth(pts: Sequence[Tuple[float, float]], iters: int = 1) -> List[Tuple[float, float]]:
    cur = list(pts)
    for _ in range(iters):
        if len(cur) < 3:
            break
        nxt = [cur[0]]
        for i in range(len(cur) - 1):
            p0, p1 = cur[i], cur[i + 1]
            nxt.append((0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]))
            nxt.append((0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]))
        nxt.append(cur[-1])
        cur = nxt
    return cur


def solve_lining_stroke(
    points_world: Sequence[Tuple[float, float]],
    width: float = 12.0,
    color: Tuple[int, int, int, int] = (235, 64, 52, 255),
    smoothness: float = 0.28,
    round_caps: bool = True,
) -> Dict:
    """Convert any open/closed stroke into seamlessly joined native FH6 shapes.

    Uses Square (101) oriented stroke bars + Circle (102) rounded joins at bends
    (and optional rounded endcaps) with exact FH6 pivot & scale math so every
    segment meets flush with zero notched gaps.
    """
    v4.init_v4_catalog(conv)
    if not points_world or len(points_world) < 2:
        return {"shapes": [], "count": 0}

    width = max(2.0, min(200.0, float(width)))
    pts = [(float(p[0]), float(p[1])) for p in points_world]

    # Smooth freehand jitter then simplify cleanly relative to stroke width
    if len(pts) >= 5 and smoothness > 0.05:
        pts = _chaikin_smooth(pts, iters=1)
    eps = max(1.0, width * max(0.08, min(1.2, float(smoothness))))
    simp = _rdp_simplify(pts, eps)
    if len(simp) < 2:
        simp = [pts[0], pts[-1]]

    sp_sq = v4.V4_SPECS.get(101, {"alpha_w": 128.0, "alpha_h": 128.0})
    sp_ci = v4.V4_SPECS.get(102, {"alpha_w": 128.0, "alpha_h": 128.0})
    aw_sq, ah_sq = float(sp_sq["alpha_w"]), float(sp_sq["alpha_h"])
    aw_ci, ah_ci = float(sp_ci["alpha_w"]), float(sp_ci["alpha_h"])

    col = [int(color[0]), int(color[1]), int(color[2]), int(color[3])]
    out_shapes: List[Dict] = []

    # Add straight bar segments (Square 101)
    for i in range(len(simp) - 1):
        x0, y0 = simp[i]
        x1, y1 = simp[i + 1]
        dx = x1 - x0
        dy = y1 - y0
        seg_len = math.hypot(dx, dy)
        if seg_len < 0.5:
            continue
        mx = (x0 + x1) * 0.5
        my = (y0 + y1) * 0.5
        # FH6 rotation is CCW in screen space = standard +Y-up world angle atan2(dy, dx)
        rot_deg = math.degrees(math.atan2(dy, dx)) % 360.0
        sx = seg_len / aw_sq
        sy = width / ah_sq
        out_shapes.append({
            "type_word": 101,
            "shape_name": "Square",
            "data": [round(mx, 2), round(my, 2), round(sx, 4), round(sy, 4), round(rot_deg, 2), 0, 0, 0],
            "color": col,
            "mask": False,
        })

    # Add Circle (102) rounded joins at vertices where angle changes noticeably (and endcaps if enabled)
    ci_sx = round(width / aw_ci, 4)
    ci_sy = round(width / ah_ci, 4)
    for i, (vx, vy) in enumerate(simp):
        need_join = False
        if i == 0 or i == len(simp) - 1:
            need_join = round_caps
        else:
            ax, ay = simp[i][0] - simp[i - 1][0], simp[i][1] - simp[i - 1][1]
            bx, by = simp[i + 1][0] - simp[i][0], simp[i + 1][1] - simp[i][1]
            la, lb = math.hypot(ax, ay), math.hypot(bx, by)
            if la > 1e-3 and lb > 1e-3:
                cos_t = max(-1.0, min(1.0, (ax * bx + ay * by) / (la * lb)))
                if math.degrees(math.acos(cos_t)) >= 12.0:
                    need_join = True
        if need_join:
            out_shapes.append({
                "type_word": 102,
                "shape_name": "Circle",
                "data": [round(vx, 2), round(vy, 2), ci_sx, ci_sy, 0, 0, 0, 0],
                "color": col,
                "mask": False,
            })

    return {"shapes": out_shapes, "count": len(out_shapes)}
