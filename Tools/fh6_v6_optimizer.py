"""FH6 v6 5-Cycle Multi-Shape Decal Optimizer.

Fixes the two core flaws of triangulation-first converters:
1. Solid-interior fills: fills child-color holes into parent regions so large
   backgrounds (e.g. Bandai rounded square) become a single FH6 shape instead of
   dozens of triangles.
2. Curved-edge fitting: uses greedy multi-shape covering + exact parametric
   builders across the verified 57-shape FH6 Paint Studio catalog (Rounded Square
   122, Circle/Ellipse 102, Half-Disk 109, Quarter-Disk 130, Rings 112/2201,
   Half-Ring 119, Quarter-Ring Band 129, C-Arc 132, Dome/Thin Arcs 2202/2203/2215/2232,
   Crescents 127/136/139, Teardrops 128/2108, Lens 2117, Trapezoid 120, etc.).

Runs 5 explicit optimization cycles on every decal:
  Cycle 1: Multi-shape base decomposition (solid parent fills + parametric + greedy curved cover)
  Cycle 2: Full-canvas coordinate-descent polish of every layer
  Cycle 3: Cluster-to-single-shape merge (consolidate adjacent triangles/bars into 1 curve/rect)
  Cycle 4: Leave-one-out (LOO) pruning of occluded or redundant layers
  Cycle 5: Error-driven gap repair to reach >= 95% visual accuracy + final polish & prune
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from collections import Counter, deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFilter

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import fh6_decal_converter as conv
import fh6_v4_engine as v4

Point = Tuple[float, float]
RGBA = Tuple[int, int, int, int]

# Verified shape families from FH6 Paint Studio (57 unclipped shapes)
SOLID_CURVE_WORDS = [101, 102, 122, 109, 130, 120, 107, 105, 106, 135, 127, 128, 136, 138, 139, 2108, 2117, 2112, 2135, 103, 104]
HOLLOW_ARC_WORDS = [112, 2201, 119, 129, 132, 2202, 2203, 2215, 2222, 2232, 111, 131, 2119, 2128, 2131, 2214, 2231, 2301]
GREEDY_POOL_ALL = [101, 102, 122, 109, 130, 120, 112, 2201, 119, 129, 132, 2202, 2215, 2232, 127, 128, 136, 138, 139, 2117, 2112, 103, 104]
GREEDY_POOL_FAST = [101, 102, 109, 130, 120, 112, 119, 129, 132, 2202, 127, 138, 2117, 103, 104]


def _ensure_catalog():
    v4.init_v4_catalog(conv)


def _crop_and_upscale(src_path: Path, target_max: int = 1200) -> Image.Image:
    im = Image.open(src_path).convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    w, h = im.size
    m = max(w, h)
    if m < 600:
        r = min(target_max / m, 3.0)
        im = im.resize((max(1, round(w * r)), max(1, round(h * r))), Image.Resampling.LANCZOS)
    elif m > target_max:
        r = target_max / m
        im = im.resize((max(1, round(w * r)), max(1, round(h * r))), Image.Resampling.LANCZOS)
    return im


def _color_dist(a: RGBA, b: RGBA) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _is_illustration(im: Image.Image) -> bool:
    """Detect whether source is a richly shaded illustration/portrait vs a flat vector logo."""
    small = im.copy()
    small.thumbnail((120, 120), Image.Resampling.LANCZOS)
    px = [p[:3] for p in small.get_flattened_data() if p[3] >= 180]
    if not px:
        return False
    # Bucket into 24-step RGB cubes; flat logos have very few populated cubes
    cubes = Counter((r // 24, g // 24, b // 24) for r, g, b in px)
    significant = [c for c in cubes.values() if c >= max(4, len(px) * 0.003)]
    return len(significant) >= 14


def _eval_full_canvas(
    shapes: Sequence[conv.FH6Shape],
    src_eval: Image.Image,
    coord_scale: float,
    rgb_tol: float = 28.0,
) -> Tuple[float, float, Image.Image]:
    """Render shapes onto exact src_eval grid and compute (match_pct, iou_pct, rendered)."""
    w, h = src_eval.size
    rend = v4.render_v4_preview(conv, shapes, w, h, coord_scale, bg=(0, 0, 0, 0))
    sp = src_eval.get_flattened_data()
    rp = rend.get_flattened_data()
    union = inter = close = 0
    tol3 = rgb_tol * 3.0
    for (sr, sg, sb, sa), (rr, rg, rb, ra) in zip(sp, rp):
        sm = sa >= 128
        rm = ra >= 128
        if sm or rm:
            union += 1
            if sm and rm:
                inter += 1
                if (abs(sr - rr) + abs(sg - rg) + abs(sb - rb)) < tol3:
                    close += 1
    iou = 100.0 * inter / max(1, union)
    match = 100.0 * close / max(1, union)
    return match, iou, rend


def _rasterize_shape_bitmask(sh: conv.FH6Shape, grid: v4.CompGridV2) -> int:
    return grid.raster_shape(sh)


def _greedy_cover_component(
    grid: v4.CompGridV2,
    color: RGBA,
    max_shapes: int,
    target_cov: float = 0.985,
    max_ov: float = 0.032,
    max_hov: float = 0.008,
    allow_skew: bool = True,
    pool: Sequence[int] = GREEDY_POOL_FAST,
) -> Tuple[List[conv.FH6Shape], float, float, float]:
    """Greedy multi-shape cover of a single region using all FH6 shapes (curves, disks, rings, bars).

    Each step finds the largest uncovered blob inside the region, proposes candidate
    shapes from the FH6 catalog aligned to that blob, polishes the best candidates
    to maximize (new_covered - overshoot_penalty), and accepts the winner.
    """
    gw, gh = grid.gw, grid.gh
    target = grid.target_bits
    t_cnt = max(1, grid.target_cnt)
    forbidden = grid.forbid_bits
    hard_forbid = grid.hard_forbid_bits

    covered = 0
    placed: List[conv.FH6Shape] = []
    def grid_to_fh6(gx: float, gy: float) -> Point:
        return ((gx - grid.fx_to_gx_b) / grid.fx_to_gx_m, (gy - grid.fy_to_gy_b) / grid.fy_to_gy_m)

    fh6_per_gpx = 1.0 / max(1e-6, 0.5 * (grid.fx_to_gx_m + grid.fy_to_gy_m))

    for step in range(max_shapes):
        rem = target & ~covered
        rem_cnt = rem.bit_count()
        if rem_cnt == 0 or (covered & target).bit_count() / t_cnt >= target_cov:
            break

        # Find bounding box & moments of remaining uncovered pixels (or largest connected chunk)
        rem_pts = []
        # Fast scan of remaining bits
        tmp = rem
        while tmp:
            lsb = tmp & -tmp
            idx = lsb.bit_length() - 1
            rem_pts.append((idx % gw, idx // gw))
            tmp ^= lsb
        if not rem_pts:
            break

        # Split into connected components on grid to focus on largest uncovered blob
        rem_set = set(rem_pts)
        blobs = []
        visited = set()
        for pt in rem_pts:
            if pt in visited:
                continue
            q = deque([pt])
            visited.add(pt)
            bl = []
            while q:
                x0, y0 = q.popleft()
                bl.append((x0, y0))
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    np_ = (x0 + dx, y0 + dy)
                    if np_ in rem_set and np_ not in visited:
                        visited.add(np_)
                        q.append(np_)
            blobs.append(bl)
        blobs.sort(key=len, reverse=True)
        blob = blobs[0]
        if len(blob) < max(2, int(t_cnt * 0.0025)):
            break

        bxs = [p[0] for p in blob]
        bys = [p[1] for p in blob]
        min_x, max_x = min(bxs), max(bxs)
        min_y, max_y = min(bys), max(bys)
        bw_g = max(1.0, max_x - min_x + 1.0)
        bh_g = max(1.0, max_y - min_y + 1.0)
        mx_g = sum(bxs) / len(blob)
        my_g = sum(bys) / len(blob)
        sxx = sum((x - mx_g) ** 2 for x in bxs)
        syy = sum((y - my_g) ** 2 for y in bys)
        sxy = sum((x - mx_g) * (y - my_g) for x, y in blob)
        pca_deg = math.degrees(0.5 * math.atan2(2.0 * sxy, sxx - syy))

        cx_f, cy_f = grid_to_fh6(0.5 * (min_x + max_x + 1), 0.5 * (min_y + max_y + 1))
        bw_f = bw_g * fh6_per_gpx
        bh_f = bh_g * fh6_per_gpx

        # Build candidate angles: ALWAYS test axis-aligned (0, 90, 180, 270) + PCA
        angles = [0.0, 90.0, 180.0, 270.0]
        for a in (pca_deg, pca_deg + 90.0, pca_deg + 180.0, pca_deg + 270.0):
            am = (-a) % 360.0
            if all(min(abs(am - b), 360.0 - abs(am - b)) > 6.0 for b in angles):
                angles.append(am)

        # Evaluate quick candidates
        best_sh = None
        best_score = -1e9
        best_bits = 0

        # Penalty weights: strictly prevent ANY shape from bulging outside target!
        w_ov = 6.0
        w_hov = 30.0

        # Propose shapes from pool
        cands: List[conv.FH6Shape] = []

        # 1) Maximal inscribed horizontal & vertical bars (snaps straight letter stems like b, d, B, D, H, Y!)
        # Histogram method on grid rows/cols inside rem (strictly inside allowed_bits)
        allowed = grid.allowed_bits
        heights = [0] * gw
        best_rects = []  # (area, x0, y0, x1, y1)
        for gy in range(min_y, max_y + 1):
            row_off = gy * gw
            for gx in range(min_x, max_x + 1):
                if (allowed >> (row_off + gx)) & 1:
                    heights[gx] += 1
                else:
                    heights[gx] = 0
            # Largest rectangle in histogram for this row
            stack = []
            for gx in range(min_x, max_x + 2):
                h_cur = heights[gx] if gx <= max_x else 0
                start_x = gx
                while stack and stack[-1][1] > h_cur:
                    sx0, sh0 = stack.pop()
                    area = sh0 * (gx - sx0)
                    if area >= 6:
                        best_rects.append((area, sx0, gy - sh0 + 1, gx - 1, gy))
                    start_x = sx0
                stack.append((start_x, h_cur))
        if best_rects:
            best_rects.sort(reverse=True)
            # Take top 3 distinct inscribed rectangles
            seen_r = []
            for area, rx0, ry0, rx1, ry1 in best_rects:
                if len(seen_r) >= 3:
                    break
                rcx_g, rcy_g = 0.5 * (rx0 + rx1 + 1), 0.5 * (ry0 + ry1 + 1)
                if all(abs(rcx_g - ocx) + abs(rcy_g - ocy) > 3.0 for ocx, ocy in seen_r):
                    seen_r.append((rcx_g, rcy_g))
                    rfx, rfy = grid_to_fh6(rcx_g, rcy_g)
                    rw_f = (rx1 - rx0 + 1.0) / grid.fx_to_gx_m
                    rh_f = (ry1 - ry0 + 1.0) / grid.fy_to_gy_m
                    cands.append(conv.FH6Shape(101, rfx, -rfy, max(0.015, rw_f / 128.0), max(0.015, rh_f / 128.0), 0.0, 0.0, color))
                    # Also propose inscribed ellipse & half-disks inside that rect
                    cands.append(conv.FH6Shape(102, rfx, -rfy, max(0.015, rw_f / 128.0), max(0.015, rh_f / 128.0), 0.0, 0.0, color))

        # 2) Shapes aligned to blob bbox & PCA + curved sub-quadrants (top/bottom/left/right halves)
        sub_boxes = [(min_x, min_y, max_x, max_y)]
        if bw_g >= 8 and bh_g >= 8:
            mid_x, mid_y = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)
            if bh_g > bw_g * 1.15:
                sub_boxes.extend([(min_x, min_y, max_x, mid_y), (min_x, mid_y, max_x, max_y)])
            elif bw_g > bh_g * 1.15:
                sub_boxes.extend([(min_x, min_y, mid_x, max_y), (mid_x, min_y, max_x, max_y)])

        for w in pool:
            if w not in v4.V4_SPECS:
                continue
            sp = v4.V4_SPECS[w]
            aw, ah = sp["alpha_w"], sp["alpha_h"]
            if w in (101, 102, 122, 112, 2201):
                angs = [0.0] + ([(-pca_deg) % 360.0] if abs(pca_deg % 90.0) > 6.0 else [])
            elif w in (109, 119, 132, 2202, 2215, 120, 2117, 103):
                angs = angles[:6]
            else:
                angs = angles[:4]
            for sbx0, sby0, sbx1, sby1 in sub_boxes:
                # Only test sub-boxes on key curved/bar primitives to stay fast
                if (sbx0, sby0, sbx1, sby1) != (min_x, min_y, max_x, max_y) and w not in (101, 102, 109, 112, 119, 132, 2202):
                    continue
                scx, scy = grid_to_fh6(0.5 * (sbx0 + sbx1 + 1), 0.5 * (sby0 + sby1 + 1))
                sbw_f = max(1.0, sbx1 - sbx0 + 1.0) / grid.fx_to_gx_m
                sbh_f = max(1.0, sby1 - sby0 + 1.0) / grid.fy_to_gy_m
                for rot in angs:
                    if abs(rot % 180.0) < 1e-3:
                        w_use, h_use = sbw_f, sbh_f
                    elif abs((rot - 90.0) % 180.0) < 1e-3:
                        w_use, h_use = sbh_f, sbw_f
                    else:
                        if (sbx0, sby0, sbx1, sby1) != (min_x, min_y, max_x, max_y):
                            continue
                        rad = math.radians(-rot)
                        ca, sa = math.cos(rad), math.sin(rad)
                        us = [(x - mx_g) * ca + (y - my_g) * sa for x, y in blob]
                        vs = [-(x - mx_g) * sa + (y - my_g) * ca for x, y in blob]
                        w_use = max(1.0, (max(us) - min(us) + 1.0)) * fh6_per_gpx
                        h_use = max(1.0, (max(vs) - min(vs) + 1.0)) * fh6_per_gpx
                    sx = max(0.015, w_use / aw)
                    sy = max(0.015, h_use / ah)
                    cands.append(conv.FH6Shape(w, scx, -scy, sx, sy, rot, 0.0, color))

        # Score all proposals quickly
        scored = []
        for sh in cands:
            bits = _rasterize_shape_bitmask(sh, grid)
            gain = (bits & rem).bit_count()
            if gain == 0:
                continue
            ov = (bits & forbidden).bit_count()
            hov = (bits & hard_forbid).bit_count()
            sc = gain - w_ov * ov - w_hov * hov
            # Prefer crisp Square (101) over Circle (102) on rectangular stems like 'I', and smooth shapes over triangles
            if sh.word in (101, 122):
                sc += 2.5
            elif sh.word in (102, 112, 2201):
                sc += 1.5
            elif sh.word in (109, 119, 129, 130, 132, 2202, 2215):
                sc += 0.8
            scored.append((sc, gain, sh, bits))

        if not scored:
            break
        scored.sort(key=lambda t: t[0], reverse=True)

        # Polish top 3 candidates with coordinate descent
        for _sc, _g, cand_sh, _bits in scored[:3]:
            p_sh, p_bits, _ = _polish_against_rem(
                cand_sh, grid, rem, forbidden, hard_forbid, w_ov, w_hov, allow_skew=allow_skew
            )
            gain = (p_bits & rem).bit_count()
            ov = (p_bits & forbidden).bit_count()
            hov = (p_bits & hard_forbid).bit_count()
            sc = gain - w_ov * ov - w_hov * hov
            if p_sh.word in (101, 102, 122, 112, 2201):
                sc += 1.5
            elif p_sh.word in (109, 119, 129, 130, 132, 2202, 2215):
                sc += 0.8
            if sc > best_score and gain >= max(2, int(t_cnt * 0.002)):
                best_score = sc
                best_sh = p_sh
                best_bits = p_bits

        if best_sh is None or best_score <= 0:
            break

        # Check cumulative overshoot doesn't blow budget
        new_cov = covered | best_bits
        ov_frac = (new_cov & forbidden).bit_count() / t_cnt
        hov_frac = (new_cov & hard_forbid).bit_count() / t_cnt
        if ov_frac > max_ov * 1.4 or hov_frac > max_hov * 1.5:
            # Try shrinking slightly
            shrunk = conv.FH6Shape(
                best_sh.word, best_sh.x, best_sh.y,
                best_sh.sx * 0.90, best_sh.sy * 0.90,
                best_sh.rotation, best_sh.skew, best_sh.color
            )
            sb = _rasterize_shape_bitmask(shrunk, grid)
            if (sb & rem).bit_count() >= 2 and ((covered | sb) & forbidden).bit_count() / t_cnt <= max_ov * 1.4:
                best_sh, best_bits = shrunk, sb
                new_cov = covered | best_bits
            else:
                break

        placed.append(best_sh)
        covered = new_cov

    iou, cov, ov, hov = grid.eval_shapes_detailed(placed) if placed else (0.0, 0.0, 0.0, 0.0)
    return placed, iou, cov, ov


def _polish_against_rem(
    sh: conv.FH6Shape,
    grid: v4.CompGridV2,
    rem: int,
    forbidden: int,
    hard_forbid: int,
    w_ov: float,
    w_hov: float,
    allow_skew: bool = True,
) -> Tuple[conv.FH6Shape, int, float]:
    """Fast multi-scale coordinate descent on (x, y, sx, sy, rotation, skew)."""
    best = sh
    best_bits = _rasterize_shape_bitmask(best, grid)

    def score_of(bits: int) -> float:
        return (bits & rem).bit_count() - w_ov * (bits & forbidden).bit_count() - w_hov * (bits & hard_forbid).bit_count()

    best_sc = score_of(best_bits)
    step_xy = max(1.0, grid.coord_scale / grid.gscale * 2.5)

    for scale_mul in (1.0, 0.45, 0.18):
        dxy = step_xy * scale_mul
        ds = 0.14 * scale_mul
        drot = 6.0 * scale_mul
        dsk = 0.12 * scale_mul

        # Try x, y, sx, sy
        for attr, deltas in (
            ("x", (-dxy, dxy)),
            ("y", (-dxy, dxy)),
            ("sx", (-best.sx * ds, best.sx * ds)),
            ("sy", (-best.sy * ds, best.sy * ds)),
        ):
            for dv in deltas:
                nv = getattr(best, attr) + dv
                if attr in ("sx", "sy") and nv < 0.01:
                    continue
                cand = conv.FH6Shape(
                    best.word,
                    nv if attr == "x" else best.x,
                    nv if attr == "y" else best.y,
                    nv if attr == "sx" else best.sx,
                    nv if attr == "sy" else best.sy,
                    best.rotation,
                    best.skew,
                    best.color,
                )
                bits = _rasterize_shape_bitmask(cand, grid)
                sc = score_of(bits)
                if sc > best_sc + 0.05:
                    best, best_bits, best_sc = cand, bits, sc

        # Lock axis-aligned bars/badges (0/90/180/270) so letters like B, A, N, I never drift off-axis!
        if abs(best.rotation % 90.0) > 1.5 and best.word not in (122, 107):
            for dr in (-drot, drot):
                cand = conv.FH6Shape(
                    best.word, best.x, best.y, best.sx, best.sy,
                    (best.rotation + dr) % 360.0, best.skew, best.color,
                )
                bits = _rasterize_shape_bitmask(cand, grid)
                sc = score_of(bits)
                if sc > best_sc + 1.0:
                    best, best_bits, best_sc = cand, bits, sc

        if allow_skew and best.word in (101, 102, 120, 109, 112, 119):
            for dk in (-dsk, dsk):
                nk = best.skew + dk
                if abs(nk) > 0.95:
                    continue
                cand = conv.FH6Shape(
                    best.word, best.x, best.y, best.sx, best.sy,
                    best.rotation, nk, best.color,
                )
                bits = _rasterize_shape_bitmask(cand, grid)
                sc = score_of(bits)
                if sc > best_sc + 0.5:
                    best, best_bits, best_sc = cand, bits, sc

    return best, best_bits, best_sc


def _fit_rounded_rect_exact(
    outer_fh6: List[Point],
    color: RGBA,
    grid: v4.CompGridV2,
) -> Optional[Tuple[List[conv.FH6Shape], float]]:
    """Explicit axis-aligned (0 deg) + rotated rounded-rectangle & square fitter.

    Fixes Bandai and every rounded-badge logo: tries 0 deg FIRST so near-square
    badges NEVER get tilted by unstable PCA angles, and checks BOTH 1L Rounded Square
    (122) and exact arbitrary-radius 6L (2x Square 101 + 4x Circle 102).
    """
    xs = [p[0] for p in outer_fh6]
    ys = [p[1] for p in outer_fh6]
    ox0, ox1 = min(xs), max(xs)
    oy0, oy1 = min(ys), max(ys)
    bw, bh = ox1 - ox0, oy1 - oy0
    if bw < 6.0 or bh < 6.0:
        return None
    area = abs(conv.polygon_signed_area(outer_fh6))
    fill_r = area / max(1.0, bw * bh)
    if fill_r < 0.72:
        return None
    cx = 0.5 * (ox0 + ox1)
    cy = 0.5 * (oy0 + oy1)

    best_cands = None
    best_iou = 0.0

    def try_cands(cands: List[conv.FH6Shape], min_iou: float):
        nonlocal best_cands, best_iou
        iou, cov, ov, hov = grid.eval_shapes_detailed(cands)
        if iou >= min_iou and hov <= 0.008:
            # Prefer fewer layers; break ties by higher IoU
            if best_cands is None or len(cands) < len(best_cands) or (len(cands) == len(best_cands) and iou > best_iou):
                best_cands = cands
                best_iou = iou

    # 1) Plain Square (101) — 1 layer
    sh_sq = conv.FH6Shape(101, cx, -cy, bw / 128.0, bh / 128.0, 0.0, 0.0, color)
    try_cands([sh_sq], 0.985)

    # 2) Rounded Square (122) — 1 layer (axis-aligned, polished in x,y,sx,sy ONLY!)
    if 122 in v4.V4_SPECS:
        sp = v4.V4_SPECS[122]
        sh_rs = conv.FH6Shape(122, cx, -cy, bw / sp["alpha_w"], bh / sp["alpha_h"], 0.0, 0.0, color)
        p_rs, _, _ = _polish_against_rem(sh_rs, grid, grid.target_bits, grid.forbid_bits, grid.hard_forbid_bits, 2.0, 8.0, allow_skew=False)
        try_cands([p_rs], 0.975)

    # 3) Circle / Ellipse (102) — 1 layer
    sh_ci = conv.FH6Shape(102, cx, -cy, bw / 128.0, bh / 128.0, 0.0, 0.0, color)
    p_ci, _, _ = _polish_against_rem(sh_ci, grid, grid.target_bits, grid.forbid_bits, grid.hard_forbid_bits, 2.0, 8.0, allow_skew=False)
    try_cands([p_ci], 0.975)

    if best_cands is not None:
        return best_cands, best_iou

    # 4) Exact arbitrary-radius rounded rect: 2x Square 101 + 4x Circle 102 = 6 layers
    deficit = max(0.0, bw * bh - area)
    r_est = math.sqrt(deficit / (4.0 - math.pi))
    r_max = 0.5 * min(bw, bh)
    if 0.04 * r_max < r_est < 0.96 * r_max:
        for r_mul in (0.90, 1.0, 1.12):
            r = min(r_max * 0.98, max(1.0, r_est * r_mul))
            cands = [
                conv.FH6Shape(101, cx, -cy, bw / 128.0, max(0.01, (bh - 2 * r) / 128.0), 0.0, 0.0, color),
                conv.FH6Shape(101, cx, -cy, max(0.01, (bw - 2 * r) / 128.0), bh / 128.0, 0.0, 0.0, color),
            ]
            for sx_s in (-1.0, 1.0):
                for sy_s in (-1.0, 1.0):
                    px = cx + sx_s * (0.5 * bw - r)
                    py = cy + sy_s * (0.5 * bh - r)
                    cands.append(conv.FH6Shape(102, px, -py, (2 * r) / 128.0, (2 * r) / 128.0, 0.0, 0.0, color))
            try_cands(cands, 0.975)

    return (best_cands, best_iou) if best_cands is not None else None


def _cycle2_global_polish(
    shapes: List[conv.FH6Shape],
    src_eval: Image.Image,
    coord_scale: float,
    max_layers_to_polish: int = 160,
) -> List[conv.FH6Shape]:
    """Cycle 2: Polish individual shape parameters against the full source image."""
    if len(shapes) > max_layers_to_polish:
        # Polish top-impact shapes (largest area) to keep runtime fast on 600+L portraits
        order = sorted(range(len(shapes)), key=lambda i: shapes[i].sx * shapes[i].sy, reverse=True)[:max_layers_to_polish]
    else:
        order = list(range(len(shapes)))

    w, h = src_eval.size
    sp = list(src_eval.get_flattened_data())
    cur = list(shapes)

    def canvas_err(sh_list: Sequence[conv.FH6Shape]) -> float:
        rend = v4.render_v4_preview(conv, sh_list, w, h, coord_scale, bg=(0, 0, 0, 0))
        rp = rend.get_flattened_data()
        err = 0.0
        for (sr, sg, sb, sa), (rr, rg, rb, ra) in zip(sp, rp):
            sm = sa >= 128
            rm = ra >= 128
            if sm and rm:
                err += abs(sr - rr) + abs(sg - rg) + abs(sb - rb)
            elif sm or rm:
                err += 420.0
        return err

    base_err = canvas_err(cur)
    dxy = max(0.8, coord_scale * 1.2)

    for idx in order:
        s = cur[idx]
        for attr, delta in (("x", -dxy), ("x", dxy), ("y", -dxy), ("y", dxy),
                            ("sx", -s.sx * 0.04), ("sx", s.sx * 0.04),
                            ("sy", -s.sy * 0.04), ("sy", s.sy * 0.04)):
            nv = getattr(s, attr) + delta
            if attr in ("sx", "sy") and nv < 0.01:
                continue
            cand = conv.FH6Shape(
                s.word,
                nv if attr == "x" else s.x,
                nv if attr == "y" else s.y,
                nv if attr == "sx" else s.sx,
                nv if attr == "sy" else s.sy,
                s.rotation, s.skew, s.color, s.mask,
            )
            cur[idx] = cand
            e = canvas_err(cur)
            if e < base_err - 25.0:
                base_err = e
                s = cand
            else:
                cur[idx] = s
    return cur


def _cycle3_cluster_merge(
    shapes: List[conv.FH6Shape],
    src_eval: Image.Image,
    coord_scale: float,
) -> List[conv.FH6Shape]:
    """Cycle 3: Merge adjacent same-color triangle/bar clusters into 1 curved/rect FH6 shape."""
    if len(shapes) < 4 or len(shapes) > 350:
        return shapes
    w, h = src_eval.size
    sp = list(src_eval.get_flattened_data())
    cur = list(shapes)

    def eval_match(sh_list: Sequence[conv.FH6Shape]) -> Tuple[float, float]:
        rend = v4.render_v4_preview(conv, sh_list, w, h, coord_scale, bg=(0, 0, 0, 0))
        rp = rend.get_flattened_data()
        union = inter = close = 0
        err = 0.0
        for (sr, sg, sb, sa), (rr, rg, rb, ra) in zip(sp, rp):
            sm, rm = sa >= 128, ra >= 128
            if sm or rm:
                union += 1
                if sm and rm:
                    inter += 1
                    d = abs(sr - rr) + abs(sg - rg) + abs(sb - rb)
                    err += d
                    if d < 84:
                        close += 1
                else:
                    err += 420.0
        return 100.0 * close / max(1, union), err

    base_m, base_e = eval_match(cur)
    i = 0
    while i < len(cur) - 1:
        # Find contiguous run of same color shapes that overlap/are near each other
        col = cur[i].color
        run_end = i + 1
        while run_end < len(cur) and cur[run_end].color == col and (run_end - i) < 8:
            run_end += 1
        if run_end - i >= 2:
            sub = cur[i:run_end]
            # Check bounding box of sub-cluster
            xs, ys = [], []
            for s in sub:
                for lx, ly in ((-64, -64), (64, -64), (64, 64), (-64, 64)):
                    px, py = conv.transform_fh6_point(lx, ly, s.x, s.y, s.sx, s.sy, s.rotation, s.skew)
                    xs.append(px); ys.append(py)
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            bw, bh = x1 - x0, y1 - y0
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            # Only attempt merge if cluster is compact (not entire word)
            if 4.0 < bw < 320.0 and 4.0 < bh < 320.0:
                best_rep = None
                best_e = base_e
                for w_id in (101, 102, 122, 109, 130, 112, 119, 129, 132, 120):
                    if w_id not in v4.V4_SPECS:
                        continue
                    sp_w = v4.V4_SPECS[w_id]
                    angs = (0.0,) if w_id in (101, 102, 122, 112) else (0.0, 90.0, 180.0, 270.0)
                    for rot in angs:
                        ww, hh = (bw, bh) if rot in (0.0, 180.0) else (bh, bw)
                        cand = conv.FH6Shape(w_id, cx, -cy, ww / sp_w["alpha_w"], hh / sp_w["alpha_h"], rot, 0.0, col)
                        trial = cur[:i] + [cand] + cur[run_end:]
                        tm, te = eval_match(trial)
                        if tm >= base_m - 0.08 and te <= best_e * 1.015:
                            best_e = te
                            best_rep = (cand, tm, te)
                if best_rep is not None:
                    cur = cur[:i] + [best_rep[0]] + cur[run_end:]
                    base_m, base_e = best_rep[1], best_rep[2]
                    i += 1
                    continue
        i += 1
    return cur


def _cycle4_loo_prune(
    shapes: List[conv.FH6Shape],
    src_eval: Image.Image,
    coord_scale: float,
    max_drop_pct: float = 0.04,
) -> List[conv.FH6Shape]:
    """Cycle 4: Leave-one-out pruning of occluded or redundant layers."""
    if len(shapes) <= 3:
        return shapes
    w, h = src_eval.size
    # First fast geometric occlusion prune
    cur = v4.prune_occluded_shapes(conv, shapes, w, h, coord_scale, max_dim_eval=180)
    if len(cur) > 260:
        return cur
    base_m, _, _ = _eval_full_canvas(cur, src_eval, coord_scale)
    i = len(cur) - 1
    while i >= 0 and len(cur) > 2:
        trial = cur[:i] + cur[i + 1:]
        tm, _, _ = _eval_full_canvas(trial, src_eval, coord_scale)
        if tm >= base_m - max_drop_pct:
            cur = trial
            base_m = max(base_m, tm)
        i -= 1
    return cur


def _cycle5_error_repair(
    shapes: List[conv.FH6Shape],
    src_eval: Image.Image,
    coord_scale: float,
    target_match: float = 95.5,
    max_add: int = 80,
) -> Tuple[List[conv.FH6Shape], float]:
    """Cycle 5: Detect pixel error blobs where |src - rend| is high, fit FH6 shapes to patch them."""
    cur = list(shapes)
    match, _, rend = _eval_full_canvas(cur, src_eval, coord_scale)
    if match >= target_match:
        return cur, match

    w, h = src_eval.size
    half_w, half_h = w * 0.5, h * 0.5
    sp = list(src_eval.get_flattened_data())

    added = 0
    while match < target_match and added < max_add and len(cur) < 980:
        rp = list(rend.get_flattened_data())
        # Find pixels where source is opaque and rendered is wrong (missing or wrong color)
        err_pts = []
        for idx, ((sr, sg, sb, sa), (rr, rg, rb, ra)) in enumerate(zip(sp, rp)):
            if sa >= 140:
                if ra < 128 or (abs(sr - rr) + abs(sg - rg) + abs(sb - rb)) >= 84:
                    err_pts.append((idx % w, idx // w, (sr, sg, sb, 255)))
        if len(err_pts) < 4:
            break

        # Cluster error pixels into spatially connected blobs of similar color
        pt_map = {(x, y): col for x, y, col in err_pts}
        visited = set()
        blobs = []
        for x, y, col in err_pts:
            if (x, y) in visited:
                continue
            q = deque([(x, y)])
            visited.add((x, y))
            bl = []
            while q:
                cx, cy = q.popleft()
                c0 = pt_map[(cx, cy)]
                bl.append((cx, cy, c0))
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = cx + dx, cy + dy
                    if (nx, ny) in pt_map and (nx, ny) not in visited:
                        c1 = pt_map[(nx, ny)]
                        if abs(c0[0] - c1[0]) + abs(c0[1] - c1[1]) + abs(c0[2] - c1[2]) < 90:
                            visited.add((nx, ny))
                            q.append((nx, ny))
            if len(bl) >= 3:
                blobs.append(bl)
        if not blobs:
            break
        blobs.sort(key=len, reverse=True)

        improved_any = False
        for bl in blobs[:6]:
            if len(cur) >= 980 or added >= max_add:
                break
            bxs = [p[0] for p in bl]
            bys = [p[1] for p in bl]
            x0, x1 = min(bxs), max(bxs)
            y0, y1 = min(bys), max(bys)
            bw = max(1.0, x1 - x0 + 1.0) * coord_scale
            bh = max(1.0, y1 - y0 + 1.0) * coord_scale
            cx = (0.5 * (x0 + x1 + 1) - half_w) * coord_scale
            cy = (0.5 * (y0 + y1 + 1) - half_h) * coord_scale
            mr = round(sum(p[2][0] for p in bl) / len(bl))
            mg = round(sum(p[2][1] for p in bl) / len(bl))
            mb = round(sum(p[2][2] for p in bl) / len(bl))
            col = (mr, mg, mb, 255)

            # Pick best single shape for this error blob from curves + basic primitives
            best_sh = None
            best_m = match
            for w_id in (102, 101, 109, 130, 120, 103, 104):
                sp_w = v4.V4_SPECS[w_id]
                angs = (0.0,) if w_id in (101, 102) else (0.0, 90.0, 180.0, 270.0)
                for rot in angs:
                    ww, hh = (bw, bh) if rot in (0.0, 180.0) else (bh, bw)
                    cand = conv.FH6Shape(w_id, cx, -cy, max(0.012, ww / sp_w["alpha_w"]), max(0.012, hh / sp_w["alpha_h"]), rot, 0.0, col)
                    tm, _, _ = _eval_full_canvas(cur + [cand], src_eval, coord_scale)
                    if tm > best_m + 0.02:
                        best_m = tm
                        best_sh = cand
            if best_sh is not None:
                cur.append(best_sh)
                match = best_m
                added += 1
                improved_any = True
        if not improved_any:
            break
        match, _, rend = _eval_full_canvas(cur, src_eval, coord_scale)

    return cur, match


def _optimize_vector_logo(
    src_path: Path,
    fh6_width: float = 960.0,
    target_match: float = 95.5,
) -> Tuple[List[conv.FH6Shape], dict]:
    """5-cycle optimization for clean vector / geometric logos."""
    _ensure_catalog()
    work_im = _crop_and_upscale(src_path, target_max=1000)
    work_w, work_h = work_im.size
    coord_scale = fh6_width / float(work_w)

    # Evaluation canvas: ensure wide banners (like Yokohama, Brembo) have >= 84px short side!
    ew, eh = work_w, work_h
    if max(ew, eh) > 320:
        r = 320.0 / max(ew, eh)
        if min(ew, eh) * r < 84.0:
            r = min(480.0 / max(ew, eh), 84.0 / max(1, min(ew, eh)))
        eval_im = work_im.resize((max(8, round(ew * r)), max(8, round(eh * r))), Image.Resampling.LANCZOS)
    else:
        eval_im = work_im.copy()
    eval_scale = fh6_width / float(eval_im.size[0])

    # Cycle 1: Extract regions with parent-fill (fixes Issue #1) & curved-shape fitting (fixes Issue #2)
    # Use merge_dist=42 and min_comp=32 so soft anti-aliased fringes never explode layer count!
    label_grid, palette = conv.quantize_flat_colors(work_im, max_colors=8, merge_dist=42.0)
    components, _ = conv.build_component_tree(label_grid)
    children_by_parent: Dict[int, List] = {}
    comp_by_id = {c.cid: c for c in components}
    for comp in components:
        if comp.parent_cid >= 0:
            children_by_parent.setdefault(comp.parent_cid, []).append(comp)
    cur_min_comp = 32
    opaque_comps = [c for c in components if c.color_idx >= 0 and len(c.pixels) >= cur_min_comp]
    comp_entries = []
    for comp in opaque_comps:
        filled = set(comp.pixels)
        stack = list(children_by_parent.get(comp.cid, []))
        while stack:
            ch = stack.pop()
            if ch.color_idx == -1 and ch.parent_cid == comp.cid:
                if len(ch.pixels) < cur_min_comp:
                    filled.update(ch.pixels)
                continue
            filled.update(ch.pixels)
            stack.extend(children_by_parent.get(ch.cid, []))
        xs = [p[0] for p in filled]
        ys = [p[1] for p in filled]
        bb = (min(xs), min(ys), max(xs), max(ys))
        parent_col: Optional[RGBA] = None
        if comp.parent_cid >= 0 and comp.depth >= 2:
            pcomp = comp_by_id.get(comp.parent_cid)
            if pcomp is not None and pcomp.color_idx >= 0:
                parent_col = palette[pcomp.color_idx]
        comp_entries.append((comp, filled, bb, parent_col))
    comp_entries.sort(key=lambda item: (item[0].depth, -len(item[1])))

    half_w, half_h = work_w * 0.5, work_h * 0.5
    def to_fh6(pt: Point) -> Point:
        return ((pt[0] - half_w) * coord_scale, (pt[1] - half_h) * coord_scale)

    all_shapes: List[conv.FH6Shape] = []
    cur_eps = 1.6
    cur_vw = 3.2
    para_tol = min(0.95, max(0.4, cur_eps * 0.6) * coord_scale)

    for idx, (comp, filled, bb, parent_color) in enumerate(comp_entries):
        color = palette[comp.color_idx]
        # Compute later_set (pixels covered by child layers painted ON TOP of this region)
        later_set = set()
        for j in range(idx + 1, len(comp_entries)):
            b2 = comp_entries[j][2]
            if not (bb[2] + 4 < b2[0] or b2[2] + 4 < bb[0] or bb[3] + 4 < b2[1] or b2[3] + 4 < bb[1]):
                for pt in comp_entries[j][1]:
                    if bb[0] - 4 <= pt[0] <= bb[2] + 4 and bb[1] - 4 <= pt[1] <= bb[3] + 4:
                        later_set.add(pt)

        loops = conv.trace_binary_mask_contours(list(filled), work_w, work_h)
        outer_loops = [lp for lp in loops if conv.polygon_signed_area(lp) > 0]
        hole_loops = [lp for lp in loops if conv.polygon_signed_area(lp) < 0]

        for outer in outer_loops:
            raw_holes = [hl for hl in hole_loops if conv._point_in_polygon(hl[0], outer)]
            simp_outer = v4.simplify_hidden_polygon(conv, outer, cur_eps, cur_vw, filled, later_set)
            if len(simp_outer) < 3:
                continue
            outer_fh6 = [to_fh6(p) for p in simp_outer]
            holes_fh6 = []
            for hl in raw_holes:
                if abs(conv.polygon_signed_area(hl)) < 10.0:
                    continue
                sh_l = conv.simplify_closed_contour(hl, eps=cur_eps, vw_area=cur_vw)
                if len(sh_l) >= 3:
                    holes_fh6.append([to_fh6(p) for p in sh_l])

            if len(outer_loops) == 1:
                loop_px = list(filled)
            else:
                oxs = [p[0] for p in outer]; oys = [p[1] for p in outer]
                ox0, ox1, oy0, oy1 = min(oxs), max(oxs), min(oys), max(oys)
                loop_px = [p for p in filled if ox0 - 1 <= p[0] <= ox1 + 1 and oy0 - 1 <= p[1] <= oy1 + 1] or list(filled)

            grid = v4.CompGridV2(loop_px, list(later_set), work_w, work_h, coord_scale, max_grid=128)

            # Priority A: Exact axis-aligned Square / Rounded Square (122) / Circle / 6L Rounded Rect
            chosen = None
            if not holes_fh6:
                rr = _fit_rounded_rect_exact(outer_fh6, color, grid)
                if rr is not None:
                    chosen = rr[0]

            # Priority B: Baseline triangulation (high-accuracy fallback)
            if chosen is None:
                if holes_fh6:
                    bridged = conv.bridge_holes_into_outer(outer_fh6, holes_fh6)
                    tris = conv.ear_clip_triangulate(bridged, preserve_bridges=True)
                    tri_sh = v4.merge_triangles_v4(
                        conv, tris, color, para_tol, max_skew=1.0, min_alt=0.5,
                        outer_ref=outer_fh6, holes_ref=holes_fh6, seam_tuck=conv.SEAM_TUCK_FH6,
                    )
                else:
                    tris = conv.ear_clip_triangulate(outer_fh6)
                    tri_sh = v4.merge_triangles_v4(
                        conv, tris, color, para_tol, max_skew=1.0, min_alt=0.5,
                        outer_ref=outer_fh6, seam_tuck=conv.SEAM_TUCK_FH6,
                    )
                best_loop = tri_sh
                tri_iou, tri_cov, tri_ov, tri_hov = grid.eval_shapes_detailed(best_loop)

                # Priority C: Parametric curved shapes (Rings 112/2201, Circles, Frames, All-57)
                if len(best_loop) >= 2:
                    param_sh = v4.try_parametric_v2(
                        conv, outer_fh6, holes_fh6, color, grid, tri_iou, tri_ov, tri_hov, max_skew=1.0
                    )
                    if param_sh is not None and len(param_sh) < len(best_loop):
                        # Reject tilted Chamfered Square (107) on near-axis-aligned badges!
                        if not (len(param_sh) == 1 and param_sh[0].word == 107 and abs(param_sh[0].rotation % 90.0) > 1.5):
                            best_loop = param_sh

                # Priority D: Parent-color subtractive overdraw (solid curved outer + parent-color hole)
                if parent_color is not None and len(best_loop) >= 4:
                    ov_sh = v4.try_parent_color_overdraw(conv, parent_color, color, outer_fh6, grid, best_loop)
                    if ov_sh is not None and len(ov_sh) < len(best_loop):
                        best_loop = ov_sh

                # Priority E: Greedy multi-shape curved + bar cover (strict overshoot guard!)
                if len(best_loop) >= 4:
                    g_sh, g_iou, g_cov, g_ov = _greedy_cover_component(
                        grid, color, max_shapes=min(len(best_loop) - 1, 14),
                        target_cov=0.985, max_ov=min(0.022, tri_ov + 0.010),
                        max_hov=0.003,
                        pool=GREEDY_POOL_FAST,
                    )
                    if g_sh and len(g_sh) < len(best_loop) and g_iou >= max(0.945, tri_iou - 0.015) and g_ov <= 0.022:
                        best_loop = g_sh

                # Priority F: v4 curve-bar cover if still many layers
                if len(best_loop) >= 5:
                    cov_sh = v4.try_curve_bar_cover_v2(
                        conv, outer_fh6, holes_fh6, color, grid, best_loop, tri_iou, tri_cov, tri_ov, tri_hov, max_skew=1.0
                    )
                    if cov_sh is not None and len(cov_sh) < len(best_loop):
                        best_loop = cov_sh

                chosen = best_loop

            all_shapes.extend(chosen)

    m1, _, _ = _eval_full_canvas(all_shapes, eval_im, eval_scale)
    log = [f"C1:{len(all_shapes)}L/{m1:.1f}%"]

    # Cycle 2: Global coordinate-descent polish
    all_shapes = _cycle2_global_polish(all_shapes, eval_im, eval_scale)
    m2, _, _ = _eval_full_canvas(all_shapes, eval_im, eval_scale)
    log.append(f"C2:{len(all_shapes)}L/{m2:.1f}%")

    # Cycle 3: Cluster-to-single-shape merge
    all_shapes = _cycle3_cluster_merge(all_shapes, eval_im, eval_scale)
    m3, _, _ = _eval_full_canvas(all_shapes, eval_im, eval_scale)
    log.append(f"C3:{len(all_shapes)}L/{m3:.1f}%")

    # Cycle 4: Leave-one-out pruning
    all_shapes = _cycle4_loo_prune(all_shapes, eval_im, eval_scale)
    m4, _, _ = _eval_full_canvas(all_shapes, eval_im, eval_scale)
    log.append(f"C4:{len(all_shapes)}L/{m4:.1f}%")

    # Cycle 5: Error-driven gap repair + final polish/prune
    all_shapes, m5 = _cycle5_error_repair(all_shapes, eval_im, eval_scale, target_match=target_match)
    if m5 > m4:
        all_shapes = _cycle4_loo_prune(all_shapes, eval_im, eval_scale, max_drop_pct=0.02)
        m5, _, _ = _eval_full_canvas(all_shapes, eval_im, eval_scale)
    log.append(f"C5:{len(all_shapes)}L/{m5:.1f}%")

    return all_shapes, {"cycles": " -> ".join(log), "match_pct": round(m5, 2), "layers": len(all_shapes)}


def _optimize_illustration(
    src_path: Path,
    fh6_width: float = 960.0,
    max_layers: int = 920,
    target_match: float = 95.2,
) -> Tuple[List[conv.FH6Shape], dict]:
    """5-cycle optimization for richly shaded illustrations, anime busts, and chibis.

    Uses 18-22 perceptual colors (preserving eyes, mouth, blush, highlights) +
    curved-shape priority decomposition + Cycles 2-5 polish/merge/prune/repair.
    """
    _ensure_catalog()
    work_im = _crop_and_upscale(src_path, target_max=900)
    work_w, work_h = work_im.size
    coord_scale = fh6_width / float(work_w)

    eval_im = work_im.copy()
    eval_im.thumbnail((220, 220), Image.Resampling.LANCZOS)
    eval_scale = fh6_width / float(eval_im.size[0])

    # Cycle 1: Rich-palette layered regions + curved-shape fitting within budget
    best_c1 = None
    for max_colors, merge_dist, cur_eps, cur_vw, min_comp in (
        (20, 20.0, 1.8, 4.5, 22),
        (16, 26.0, 2.2, 7.0, 30),
        (14, 30.0, 2.8, 11.0, 40),
    ):
        label_grid, palette = conv.quantize_flat_colors(work_im, max_colors=max_colors, merge_dist=merge_dist)
        components, _ = conv.build_component_tree(label_grid)
        children_by_parent: Dict[int, List] = {}
        comp_by_id = {c.cid: c for c in components}
        for comp in components:
            if comp.parent_cid >= 0:
                children_by_parent.setdefault(comp.parent_cid, []).append(comp)
        opaque_comps = [c for c in components if c.color_idx >= 0 and len(c.pixels) >= min_comp]
        comp_entries = []
        for comp in opaque_comps:
            filled = set(comp.pixels)
            stack = list(children_by_parent.get(comp.cid, []))
            while stack:
                ch = stack.pop()
                if ch.color_idx == -1 and ch.parent_cid == comp.cid:
                    if len(ch.pixels) < min_comp:
                        filled.update(ch.pixels)
                    continue
                filled.update(ch.pixels)
                stack.extend(children_by_parent.get(ch.cid, []))
            xs = [p[0] for p in filled]; ys = [p[1] for p in filled]
            bb = (min(xs), min(ys), max(xs), max(ys))
            parent_col = None
            if comp.parent_cid >= 0 and comp.depth >= 2:
                pcomp = comp_by_id.get(comp.parent_cid)
                if pcomp is not None and pcomp.color_idx >= 0:
                    parent_col = palette[pcomp.color_idx]
            comp_entries.append((comp, filled, bb, parent_col))
        comp_entries.sort(key=lambda item: (item[0].depth, -len(item[1])))

        shapes = v4.build_v4_shapes_from_regions(
            conv, comp_entries, palette, work_w, work_h, coord_scale,
            cur_eps=cur_eps, cur_vw=cur_vw, cur_min_alt=0.65,
            max_skew=1.0, min_region_area=min_comp,
            fast_abort_limit=max_layers, drop_trademarks=False, use_curve_cover=False,
        )
        if shapes is not None and len(shapes) <= max_layers:
            best_c1 = shapes
            break
    if best_c1 is None:
        # Fallback: standard v5 large preset
        best_c1, _ = conv.convert_image_to_fh6(
            src_path, max_dim=900, max_colors=14, epsilon=2.6, vw_area=9.0,
            fh6_width=fh6_width, merge_dist=28.0, min_component_px=32, max_layers=max_layers,
        )

    all_shapes = list(best_c1)
    m1, _, _ = _eval_full_canvas(all_shapes, eval_im, eval_scale, rgb_tol=32.0)
    log = [f"C1:{len(all_shapes)}L/{m1:.1f}%"]

    # Cycle 2: Global polish on top-80 highest-area shapes
    all_shapes = _cycle2_global_polish(all_shapes, eval_im, eval_scale, max_layers_to_polish=80)
    m2, _, _ = _eval_full_canvas(all_shapes, eval_im, eval_scale, rgb_tol=32.0)
    log.append(f"C2:{len(all_shapes)}L/{m2:.1f}%")

    # Cycle 3: Cluster merge (skipped if >350L to stay fast, else runs)
    all_shapes = _cycle3_cluster_merge(all_shapes, eval_im, eval_scale)
    m3, _, _ = _eval_full_canvas(all_shapes, eval_im, eval_scale, rgb_tol=32.0)
    log.append(f"C3:{len(all_shapes)}L/{m3:.1f}%")

    # Cycle 4: Occlusion pruning
    all_shapes = _cycle4_loo_prune(all_shapes, eval_im, eval_scale)
    m4, _, _ = _eval_full_canvas(all_shapes, eval_im, eval_scale, rgb_tol=32.0)
    log.append(f"C4:{len(all_shapes)}L/{m4:.1f}%")

    # Cycle 5: Error-driven gap repair (adds smooth ellipses/disks/bars on missing eyes/mouth/highlights!)
    room = max(0, min(90, 960 - len(all_shapes)))
    if room > 0 and m4 < target_match:
        all_shapes, m5 = _cycle5_error_repair(all_shapes, eval_im, eval_scale, target_match=target_match, max_add=room)
    else:
        m5 = m4
    log.append(f"C5:{len(all_shapes)}L/{m5:.1f}%")

    return all_shapes, {"cycles": " -> ".join(log), "match_pct": round(m5, 2), "layers": len(all_shapes)}


def optimize_decal(src_path: Path, fh6_width: float = 960.0) -> Tuple[List[conv.FH6Shape], dict]:
    """Auto-dispatch to vector-logo or illustration 5-cycle optimizer."""
    im = Image.open(src_path).convert("RGBA")
    if _is_illustration(im):
        return _optimize_illustration(src_path, fh6_width=fh6_width)
    return _optimize_vector_logo(src_path, fh6_width=fh6_width)


def save_optimized_json(shapes: Sequence[conv.FH6Shape], out_path: Path) -> None:
    _ensure_catalog()
    payload = {
        "format": "fh6_typecode_json_v1",
        "generator": "fh6_v6_5cycle_optimizer",
        "preset": "optimized",
        "shapes": [s.to_dict() for s in shapes],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    # Quick benchmark on Bandai, Brembo, Yokohama
    ROOT = Path(r"D:\Sponsor Logos")
    for name in ("Bandai.png", "Brembo.png", "Yokohama.png"):
        t0 = time.time()
        sh, st = _optimize_vector_logo(ROOT / "Sources" / name)
        dt = time.time() - t0
        kinds = Counter(conv.PRIM_META.get(s.word, ("", 0, str(s.word)))[2] for s in sh)
        print(f"{name:16s}  {st['cycles']}  ({dt:.1f}s)  top={kinds.most_common(5)}")
