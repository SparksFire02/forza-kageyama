#!/usr/bin/env python3
"""
FH6 v4 Layer-Optimization Engine (All 39 Native Primitives 101-140, Zero Masks)
===============================================================================
Used by fh6_decal_converter.py to dramatically cut layer counts while keeping
95-98%+ visual match, zero hairline seams, |skew| <= 1.0, and zero FH6 masks.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFilter

Point = Tuple[float, float]
RGBA = Tuple[int, int, int, int]

# Complete 39-primitive cache (loaded lazily from Tools/fh6_extended_shapes.json)
V4_SPECS: Dict[int, dict] = {}
V4_PIVOT_IMGS: Dict[int, Image.Image] = {}
V4_BBOX_BITS: Dict[int, int] = {}
V4_BBOX_CNT: Dict[int, int] = {}
PRIM_META_V4: Dict[int, Tuple[str, int, str]] = {}


def init_v4_catalog(base_mod) -> None:
    if V4_SPECS:
        base_mod.PRIM_META.update(PRIM_META_V4)
        return
    spec_path = Path(__file__).resolve().parent / "fh6_extended_shapes.json"
    if not spec_path.exists():
        return
    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    for k, v in raw.items():
        w = int(k)
        # Exclude 2103 (Boomerang 150x174 > 130px pivot crop) so every loaded shape is 100% unclipped!
        if w == 2103:
            continue
        V4_SPECS[w] = v
        fam = v.get("family", "Primitives")
        idx = int(v.get("index", w - 100))
        name = v.get("name") or base_mod.PRIM_META.get(w, (fam, idx, f"Shape {w}"))[2]
        PRIM_META_V4[w] = (fam, idx, name)
        piv_bits = v.get("pivot_mask64") or v.get("mask64")
        pim = Image.new("L", (64, 64), 0)
        pim.putdata([255 if b else 0 for b in piv_bits])
        V4_PIVOT_IMGS[w] = pim
        bm = 0
        cnt = 0
        for b in v["mask64"]:
            bm = (bm << 1) | (1 if b else 0)
            if b:
                cnt += 1
        V4_BBOX_BITS[w] = bm
        V4_BBOX_CNT[w] = cnt
    base_mod.PRIM_META.update(PRIM_META_V4)


def _img_to_bitmask(im: Image.Image) -> int:
    return int.from_bytes(im.convert("1", dither=Image.Dither.NONE).tobytes(), "big")


# ---------------------------------------------------------------------------
# Fast Exact Local Bitmask Grid (with Thin-Gap-Safe Soft/Hard Overshoot)
# ---------------------------------------------------------------------------
class CompGridV2:
    def __init__(
        self,
        comp_pixels: Sequence[Tuple[int, int]],
        later_pixels: Sequence[Tuple[int, int]],
        work_w: int,
        work_h: int,
        coord_scale: float,
        max_grid: int = 128,
    ):
        xs = [p[0] for p in comp_pixels]
        ys = [p[1] for p in comp_pixels]
        pad = 3
        self.x0 = max(0, min(xs) - pad)
        self.y0 = max(0, min(ys) - pad)
        self.x1 = min(work_w, max(xs) + 1 + pad)
        self.y1 = min(work_h, max(ys) + 1 + pad)
        bw = max(1, self.x1 - self.x0)
        bh = max(1, self.y1 - self.y0)
        self.gscale = min(1.0, float(max_grid) / max(bw, bh))
        self.gw = max(8, int(round(bw * self.gscale)))
        self.gh = max(8, int(round(bh * self.gscale)))
        self.gw = ((self.gw + 7) // 8) * 8
        self.sx_px = self.gw / float(bw)
        self.sy_px = self.gh / float(bh)
        self.coord_scale = coord_scale
        self.half_w = work_w * 0.5
        self.half_h = work_h * 0.5

        self.fx_to_gx_m = self.sx_px / coord_scale
        self.fx_to_gx_b = (self.half_w - self.x0) * self.sx_px
        self.fy_to_gy_m = self.sy_px / coord_scale
        self.fy_to_gy_b = (self.half_h - self.y0) * self.sy_px

        t_im = Image.new("L", (bw, bh), 0)
        tp = t_im.load()
        for x, y in comp_pixels:
            tp[x - self.x0, y - self.y0] = 255
        t_small = t_im.resize((self.gw, self.gh), Image.Resampling.BILINEAR) if (self.gw, self.gh) != (bw, bh) else t_im
        self.target_bits = _img_to_bitmask(t_small)
        self.target_cnt = self.target_bits.bit_count()

        if later_pixels:
            a_im = t_im.copy()
            ap = a_im.load()
            for x, y in later_pixels:
                if self.x0 <= x < self.x1 and self.y0 <= y < self.y1:
                    ap[x - self.x0, y - self.y0] = 255
            a_small = a_im.resize((self.gw, self.gh), Image.Resampling.BILINEAR) if (self.gw, self.gh) != (bw, bh) else a_im
            self.allowed_bits = _img_to_bitmask(a_small) | self.target_bits
        else:
            a_small = t_small
            self.allowed_bits = self.target_bits

        self.full_mask = (1 << (self.gw * self.gh)) - 1
        self.forbid_bits = (~self.allowed_bits) & self.full_mask

        # Only grant 1px soft halo when grid resolution isn't heavily downsampled (protects thin gaps like Top Secret!)
        if self.gscale >= 0.22:
            a_bin = a_small.point(lambda v: 255 if v >= 128 else 0)
            dil = a_bin.filter(ImageFilter.MaxFilter(3))
            dil_bits = _img_to_bitmask(dil) | self.allowed_bits
            self.hard_forbid_bits = (~dil_bits) & self.full_mask
            self.soft_forbid_bits = self.forbid_bits & (~self.hard_forbid_bits)
        else:
            self.hard_forbid_bits = self.forbid_bits
            self.soft_forbid_bits = 0

    def raster_shape(self, s) -> int:
        theta = math.radians(-s.rotation)
        ct = math.cos(theta)
        st = math.sin(theta)
        m11 = ct * s.sx
        m12 = (-ct * s.skew - st) * s.sy
        m21 = st * s.sx
        m22 = (-st * s.skew + ct) * s.sy
        a = m11 * self.fx_to_gx_m
        b = m12 * self.fx_to_gx_m
        tx = s.x * self.fx_to_gx_m + self.fx_to_gx_b
        c = m21 * self.fy_to_gy_m
        d = m22 * self.fy_to_gy_m
        ty = (-s.y) * self.fy_to_gy_m + self.fy_to_gy_b

        det = a * d - b * c
        if abs(det) < 1e-10:
            return 0
        inv_det = 1.0 / det
        ia = d * inv_det
        ib = -b * inv_det
        ic = -c * inv_det
        id_ = a * inv_det
        itx = -(ia * tx + ib * ty)
        ity = -(ic * tx + id_ * ty)

        sc_p = 64.0 / 130.0
        mat = (
            ia * sc_p,
            ib * sc_p,
            (itx + 65.0) * sc_p,
            ic * sc_p,
            id_ * sc_p,
            (ity + 65.0) * sc_p,
        )
        src = V4_PIVOT_IMGS.get(s.word)
        if src is None:
            return 0
        warped = src.transform((self.gw, self.gh), Image.Transform.AFFINE, mat, resample=Image.Resampling.NEAREST)
        return _img_to_bitmask(warped)

    def eval_shapes_detailed(self, shapes: Sequence) -> Tuple[float, float, float, float]:
        cov = 0
        for s in shapes:
            cov |= self.raster_shape(s)
        hit = (cov & self.target_bits).bit_count()
        ov = (cov & self.forbid_bits).bit_count()
        hov = (cov & self.hard_forbid_bits).bit_count()
        if self.target_cnt == 0:
            return (0.0, 0.0, 1.0, 1.0)
        return (hit / max(1, self.target_cnt + ov), hit / self.target_cnt, ov / self.target_cnt, hov / self.target_cnt)


def polish_shape_v2(
    base_mod,
    s,
    grid: CompGridV2,
    remaining_bits: int,
    covered_bits: int = 0,
    allow_skew: bool = True,
    steps: int = 2,
    soft_w: float = 2.4,
    hard_w: float = 11.0,
):
    best = base_mod.FH6Shape(s.word, s.x, s.y, s.sx, s.sy, s.rotation, s.skew, s.color, s.mask)
    best_bits = grid.raster_shape(best)
    inv_cov = ~covered_bits

    def score_of(bits: int) -> float:
        g = (bits & remaining_bits).bit_count()
        nb = bits & inv_cov
        sov = (nb & grid.soft_forbid_bits).bit_count()
        hov = (nb & grid.hard_forbid_bits).bit_count()
        return g - soft_w * sov - hard_w * hov

    best_sc = score_of(best_bits)
    span_fh6 = max((grid.x1 - grid.x0), (grid.y1 - grid.y0)) * grid.coord_scale
    base_step_xy = max(1.0, span_fh6 * 0.03)
    base_step_sx = max(0.014, best.sx * 0.06)
    base_step_sy = max(0.014, best.sy * 0.06)
    base_step_rot = 3.2
    base_step_sk = 0.045

    for it in range(steps):
        mult = 1.0 if it == 0 else (0.42 if it == 1 else 0.18)
        deltas = [
            ("x", base_step_xy * mult),
            ("y", base_step_xy * mult),
            ("sx", base_step_sx * mult),
            ("sy", base_step_sy * mult),
            ("rotation", base_step_rot * mult),
        ]
        if allow_skew:
            deltas.append(("skew", base_step_sk * mult))

        for attr, d in deltas:
            orig = getattr(best, attr)
            improved = False
            for sign in (1.0, -1.0):
                val = orig + sign * d
                if attr in ("sx", "sy") and val < 0.005:
                    continue
                if attr == "skew" and abs(val) > base_mod.MAX_SAFE_SKEW:
                    continue
                if attr == "rotation":
                    val = val % 360.0
                setattr(best, attr, val)
                bits = grid.raster_shape(best)
                sc = score_of(bits)
                if sc > best_sc + 0.5:
                    best_sc = sc
                    best_bits = bits
                    orig = val
                    improved = True
                    break
            if not improved:
                setattr(best, attr, orig)

    return best, best_bits, best_sc


# ---------------------------------------------------------------------------
# Geometric Fitters: Circle, Robust Ellipse, Dominant Slant, Trapezoid (120)
# ---------------------------------------------------------------------------
def _kasa_circle_fit(pts: Sequence[Point]) -> Optional[Tuple[float, float, float, float]]:
    n = len(pts)
    if n < 3:
        return None
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    suu = suv = svv = suuu = svvv = suvv = svuu = 0.0
    for x, y in pts:
        u, v = x - mx, y - my
        u2, v2 = u * u, v * v
        suu += u2; svv += v2; suv += u * v
        suuu += u2 * u; svvv += v2 * v; suvv += u * v2; svuu += v * u2
    det = suu * svv - suv * suv
    if abs(det) < 1e-6:
        return None
    rhs1 = 0.5 * (suuu + suvv)
    rhs2 = 0.5 * (svvv + svuu)
    uc = (rhs1 * svv - rhs2 * suv) / det
    vc = (suu * rhs2 - suv * rhs1) / det
    r = math.sqrt(max(1e-9, uc * uc + vc * vc + (suu + svv) / n))
    if r < 2.0 or r > 2500.0:
        return None
    cx, cy = mx + uc, my + vc
    max_err = max(abs(math.hypot(p[0] - cx, p[1] - cy) - r) / r for p in pts)
    return (cx, cy, r, max_err)


def estimate_dominant_skew(polys: Sequence[Sequence[Point]]) -> float:
    votes: List[Tuple[float, float]] = []
    for poly in polys:
        n = len(poly)
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            dx, dy = b[0] - a[0], b[1] - a[1]
            ln = math.hypot(dx, dy)
            if ln < 8.0:
                continue
            if abs(dy) > abs(dx) * 1.35:
                sk = -dx / dy
                if 0.04 <= abs(sk) <= 0.65:
                    votes.append((sk, ln))
    if not votes:
        return 0.0
    votes.sort(key=lambda t: t[0])
    tot_w = sum(w for _, w in votes)
    acc = 0.0
    med = 0.0
    for sk, w in votes:
        acc += w
        if acc >= 0.5 * tot_w:
            med = sk
            break
    near = [(sk, w) for sk, w in votes if abs(sk - med) <= 0.08]
    if sum(w for _, w in near) < 0.45 * tot_w:
        return 0.0
    return sum(sk * w for sk, w in near) / sum(w for _, w in near)


def _unshear_pts(pts: Sequence[Point], skew: float, cy_ref: float) -> List[Point]:
    return [(p[0] + skew * (p[1] - cy_ref), p[1]) for p in pts]


def fit_ellipse_robust(base_mod, poly: Sequence[Point], max_rel_tol: float = 0.19) -> Optional[Tuple[float, float, float, float, float]]:
    if len(poly) < 5:
        return None
    area = abs(base_mod.polygon_signed_area(poly))
    if area < 5.0:
        return None
    mx = sum(p[0] for p in poly) / len(poly)
    my = sum(p[1] for p in poly) / len(poly)
    w_sum = sxx = syy = sxy = 0.0
    n = len(poly)
    for i in range(n):
        p = poly[i]
        w = 0.5 * (base_mod._dist(poly[(i - 1) % n], p) + base_mod._dist(p, poly[(i + 1) % n]))
        dx, dy = p[0] - mx, p[1] - my
        sxx += w * dx * dx; syy += w * dy * dy; sxy += w * dx * dy
        w_sum += w
    if w_sum < 1e-6:
        return None
    ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    ang_deg = math.degrees(ang)
    for card in (0.0, 90.0, -90.0, 180.0):
        if abs(ang_deg - card) < 6.5:
            ang = math.radians(card)
            break
    ca, sa = math.cos(ang), math.sin(ang)
    uxs = [(p[0] - mx) * ca + (p[1] - my) * sa for p in poly]
    uys = [-(p[0] - mx) * sa + (p[1] - my) * ca for p in poly]
    rx = 0.5 * (max(uxs) - min(uxs))
    ry = 0.5 * (max(uys) - min(uys))
    if rx < 2.0 or ry < 2.0:
        return None
    du = 0.5 * (max(uxs) + min(uxs))
    dv = 0.5 * (max(uys) + min(uys))
    cx = mx + du * ca - dv * sa
    cy = my + du * sa + dv * ca
    ell_area = math.pi * rx * ry
    if abs(area - ell_area) / max(area, ell_area) > 0.13:
        return None
    max_rel = max(
        abs(math.hypot(((p[0] - cx) * ca + (p[1] - cy) * sa) / rx, (-(p[0] - cx) * sa + (p[1] - cy) * ca) / ry) - 1.0)
        for p in poly
    )
    if max_rel > max_rel_tol:
        return None
    return (cx, cy, rx, ry, math.degrees(ang))


def make_trapezoid_120_shape(
    base_mod, p0: Point, p1: Point, p2: Point, p3: Point, color: RGBA, max_skew: float = 1.0
):
    pts = [p0, p1, p2, p3]
    for (a0, a1, b0, b1) in ((0, 1, 3, 2), (1, 2, 0, 3)):
        va = (pts[a1][0] - pts[a0][0], pts[a1][1] - pts[a0][1])
        vb = (pts[b1][0] - pts[b0][0], pts[b1][1] - pts[b0][1])
        la, lb = math.hypot(*va), math.hypot(*vb)
        if la < 3.0 or lb < 3.0:
            continue
        if (va[0] * vb[0] + va[1] * vb[1]) / (la * lb) < 0.992:
            continue
        if lb > la:
            a0, a1, b0, b1 = b0, b1, a0, a1
            la, lb = lb, la
        ratio = lb / la
        if not (0.69 <= ratio <= 0.84):
            continue
        mid_a = ((pts[a0][0] + pts[a1][0]) * 0.5, (pts[a0][1] + pts[a1][1]) * 0.5)
        mid_b = ((pts[b0][0] + pts[b1][0]) * 0.5, (pts[b0][1] + pts[b1][1]) * 0.5)
        cx, cy = (mid_a[0] + mid_b[0]) * 0.5, (mid_a[1] + mid_b[1]) * 0.5
        for ta0, ta1 in ((pts[a0], pts[a1]), (pts[a1], pts[a0])):
            m_a = (ta1[0] - ta0[0]) / 64.0
            m_b = (ta1[1] - ta0[1]) / 64.0
            m_c = (mid_b[0] - mid_a[0]) / 128.0
            m_d = (mid_b[1] - mid_a[1]) / 128.0
            dec = base_mod.decompose_fh6_affine(m_a, m_b, m_c, m_d, cx, cy, allow_negative_scale=False)
            if dec is None:
                continue
            x, y, sx, sy, rot, skew = dec
            if sx < 1e-4 or sy < 1e-4 or abs(skew) > max_skew:
                continue
            return base_mod.FH6Shape(120, x, y, sx, sy, rot, skew, color)
    return None


# ---------------------------------------------------------------------------
# Parametric Builders (Circles, Concentric Elliptical Rings, Rounded Rects, Frames, D-Shapes, All-39)
# ---------------------------------------------------------------------------
def try_parametric_v2(
    base_mod,
    outer_fh6: List[Point],
    holes_fh6: List[List[Point]],
    color: RGBA,
    grid: CompGridV2,
    tri_iou: float,
    tri_ov: float,
    tri_hov: float,
    max_skew: float = 1.0,
) -> Optional[List]:
    best_shapes = None
    best_count = 999999
    best_iou = 0.0

    min_iou_ok = min(0.960, max(0.938, tri_iou - 0.014))
    # When grid.gscale >= 0.25, 1px border aliasing is tiny (1-4 source px), so hard overshoot (hov >= 2px)
    # is the true error guard while ov tolerates smooth-curve vs jagged-raster 1px perimeter differences!
    max_ov_ok = max(0.052, tri_ov + 0.028) if grid.gscale >= 0.25 else max(0.022, tri_ov + 0.010)
    max_hov_ok = max(0.011, tri_hov + 0.007)

    def accept(cands: List, iou_floor: float = min_iou_ok, ov_ceil: float = max_ov_ok, hov_ceil: float = max_hov_ok) -> None:
        nonlocal best_shapes, best_count, best_iou
        if not cands or len(cands) > best_count:
            return
        iou, cov, ov, hov = grid.eval_shapes_detailed(cands)
        if iou >= iou_floor and ov <= ov_ceil and hov <= hov_ceil:
            # Prefer smooth Rounded Square (122) over Chamfered Square (107) if IoU is nearly tied
            prefer_smooth = (
                len(cands) == 1 and best_count == 1 and best_shapes is not None
                and cands[0].word == 122 and best_shapes[0].word == 107 and iou >= best_iou - 0.008
            )
            if len(cands) < best_count or prefer_smooth or (len(cands) == best_count and iou > best_iou):
                best_shapes = cands
                best_count = len(cands)
                best_iou = iou

    xs = [p[0] for p in outer_fh6]
    ys = [p[1] for p in outer_fh6]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    skew_est = estimate_dominant_skew([outer_fh6] + list(holes_fh6))
    sk_list = [0.0, skew_est] if abs(skew_est) > 0.04 else [0.0]

    # 1) Solid Ellipse / Circle (102)
    if not holes_fh6:
        for sk in sk_list:
            ou = _unshear_pts(outer_fh6, sk, my) if abs(sk) > 1e-4 else outer_fh6
            el = fit_ellipse_robust(base_mod, ou, max_rel_tol=0.16)
            if el is not None:
                cx, cy, rx, ry, ang = el
                fcx = cx - sk * (cy - my) if abs(sk) > 1e-4 else cx
                rot = 0.0 if abs(sk) > 1e-4 else ((-ang) % 360.0)
                sh = base_mod.FH6Shape(102, fcx, -cy, rx / 64.0, ry / 64.0, rot, sk, color)
                p_sh, _, _ = polish_shape_v2(base_mod, sh, grid, grid.target_bits, allow_skew=True, steps=2)
                accept([p_sh], iou_floor=min(0.966, tri_iou - 0.010))

    # 2) Concentric Elliptical Rings (1-3x Ring 112 — handles Brembo o, Good Smile O x3, Smiley, TYPE-MOON O!)
    if len(holes_fh6) == 1:
        for sk in sk_list:
            ou = _unshear_pts(outer_fh6, sk, my) if abs(sk) > 1e-4 else outer_fh6
            hu = _unshear_pts(holes_fh6[0], sk, my) if abs(sk) > 1e-4 else holes_fh6[0]
            e_out = fit_ellipse_robust(base_mod, ou, max_rel_tol=0.20)
            e_in = fit_ellipse_robust(base_mod, hu, max_rel_tol=0.20)
            if e_out is not None and e_in is not None:
                ocx, ocy, orx, ory, oang = e_out
                icx, icy, irx, iry, _ = e_in
                if math.hypot(ocx - icx, ocy - icy) <= max(orx, ory) * 0.24:
                    ca, sa = math.cos(math.radians(oang)), math.sin(math.radians(oang))
                    h_us = [(p[0] - ocx) * ca + (p[1] - ocy) * sa for p in hu]
                    h_vs = [-(p[0] - ocx) * sa + (p[1] - ocy) * ca for p in hu]
                    hrx = 0.5 * (max(h_us) - min(h_us))
                    hry = 0.5 * (max(h_vs) - min(h_vs))
                    rr_x = hrx / max(orx, 1e-3)
                    rr_y = hry / max(ory, 1e-3)
                    if 0.20 <= min(rr_x, rr_y) <= 0.90:
                        # Test BOTH Thin Ring (2201, r_in=0.835, alpha=108) AND Standard Ring (112, r_in=0.785, alpha=128)!
                        rcx = ocx - sk * (ocy - my) if abs(sk) > 1e-4 else ocx
                        rot = 0.0 if abs(sk) > 1e-4 else ((-oang) % 360.0)
                        if 2201 in V4_SPECS and min(rr_x, rr_y) >= 0.74:
                            sh2201 = base_mod.FH6Shape(2201, rcx, -ocy, orx / 54.0, ory / 54.0, rot, sk, color)
                            p2201, _, _ = polish_shape_v2(base_mod, sh2201, grid, grid.target_bits, allow_skew=(abs(sk) > 0.02), steps=2)
                            accept([p2201], iou_floor=min(0.945, tri_iou - 0.022), ov_ceil=max(0.068, tri_ov + 0.038) if grid.gscale >= 0.25 else max(0.025, tri_ov + 0.012), hov_ceil=max(0.015, tri_hov + 0.010))
                        ring_in = 0.785
                        sxs, sys_ = [1.0], [1.0]
                        cur_x, cur_y = ring_in, ring_in
                        while (cur_x > rr_x + 0.022 or cur_y > rr_y + 0.022) and len(sxs) < 4:
                            # Overlap previous inner edge by +0.055 so concentric rings NEVER leave an inter-ring seam!
                            nx = min(1.0, max(rr_x / ring_in, cur_x + 0.055)) if cur_x > rr_x + 0.02 else sxs[-1]
                            ny = min(1.0, max(rr_y / ring_in, cur_y + 0.055)) if cur_y > rr_y + 0.02 else sys_[-1]
                            sxs.append(nx); sys_.append(ny)
                            cur_x, cur_y = nx * ring_in, ny * ring_in
                        if len(sxs) <= 3:
                            rings = [
                                base_mod.FH6Shape(112, rcx, -ocy, (orx * sxm) / 64.0, (ory * sym) / 64.0, rot, sk, color)
                                for sxm, sym in zip(sxs, sys_)
                            ]
                            if len(rings) == 1:
                                p_sh, _, _ = polish_shape_v2(base_mod, rings[0], grid, grid.target_bits, allow_skew=(abs(sk) > 0.02), steps=2)
                                rings = [p_sh]
                            accept(rings, iou_floor=min(0.950, tri_iou - 0.020), ov_ceil=max(0.062, tri_ov + 0.035) if grid.gscale >= 0.25 else max(0.025, tri_ov + 0.012), hov_ceil=max(0.015, tri_hov + 0.010))

        # 3) Rectangular Frame (1L Square Outline 111 or 4L overlapping Square 101 bars!)
        for sk in sk_list:
            ou = _unshear_pts(outer_fh6, sk, my) if abs(sk) > 1e-4 else outer_fh6
            hu = _unshear_pts(holes_fh6[0], sk, my) if abs(sk) > 1e-4 else holes_fh6[0]
            ox0, ox1 = min(p[0] for p in ou), max(p[0] for p in ou)
            oy0, oy1 = min(p[1] for p in ou), max(p[1] for p in ou)
            hx0, hx1 = min(p[0] for p in hu), max(p[0] for p in hu)
            hy0, hy1 = min(p[1] for p in hu), max(p[1] for p in hu)
            obw, obh = ox1 - ox0, oy1 - oy0
            if obw > 6 and obh > 6 and hx1 - hx0 > 2 and hy1 - hy0 > 2:
                cx_f = 0.5 * (ox0 + ox1) - sk * (0.5 * (oy0 + oy1) - my)
                cy_f = 0.5 * (oy0 + oy1)
                accept([base_mod.FH6Shape(111, cx_f, -cy_f, obw / 128.0, obh / 128.0, 0.0, sk, color)])
                bars = []
                if hy0 - oy0 > 0.5:
                    by = 0.5 * (oy0 + hy0); bx = 0.5 * (ox0 + ox1) - sk * (by - my)
                    bars.append(base_mod.FH6Shape(101, bx, -by, obw / 128.0, (hy0 - oy0) / 128.0, 0.0, sk, color))
                if oy1 - hy1 > 0.5:
                    by = 0.5 * (hy1 + oy1); bx = 0.5 * (ox0 + ox1) - sk * (by - my)
                    bars.append(base_mod.FH6Shape(101, bx, -by, obw / 128.0, (oy1 - hy1) / 128.0, 0.0, sk, color))
                if hx0 - ox0 > 0.5:
                    by = 0.5 * (oy0 + oy1); bx = 0.5 * (ox0 + hx0) - sk * (by - my)
                    bars.append(base_mod.FH6Shape(101, bx, -by, (hx0 - ox0) / 128.0, obh / 128.0, 0.0, sk, color))
                if ox1 - hx1 > 0.5:
                    by = 0.5 * (oy0 + oy1); bx = 0.5 * (hx1 + ox1) - sk * (by - my)
                    bars.append(base_mod.FH6Shape(101, bx, -by, (ox1 - hx1) / 128.0, obh / 128.0, 0.0, sk, color))
                if bars:
                    accept(bars)

    # 4) Whole-Shape Matching across ALL 39 FH6 Primitives!
    if len(holes_fh6) <= 1 and best_count > 1:
        is_hollow = len(holes_fh6) == 1
        sxx = sum((x - mx) ** 2 for x in xs)
        syy = sum((y - my) ** 2 for y in ys)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        pca_deg = math.degrees(0.5 * math.atan2(2.0 * sxy, sxx - syy))
        raw_angles = [0.0, 90.0, 180.0, 270.0, pca_deg, pca_deg + 90.0, pca_deg + 180.0, pca_deg + 270.0]
        if not is_hollow:
            raw_angles.extend([45.0, 135.0, 225.0, 315.0])
        cand_angles: List[float] = []
        for a in raw_angles:
            am = a % 360.0
            if all(min(abs(am - b), 360.0 - abs(am - b)) > 3.5 for b in cand_angles):
                cand_angles.append(am)

        outer_area = abs(base_mod.polygon_signed_area(outer_fh6))
        hole_area = abs(base_mod.polygon_signed_area(holes_fh6[0])) if is_hollow else 0.0
        net_area = max(1.0, outer_area - hole_area)
        word_pool = (
            [111, 112, 113, 114, 115, 116, 117, 118, 119, 140, 2201, 2232]
            if is_hollow
            else [
                101, 102, 105, 106, 107, 108, 109, 110, 120, 121, 122, 123, 124, 125, 126, 127, 128,
                129, 130, 131, 132, 133, 134, 135, 136, 138, 139,
                2108, 2112, 2117, 2119, 2128, 2131, 2135, 2202, 2203, 2214, 2215, 2222, 2231, 2232, 2301,
            ]
        )

        top_cands: List[Tuple[float, object]] = []
        for sk in sk_list:
            o_pts = _unshear_pts(outer_fh6, sk, my) if abs(sk) > 1e-4 else outer_fh6
            angles_use = [0.0, 90.0, 180.0, 270.0] if abs(sk) > 1e-4 else cand_angles
            for ang_deg in angles_use:
                rad = math.radians(ang_deg)
                ca, sa = math.cos(rad), math.sin(rad)
                u_pts = [((p[0] - mx) * ca + (p[1] - my) * sa, -(p[0] - mx) * sa + (p[1] - my) * ca) for p in o_pts]
                us = [q[0] for q in u_pts]; vs = [q[1] for q in u_pts]
                min_u, max_u = min(us), max(us); min_v, max_v = min(vs), max(vs)
                bw, bh = max_u - min_u, max_v - min_v
                if bw < 3.0 or bh < 3.0:
                    continue
                box_fill = net_area / (bw * bh)
                plausible = [w for w in word_pool if w in V4_SPECS and abs(box_fill - V4_SPECS[w]["fill_ratio"]) <= 0.11]
                if not plausible:
                    continue
                im = Image.new("L", (64, 64), 0)
                dr = ImageDraw.Draw(im)
                sxg, syg = 63.0 / bw, 63.0 / bh
                dr.polygon([((u - min_u) * sxg, (v - min_v) * syg) for u, v in u_pts], fill=255)
                if is_hollow:
                    h_raw = _unshear_pts(holes_fh6[0], sk, my) if abs(sk) > 1e-4 else holes_fh6[0]
                    h_pts = [((p[0] - mx) * ca + (p[1] - my) * sa, -(p[0] - mx) * sa + (p[1] - my) * ca) for p in h_raw]
                    dr.polygon([((u - min_u) * sxg, (v - min_v) * syg) for u, v in h_pts], fill=0)
                pbits = _img_to_bitmask(im)
                pcnt = pbits.bit_count()

                cu, cv = 0.5 * (min_u + max_u), 0.5 * (min_v + max_v)
                cx = mx + cu * ca - cv * sa
                cy = my + cu * sa + cv * ca
                if abs(sk) > 1e-4:
                    cx = cx - sk * (cy - my)

                for w in plausible:
                    tbits = V4_BBOX_BITS[w]
                    inter = (pbits & tbits).bit_count()
                    iou64 = inter / max(1, pcnt + V4_BBOX_CNT[w] - inter)
                    if iou64 >= 0.93:
                        sp = V4_SPECS[w]
                        sx_f, sy_f = bw / sp["alpha_w"], bh / sp["alpha_h"]
                        rot_f = (-ang_deg) % 360.0
                        ox_p, oy_p = sp["pivot_off_x"] * sx_f, sp["pivot_off_y"] * sy_f
                        cx_adj = cx - (ox_p * ca - oy_p * sa)
                        cy_adj = cy - (ox_p * sa + oy_p * ca)
                        sh = base_mod.FH6Shape(w, cx_adj, -cy_adj, sx_f, sy_f, rot_f, sk, color)
                        top_cands.append((iou64, sh))

        top_cands.sort(key=lambda t: t[0], reverse=True)
        for _iou64, sh in top_cands[:4]:
            p_sh, _, _ = polish_shape_v2(base_mod, sh, grid, grid.target_bits, allow_skew=(abs(sh.skew) > 0.02 or sh.word in (101, 102, 120)), steps=2)
            # Prefer smooth Rounded Square (122) over Chamfered Square (107) on rounded logos like Bandai!
            accept([p_sh], iou_floor=min(0.972, max(0.955, tri_iou - 0.010)))

    # 5) Parametric Arbitrary-Radius Rounded Rectangle / Capsule (1L / 3L / 6L — fixes Bandai!)
    if not holes_fh6 and best_count > 3 and base_mod._is_convex_cw(outer_fh6):
        sxx = sum((x - mx) ** 2 for x in xs)
        syy = sum((y - my) ** 2 for y in ys)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        pca_deg = math.degrees(0.5 * math.atan2(2.0 * sxy, sxx - syy))
        outer_area = abs(base_mod.polygon_signed_area(outer_fh6))
        for ang_deg in (0.0, pca_deg):
            rad = math.radians(ang_deg)
            ca, sa = math.cos(rad), math.sin(rad)
            u_pts = [((p[0] - mx) * ca + (p[1] - my) * sa, -(p[0] - mx) * sa + (p[1] - my) * ca) for p in outer_fh6]
            us = [q[0] for q in u_pts]; vs = [q[1] for q in u_pts]
            min_u, max_u = min(us), max(us); min_v, max_v = min(vs), max(vs)
            bw, bh = max_u - min_u, max_v - min_v
            if bw < 8.0 or bh < 8.0:
                continue
            fill_r = outer_area / (bw * bh)
            if not (0.78 <= fill_r <= 0.996):
                continue
            deficit = max(0.0, bw * bh - outer_area)
            r_est = math.sqrt(deficit / (4.0 - math.pi))
            r_max = 0.5 * min(bw, bh)
            cu, cv = 0.5 * (min_u + max_u), 0.5 * (min_v + max_v)
            rot_f = (-ang_deg) % 360.0

            def to_world(u: float, v: float) -> Point:
                return (mx + u * ca - v * sa, my + u * sa + v * ca)

            cx, cy = to_world(cu, cv)
            if r_est <= r_max * 0.06:
                accept([base_mod.FH6Shape(101, cx, -cy, bw / 128.0, bh / 128.0, rot_f, 0.0, color)], iou_floor=0.985)
            elif r_est >= r_max * 0.85 and max(bw, bh) > min(bw, bh) * 1.15:
                r = r_max
                cands_pill = []
                if bw >= bh:
                    cands_pill.append(base_mod.FH6Shape(101, cx, -cy, (bw - 2 * r) / 128.0, bh / 128.0, rot_f, 0.0, color))
                    for du in (-(0.5 * bw - r), (0.5 * bw - r)):
                        px, py = to_world(cu + du, cv)
                        cands_pill.append(base_mod.FH6Shape(102, px, -py, (2 * r) / 128.0, (2 * r) / 128.0, rot_f, 0.0, color))
                else:
                    cands_pill.append(base_mod.FH6Shape(101, cx, -cy, bw / 128.0, (bh - 2 * r) / 128.0, rot_f, 0.0, color))
                    for dv in (-(0.5 * bh - r), (0.5 * bh - r)):
                        px, py = to_world(cu, cv + dv)
                        cands_pill.append(base_mod.FH6Shape(102, px, -py, (2 * r) / 128.0, (2 * r) / 128.0, rot_f, 0.0, color))
                accept(cands_pill, iou_floor=0.975)
            elif r_est < r_max * 0.92:
                if 122 in V4_SPECS:
                    accept([base_mod.FH6Shape(122, cx, -cy, bw / 128.0, bh / 128.0, rot_f, 0.0, color)], iou_floor=0.980)
                if best_count > 6:
                    r = min(r_est, r_max * 0.98)
                    rr_shapes = [
                        base_mod.FH6Shape(101, cx, -cy, bw / 128.0, max(1e-3, bh - 2 * r) / 128.0, rot_f, 0.0, color),
                        base_mod.FH6Shape(101, cx, -cy, max(1e-3, bw - 2 * r) / 128.0, bh / 128.0, rot_f, 0.0, color),
                    ]
                    for su in (-1.0, 1.0):
                        for sv in (-1.0, 1.0):
                            px, py = to_world(cu + su * (0.5 * bw - r), cv + sv * (0.5 * bh - r))
                            rr_shapes.append(base_mod.FH6Shape(102, px, -py, (2 * r) / 128.0, (2 * r) / 128.0, rot_f, 0.0, color))
                    accept(rr_shapes, iou_floor=0.985)

    # 6) Exact 2-layer D-Shape / Rounded-End (Square 101 + Half-Disk 109 — handles Bandai D, U-base, B-lobes!)
    if not holes_fh6 and best_count > 2:
        for sk in sk_list:
            ou = _unshear_pts(outer_fh6, sk, my) if abs(sk) > 1e-4 else outer_fh6
            ox0, ox1 = min(p[0] for p in ou), max(p[0] for p in ou)
            oy0, oy1 = min(p[1] for p in ou), max(p[1] for p in ou)
            bw, bh = ox1 - ox0, oy1 - oy0
            if bw < 8 or bh < 8:
                continue
            cx_m, cy_m = 0.5 * (ox0 + ox1), 0.5 * (oy0 + oy1)
            for frac in (0.35, 0.50, 0.65):
                # Right-facing D (109 rot=90 -> dome points RIGHT)
                rw, lw = bw * (1.0 - frac), bw * frac
                bx = ox0 + lw * 0.5 - sk * (cy_m - my)
                dx_hd = ox0 + lw + rw * 0.5 - sk * (cy_m - my)
                accept([
                    base_mod.FH6Shape(101, bx, -cy_m, (lw + rw * 0.08) / 128.0, bh / 128.0, 0.0, sk, color),
                    base_mod.FH6Shape(109, dx_hd, -cy_m, bh / 128.0, rw / 64.0, 90.0, 0.0, color),
                ])
                # Left-facing D (109 rot=270 -> dome points LEFT)
                bx_l = ox1 - lw * 0.5 - sk * (cy_m - my)
                dx_l = ox0 + rw * 0.5 - sk * (cy_m - my)
                accept([
                    base_mod.FH6Shape(101, bx_l, -cy_m, (lw + rw * 0.08) / 128.0, bh / 128.0, 0.0, sk, color),
                    base_mod.FH6Shape(109, dx_l, -cy_m, bh / 128.0, rw / 64.0, 270.0, 0.0, color),
                ])
                # Bottom-facing U (109 rot=0 -> dome points DOWN)
                th_top, bh_bot = bh * frac, bh * (1.0 - frac)
                ty_sq, by_hd = oy0 + th_top * 0.5, oy0 + th_top + bh_bot * 0.5
                accept([
                    base_mod.FH6Shape(101, cx_m - sk * (ty_sq - my), -ty_sq, bw / 128.0, (th_top + bh_bot * 0.08) / 128.0, 0.0, sk, color),
                    base_mod.FH6Shape(109, cx_m - sk * (by_hd - my), -by_hd, bw / 128.0, bh_bot / 64.0, 0.0, sk, color),
                ])
                # Top-facing Arch (109 rot=180 -> dome points UP)
                ty_hd, by_sq = oy0 + bh_bot * 0.5, oy1 - th_top * 0.5
                accept([
                    base_mod.FH6Shape(101, cx_m - sk * (by_sq - my), -by_sq, bw / 128.0, (th_top + bh_bot * 0.08) / 128.0, 0.0, sk, color),
                    base_mod.FH6Shape(109, cx_m - sk * (ty_hd - my), -ty_hd, bw / 128.0, bh_bot / 64.0, 180.0, sk, color),
                ])

    return best_shapes


# ---------------------------------------------------------------------------
# Opaque Parent-Color Subtractive Overdraw (for depth>=2 Concave Letters, ZERO Masks!)
# ---------------------------------------------------------------------------
def try_parent_color_overdraw(
    base_mod,
    parent_color: RGBA,
    fg_color: RGBA,
    outer_fh6: List[Point],
    grid: CompGridV2,
    tri_shapes: List,
) -> Optional[List]:
    if len(tri_shapes) < 8:
        return None
    pts = sorted(set(outer_fh6))
    if len(pts) < 4:
        return None
    lower = []
    for p in pts:
        while len(lower) >= 2 and base_mod._cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and base_mod._cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return None
    if abs(base_mod.polygon_signed_area(hull)) <= abs(base_mod.polygon_signed_area(outer_fh6)) * 1.12:
        return None

    hull_im = Image.new("L", (grid.gw, grid.gh), 0)
    hull_gpts = [((p[0] * grid.fx_to_gx_m + grid.fx_to_gx_b), (p[1] * grid.fy_to_gy_m + grid.fy_to_gy_b)) for p in hull]
    ImageDraw.Draw(hull_im).polygon(hull_gpts, fill=255)
    hull_bits = _img_to_bitmask(hull_im)

    hull_grid = CompGridV2.__new__(CompGridV2)
    hull_grid.__dict__.update(grid.__dict__)
    hull_grid.target_bits = hull_bits
    hull_grid.target_cnt = hull_bits.bit_count()
    hull_grid.allowed_bits = hull_bits | grid.allowed_bits
    hull_grid.forbid_bits = (~hull_grid.allowed_bits) & grid.full_mask
    dil_h = hull_im.filter(ImageFilter.MaxFilter(3))
    hull_grid.hard_forbid_bits = (~(_img_to_bitmask(dil_h) | hull_grid.allowed_bits)) & grid.full_mask
    hull_grid.soft_forbid_bits = hull_grid.forbid_bits & (~hull_grid.hard_forbid_bits)

    outer_shapes = try_parametric_v2(base_mod, hull, [], fg_color, hull_grid, tri_iou=0.98, tri_ov=0.015, tri_hov=0.008)
    if outer_shapes is None or len(outer_shapes) > 3:
        return None

    outer_cov = 0
    for s in outer_shapes:
        outer_cov |= grid.raster_shape(s)
    bay_bits = outer_cov & grid.forbid_bits
    if bay_bits.bit_count() < 15:
        iou, cov, ov, hov = grid.eval_shapes_detailed(outer_shapes)
        if iou >= 0.968 and ov <= 0.02 and hov <= 0.008:
            return outer_shapes
        return None

    bay_img = Image.frombytes("1", (grid.gw, grid.gh), bay_bits.to_bytes((grid.gw * grid.gh) // 8, "big")).convert("L")
    bp = bay_img.load()
    vis = [[False] * grid.gw for _ in range(grid.gh)]
    cutout_shapes: List = []
    for y in range(grid.gh):
        for x in range(grid.gw):
            if bp[x, y] < 128 or vis[y][x]:
                continue
            q = [(x, y)]
            vis[y][x] = True
            blob = []
            while q:
                cx, cy = q.pop()
                blob.append((cx, cy))
                for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                    if 0 <= nx < grid.gw and 0 <= ny < grid.gh and not vis[ny][nx] and bp[nx, ny] >= 128:
                        vis[ny][nx] = True
                        q.append((nx, ny))
            if len(blob) < 10:
                continue
            b_im = Image.new("L", (grid.gw, grid.gh), 0)
            b_px = b_im.load()
            for bx, by in blob:
                b_px[bx, by] = 255
            b_bits = _img_to_bitmask(b_im)
            b_loops = base_mod.trace_binary_mask_contours(blob, grid.gw, grid.gh)
            b_outers = [lp for lp in b_loops if base_mod.polygon_signed_area(lp) > 0]
            if not b_outers:
                continue
            b_outer_fh6 = [
                ((p[0] - grid.fx_to_gx_b) / grid.fx_to_gx_m, (p[1] - grid.fy_to_gy_b) / grid.fy_to_gy_m)
                for p in base_mod.simplify_closed_contour(b_outers[0], eps=1.2, vw_area=2.0)
            ]
            if len(b_outer_fh6) < 3:
                continue
            bay_grid = CompGridV2.__new__(CompGridV2)
            bay_grid.__dict__.update(grid.__dict__)
            bay_grid.target_bits = b_bits
            bay_grid.target_cnt = b_bits.bit_count()
            bay_grid.allowed_bits = grid.forbid_bits
            bay_grid.forbid_bits = grid.target_bits
            t_img = Image.frombytes("1", (grid.gw, grid.gh), grid.target_bits.to_bytes((grid.gw * grid.gh) // 8, "big")).convert("L")
            bay_grid.hard_forbid_bits = _img_to_bitmask(t_img.filter(ImageFilter.MinFilter(3)))
            bay_grid.soft_forbid_bits = bay_grid.forbid_bits & (~bay_grid.hard_forbid_bits)

            cut_sh = try_parametric_v2(base_mod, b_outer_fh6, [], parent_color, bay_grid, tri_iou=0.97, tri_ov=0.015, tri_hov=0.008)
            if cut_sh is None:
                cut_sh = base_mod.decompose_simple_polygon(b_outer_fh6, parent_color, 1.0, use_extended_shapes=False)
            cutout_shapes.extend(cut_sh)

    total_shapes = outer_shapes + cutout_shapes
    if len(total_shapes) >= len(tri_shapes):
        return None

    cut_cov = 0
    for cs_ in cutout_shapes:
        cut_cov |= grid.raster_shape(cs_)
    final_fg = outer_cov & (~cut_cov)
    hit = (final_fg & grid.target_bits).bit_count()
    ov = (final_fg & grid.forbid_bits).bit_count()
    hov = (final_fg & grid.hard_forbid_bits).bit_count()
    iou = hit / max(1, grid.target_cnt + ov)
    if iou >= 0.966 and (hit / grid.target_cnt) >= 0.972 and (ov / grid.target_cnt) <= 0.022 and (hov / grid.target_cnt) <= 0.009:
        return total_shapes
    return None


# ---------------------------------------------------------------------------
# Candidate Generators: Straight Bars + Hole Curves + Open Concave-Bay Curves!
# ---------------------------------------------------------------------------
def _propose_bars(base_mod, outer_ref: Sequence[Point], holes_ref: Sequence[Sequence[Point]], color: RGBA, skew: float) -> List:
    all_contours = [outer_ref] + list(holes_ref)
    cands = []
    xs = [p[0] for p in outer_ref]
    ys = [p[1] for p in outer_ref]
    diag = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    if diag < 4.0:
        return []
    min_edge_len = max(4.0, diag * 0.05)
    seen_bars: List[Tuple[float, float, float, float, float]] = []

    for cont in all_contours:
        n = len(cont)
        for i in range(n):
            a, b = cont[i], cont[(i + 1) % n]
            dx, dy = b[0] - a[0], b[1] - a[1]
            ln = math.hypot(dx, dy)
            if ln < min_edge_len:
                continue
            tx, ty = dx / ln, dy / ln
            nx, ny = -ty, tx
            mid = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
            if not base_mod._point_in_component((mid[0] + nx * 1.2, mid[1] + ny * 1.2), outer_ref, holes_ref):
                nx, ny = -nx, -ny
                if not base_mod._point_in_component((mid[0] + nx * 1.2, mid[1] + ny * 1.2), outer_ref, holes_ref):
                    continue
            widths = []
            max_probe = diag * 0.85
            step = max(1.0, diag / 85.0)
            for frac in (0.25, 0.5, 0.75):
                px, py = a[0] + dx * frac, a[1] + dy * frac
                d = step
                while d <= max_probe and base_mod._point_in_component((px + nx * d, py + ny * d), outer_ref, holes_ref):
                    d += step
                widths.append(d - step * 0.5)
            w_bar = min(widths)
            if w_bar < 1.8:
                continue
            cx0, cy0 = mid[0] + nx * (w_bar * 0.5), mid[1] + ny * (w_bar * 0.5)

            def extend_dir(dir_sign: float) -> float:
                dist = ln * 0.5
                extra = 0.0
                while dist + extra < diag:
                    qx = cx0 + tx * dir_sign * (dist + extra + step)
                    qy = cy0 + ty * dir_sign * (dist + extra + step)
                    if all(base_mod._point_in_component((qx + nx * w_bar * wf, qy + ny * w_bar * wf), outer_ref, holes_ref) for wf in (-0.38, 0.0, 0.38)):
                        extra += step
                    else:
                        break
                return extra

            ext_pos, ext_neg = extend_dir(1.0), extend_dir(-1.0)
            full_len = ln + ext_pos + ext_neg
            shift_t = 0.5 * (ext_pos - ext_neg)
            cx, cy = cx0 + tx * shift_t, cy0 + ty * shift_t
            rot_fh6 = (-math.degrees(math.atan2(ty, tx))) % 360.0

            if any(
                math.hypot(cx - bx, cy - by) < max(3.0, 0.15 * w_bar)
                and abs(full_len - bl) < 0.18 * full_len
                and abs(w_bar - bw_) < 0.2 * w_bar
                for bx, by, bl, bw_, _ in seen_bars
            ):
                continue
            seen_bars.append((cx, cy, full_len, w_bar, rot_fh6))
            cands.append(base_mod.FH6Shape(101, cx, -cy, full_len / 128.0, w_bar / 128.0, rot_fh6, 0.0, color))
            if abs(skew) > 0.05 and abs(ty) < 0.15:
                cands.append(base_mod.FH6Shape(101, cx, -cy, full_len / 128.0, w_bar / 128.0, 0.0, skew, color))
    return cands


def _emit_ring_arc_family(base_mod, cands: List, fcx: float, fcy: float, orx: float, ory: float, hrx: float, hry: float, sk: float, color: RGBA) -> None:
    """Emit Ring (112), Thin Ring (2201), C-Arc (132), Half-Ring (119), 90-Band (129), AND Community Arcs (2202, 2203, 2215, 2232)!"""
    cands.append(base_mod.FH6Shape(112, fcx, -fcy, orx / 64.0, ory / 64.0, 0.0, sk, color))
    cands.append(base_mod.FH6Shape(112, fcx, -fcy, (hrx / 0.785) / 64.0, (hry / 0.785) / 64.0, 0.0, sk, color))
    if 2201 in V4_SPECS:
        # Thin Ring 2201 (alpha 108x108 -> half=54)
        cands.append(base_mod.FH6Shape(2201, fcx, -fcy, orx / 54.0, ory / 54.0, 0.0, sk, color))
    if 2232 in V4_SPECS:
        # Open C-Ring 2232 (alpha 124x126 -> half=62) in 4 orientations!
        for r_c in (0.0, 90.0, 180.0, 270.0):
            cands.append(base_mod.FH6Shape(2232, fcx, -fcy, orx / 62.0, ory / 63.0, r_c, sk, color))
    for sx_r, sy_r in ((orx / 64.0, ory / 64.0), ((hrx / 0.80) / 64.0, (hry / 0.80) / 64.0)):
        cands.append(base_mod.FH6Shape(132, fcx - 32.0 * sx_r, -fcy, sx_r, sy_r, 0.0, sk, color))
        cands.append(base_mod.FH6Shape(132, fcx + 32.0 * sx_r, -fcy, sx_r, sy_r, 180.0, sk, color))
        cands.append(base_mod.FH6Shape(119, fcx, -(fcy + 32.0 * sy_r), sx_r, sy_r, 0.0, sk, color))
        cands.append(base_mod.FH6Shape(119, fcx, -(fcy - 32.0 * sy_r), sx_r, sy_r, 180.0, sk, color))
    # Community Dome Arc (2202, 108x54, arches UP at rot=0) & Thin 180-Arc (2215, 124x46, arches UP at rot=0)!
    if 2202 in V4_SPECS:
        sx2, sy2 = orx / 54.0, ory / 54.0
        cands.append(base_mod.FH6Shape(2202, fcx, -(fcy - 27.0 * sy2), sx2, sy2, 0.0, sk, color))
        cands.append(base_mod.FH6Shape(2202, fcx, -(fcy + 27.0 * sy2), sx2, sy2, 180.0, sk, color))
        cands.append(base_mod.FH6Shape(2202, fcx - 27.0 * sx2, -fcy, sy2, sx2, 90.0, 0.0, color))
        cands.append(base_mod.FH6Shape(2202, fcx + 27.0 * sx2, -fcy, sy2, sx2, 270.0, 0.0, color))
    if 2215 in V4_SPECS:
        sx5, sy5 = orx / 62.0, ory / 46.0
        cands.append(base_mod.FH6Shape(2215, fcx, -(fcy - 23.0 * sy5), sx5, sy5, 0.0, sk, color))
        cands.append(base_mod.FH6Shape(2215, fcx, -(fcy + 23.0 * sy5), sx5, sy5, 180.0, sk, color))
    for rot_q, sx_s, sy_s, swap in (
        (0.0, +0.5, +0.5, False),
        (90.0, +0.5, -0.5, True),
        (180.0, -0.5, -0.5, False),
        (270.0, -0.5, +0.5, True),
    ):
        sc_x = (ory if swap else orx) / 128.0
        sc_y = (orx if swap else ory) / 128.0
        cands.append(base_mod.FH6Shape(129, fcx + sx_s * orx, -(fcy + sy_s * ory), sc_x, sc_y, rot_q, 0.0, color))
        if 2203 in V4_SPECS:
            # Thin 90-Arc 2203 (54x54, top-left quadrant at rot=0!)
            cands.append(base_mod.FH6Shape(2203, fcx + sx_s * orx, -(fcy + sy_s * ory), sc_x * (128.0 / 54.0), sc_y * (128.0 / 54.0), (rot_q + 180.0) % 360.0, 0.0, color))


def _propose_open_concave_bay_curves(
    base_mod, outer_fh6: Sequence[Point], holes_fh6: Sequence[Sequence[Point]], color: RGBA, sk: float, cy_ref: float
) -> List:
    """
    Detect OPEN curved bays (reflex chains on C, G, S, U, e, m, r, n, J, smiley mouth!)
    and propose exact anisotropic C-Arc (132), Half-Ring (119), Quarter-Ring Band (129), & Ring (112)!
    """
    pts = _unshear_pts(outer_fh6, sk, cy_ref) if abs(sk) > 1e-4 else list(outer_fh6)
    n = len(pts)
    if n < 7:
        return []
    is_ref = [base_mod._cross(pts[(i - 1) % n], pts[i], pts[(i + 1) % n]) < -1e-2 for i in range(n)]
    if not any(is_ref):
        return []

    # Extract contiguous reflex runs (handling wrap-around)
    runs: List[List[int]] = []
    start_0 = 0
    while start_0 < n and is_ref[start_0]:
        start_0 += 1
    if start_0 == n:
        return []
    cur: List[int] = []
    for k in range(n):
        idx = (start_0 + k) % n
        if is_ref[idx]:
            cur.append(idx)
        else:
            if len(cur) >= 3:
                runs.append(cur)
            cur = []
    if len(cur) >= 3:
        runs.append(cur)

    cands = []
    for run in runs:
        # Include 1 flanking vertex on each end for better arc fit
        seg_idxs = [(run[0] - 1) % n] + run + [(run[-1] + 1) % n]
        seg = [pts[i] for i in seg_idxs]
        # Try whole run AND sub-windows of 5..8 vertices (for compound S-curves!)
        windows = [seg]
        if len(seg) > 8:
            for s0 in range(0, len(seg) - 5, 3):
                windows.append(seg[s0 : s0 + 6])
        for wseg in windows:
            fit = _kasa_circle_fit(wseg)
            if fit is None:
                continue
            cx, cy, r_in, err = fit
            if err > 0.14 or r_in < 3.0:
                continue
            # Probe outward from (cx, cy) along midpoint of wseg to measure exact stroke wall!
            mid_p = wseg[len(wseg) // 2]
            ang_m = math.atan2(mid_p[1] - cy, mid_p[0] - cx)
            step = max(1.0, r_in / 14.0)
            walls = []
            for da in (-0.45, 0.0, 0.45):
                ca, sa = math.cos(ang_m + da), math.sin(ang_m + da)
                d = step
                last_in = 0.0
                while d <= r_in * 2.2:
                    px_u, py_u = cx + (r_in + d) * ca, cy + (r_in + d) * sa
                    px_f = px_u - sk * (py_u - cy_ref) if abs(sk) > 1e-4 else px_u
                    if base_mod._point_in_component((px_f, py_u), outer_fh6, holes_fh6):
                        last_in = d
                    elif last_in > 0:
                        break
                    d += step
                if last_in > 1.0:
                    walls.append(last_in)
            if not walls:
                continue
            wall = sorted(walls)[len(walls) // 2]
            r_out = r_in + wall
            fcx = cx - sk * (cy - cy_ref) if abs(sk) > 1e-4 else cx
            _emit_ring_arc_family(base_mod, cands, fcx, cy, r_out, r_out, r_in, r_in, sk, color)
            # Also emit midpoint-oriented C-Arc (132), Half-Ring (119), 90-Band (129), Thick Crescent (139)!
            mid_deg = math.degrees(ang_m)
            for rr in (r_out, r_in / 0.80):
                sc_r = rr / 64.0
                rot132 = (-(mid_deg - 180.0)) % 360.0
                cands.append(base_mod.FH6Shape(132, fcx + 32.0 * sc_r * math.cos(ang_m), -(cy + 32.0 * sc_r * math.sin(ang_m)), sc_r, sc_r, rot132, sk, color))
                rot119 = (-(mid_deg - 90.0)) % 360.0
                cands.append(base_mod.FH6Shape(119, fcx + 32.0 * sc_r * math.cos(ang_m), -(cy + 32.0 * sc_r * math.sin(ang_m)), sc_r, sc_r, rot119, sk, color))
                cands.append(base_mod.FH6Shape(139, fcx + 28.0 * sc_r * math.cos(ang_m), -(cy + 28.0 * sc_r * math.sin(ang_m)), sc_r, sc_r, rot132, sk, color))
            rot129 = (-(mid_deg - 45.0)) % 360.0
            sc129 = r_out / 128.0
            cands.append(base_mod.FH6Shape(129, fcx + 64.0 * math.sqrt(2.0) * sc129 * math.cos(ang_m), -(cy + 64.0 * math.sqrt(2.0) * sc129 * math.sin(ang_m)), sc129, sc129, rot129, 0.0, color))
    return cands


def _propose_outer_arcs(
    base_mod, outer_fh6: Sequence[Point], holes_fh6: Sequence[Sequence[Point]], color: RGBA, sk: float, cy_ref: float
) -> List:
    pts = _unshear_pts(outer_fh6, sk, cy_ref) if abs(sk) > 1e-4 else list(outer_fh6)
    n = len(pts)
    if n < 5:
        return []
    cands = []
    seen: List[Tuple[float, float, float]] = []
    for ws in (5, 8, 12):
        if ws > n:
            continue
        stride = max(2, ws // 3)
        for start in range(0, n, stride):
            seg = [pts[(start + k) % n] for k in range(ws)]
            fit = _kasa_circle_fit(seg)
            if fit is None:
                continue
            cx, cy, r, err = fit
            if err > 0.095 or r < 4.0:
                continue
            angs = [math.atan2(p[1] - cy, p[0] - cx) for p in seg]
            uangs = [angs[0]]
            for a in angs[1:]:
                da = a - uangs[-1]
                while da > math.pi: da -= 2 * math.pi
                while da < -math.pi: da += 2 * math.pi
                uangs.append(uangs[-1] + da)
            span_deg = abs(uangs[-1] - uangs[0]) * 180.0 / math.pi
            if span_deg < 52.0:
                continue
            if any(math.hypot(cx - sx, cy - sy) < max(3.0, 0.14 * r) and abs(r - sr) < max(2.0, 0.14 * r) for sx, sy, sr in seen):
                continue
            seen.append((cx, cy, r))
            mid_ang = 0.5 * (uangs[0] + uangs[-1])
            mid_deg = math.degrees(mid_ang)
            fcx = cx - sk * (cy - cy_ref) if abs(sk) > 1e-4 else cx
            sc_r = r / 64.0
            center_in = base_mod._point_in_component((fcx, cy), outer_fh6, holes_fh6)
            if center_in:
                cands.append(base_mod.FH6Shape(102, fcx, -cy, sc_r, sc_r, 0.0, sk, color))
                rot109 = (-(mid_deg - 90.0)) % 360.0
                cands.append(base_mod.FH6Shape(109, fcx + 32.0 * sc_r * math.cos(mid_ang), -(cy + 32.0 * sc_r * math.sin(mid_ang)), sc_r, sc_r, rot109, sk, color))
                rot130 = (-(mid_deg - 45.0)) % 360.0
                sc130 = r / 128.0
                cands.append(base_mod.FH6Shape(130, fcx + 64.0 * math.sqrt(2.0) * sc130 * math.cos(mid_ang), -(cy + 64.0 * math.sqrt(2.0) * sc130 * math.sin(mid_ang)), sc130, sc130, rot130, 0.0, color))
            else:
                rot132 = (-(mid_deg - 180.0)) % 360.0
                cands.append(base_mod.FH6Shape(132, fcx + 32.0 * sc_r * math.cos(mid_ang), -(cy + 32.0 * sc_r * math.sin(mid_ang)), sc_r, sc_r, rot132, sk, color))
                rot119 = (-(mid_deg - 90.0)) % 360.0
                cands.append(base_mod.FH6Shape(119, fcx + 32.0 * sc_r * math.cos(mid_ang), -(cy + 32.0 * sc_r * math.sin(mid_ang)), sc_r, sc_r, rot119, sk, color))
                rot129 = (-(mid_deg - 45.0)) % 360.0
                sc129 = r / 128.0
                cands.append(base_mod.FH6Shape(129, fcx + 64.0 * math.sqrt(2.0) * sc129 * math.cos(mid_ang), -(cy + 64.0 * math.sqrt(2.0) * sc129 * math.sin(mid_ang)), sc129, sc129, rot129, 0.0, color))
    return cands


def try_curve_bar_cover_v2(
    base_mod,
    outer_fh6: List[Point],
    holes_fh6: List[List[Point]],
    color: RGBA,
    grid: CompGridV2,
    tri_shapes: List,
    tri_iou: float,
    tri_cov: float,
    tri_ov: float,
    tri_hov: float,
    max_skew: float = 1.0,
) -> Optional[List]:
    budget = len(tri_shapes) - 1
    if budget < 2 or grid.target_cnt < 35:
        return None

    ys = [p[1] for p in outer_fh6]
    cy_ref = sum(ys) / len(ys)
    skew_est = estimate_dominant_skew([outer_fh6] + list(holes_fh6))
    sk_list = [0.0, skew_est] if abs(skew_est) > 0.04 else [0.0]

    pool: List = []
    pool.extend(_propose_bars(base_mod, outer_fh6, holes_fh6, color, skew_est))
    for sk in sk_list:
        # Hole-centered elliptical curves
        for hl in holes_fh6:
            hu = _unshear_pts(hl, sk, cy_ref) if abs(sk) > 1e-4 else hl
            el = fit_ellipse_robust(base_mod, hu, max_rel_tol=0.22)
            if el is None:
                hxs = [p[0] for p in hu]; hys = [p[1] for p in hu]
                hcx, hcy = 0.5 * (min(hxs) + max(hxs)), 0.5 * (min(hys) + max(hys))
                hrx, hry = 0.5 * (max(hxs) - min(hxs)), 0.5 * (max(hys) - min(hys))
            else:
                hcx, hcy, hrx, hry, _ = el
            if hrx < 2.0 or hry < 2.0:
                continue
            fcx = hcx - sk * (hcy - cy_ref) if abs(sk) > 1e-4 else hcx
            walls = []
            for dx, dy, r0 in ((1, 0, hrx), (-1, 0, hrx), (0, 1, hry), (0, -1, hry)):
                step = max(1.0, max(hrx, hry) / 14.0)
                d = step
                last_in = 0.0
                while d <= max(hrx, hry) * 2.2:
                    px_u, py_u = hcx + dx * (r0 + d), hcy + dy * (r0 + d)
                    px_f = px_u - sk * (py_u - cy_ref) if abs(sk) > 1e-4 else px_u
                    if base_mod._point_in_component((px_f, py_u), outer_fh6, holes_fh6):
                        last_in = d
                    elif last_in > 0:
                        break
                    d += step
                if last_in > 1.0:
                    walls.append(last_in)
            if walls:
                wall = sorted(walls)[len(walls) // 2]
                _emit_ring_arc_family(base_mod, pool, fcx, hcy, hrx + wall, hry + wall, hrx, hry, sk, color)

        # Open concave-bay curves (C, G, S, U, e, m, r, n, J, smiley mouth!)
        pool.extend(_propose_open_concave_bay_curves(base_mod, outer_fh6, holes_fh6, color, sk, cy_ref))
        # Outer convex arc curves
        pool.extend(_propose_outer_arcs(base_mod, outer_fh6, holes_fh6, color, sk, cy_ref))

    # Largest baseline triangles/quads for crisp corners/serifs
    tri_sorted = sorted(tri_shapes, key=lambda s: abs(s.sx * s.sy), reverse=True)
    pool.extend(tri_sorted[: min(16, len(tri_sorted))])

    if not pool:
        return None

    cand_items: List[Tuple[object, int]] = []
    min_init_gain = max(5, int(grid.target_cnt * 0.015))
    for sh in pool:
        bits = grid.raster_shape(sh)
        g0 = (bits & grid.target_bits).bit_count()
        if g0 < min_init_gain:
            continue
        hov0 = (bits & grid.hard_forbid_bits).bit_count()
        if hov0 > max(14, int(g0 * 0.42)):
            continue
        cand_items.append((sh, bits))

    if not cand_items:
        return None

    # Tight, crisp quality goals (hov >= 2px outside is strict; ov allows 1px smooth-curve perimeter rounding!)
    iou_goal = min(0.958, max(0.938, tri_iou - 0.014))
    cov_goal = min(0.966, max(0.948, tri_cov - 0.014))
    ov_goal = max(0.052, tri_ov + 0.028) if grid.gscale >= 0.25 else max(0.022, tri_ov + 0.010)
    hov_goal = max(0.010, tri_hov + 0.006)

    chosen: List = []
    covered = 0
    remaining = grid.target_bits
    min_step_gain = max(4, int(grid.target_cnt * 0.007))

    for _step in range(budget):
        if remaining.bit_count() == 0:
            break
        best_idx = -1
        best_sc = 0.0
        second_idx = -1
        second_sc = 0.0
        inv_cov = ~covered

        for idx, (sh, bits) in enumerate(cand_items):
            g = (bits & remaining).bit_count()
            if g < min_step_gain:
                continue
            nb = bits & inv_cov
            hov = (nb & grid.hard_forbid_bits).bit_count()
            if hov > max(7, int(g * 0.30)):
                continue
            sov = (nb & grid.soft_forbid_bits).bit_count()
            bonus = 1.08 if sh.word not in (103, 104) else 1.0
            sc = (g - 2.4 * sov - 10.5 * hov) * bonus
            if sc > best_sc:
                second_sc, second_idx = best_sc, best_idx
                best_sc, best_idx = sc, idx
            elif sc > second_sc:
                second_sc, second_idx = sc, idx

        if best_idx == -1:
            break

        win_sh = None
        win_bits = 0
        win_sc = -1e9
        for ci in ([best_idx, second_idx] if second_idx != -1 else [best_idx]):
            sh0 = cand_items[ci][0]
            p_sh, p_bits, p_sc = polish_shape_v2(
                base_mod, sh0, grid, remaining, covered,
                allow_skew=(abs(skew_est) > 0.03 or sh0.word in (101, 102, 103, 104, 112, 119, 132, 2201, 2202, 2215)),
                steps=2,
            )
            g_p = (p_bits & remaining).bit_count()
            hov_p = ((p_bits & inv_cov) & grid.hard_forbid_bits).bit_count()
            hov_lim = 0.17 if (p_sh.word in (112, 119, 129, 132, 136, 139) or p_sh.word >= 2100) else 0.12
            if g_p >= min_step_gain and hov_p <= max(5, int(g_p * hov_lim)) and p_sc > win_sc:
                win_sc = p_sc
                win_sh = p_sh
                win_bits = p_bits

        if win_sh is None:
            break

        chosen.append(win_sh)
        covered |= win_bits
        remaining = grid.target_bits & ~covered

        hit = (covered & grid.target_bits).bit_count()
        ov = (covered & grid.forbid_bits).bit_count()
        hov = (covered & grid.hard_forbid_bits).bit_count()
        iou = hit / max(1, grid.target_cnt + ov)
        if iou >= iou_goal and (hit / grid.target_cnt) >= cov_goal and (ov / grid.target_cnt) <= ov_goal and (hov / grid.target_cnt) <= hov_goal:
            if len(chosen) >= 3:
                kept = list(chosen)
                i_k = 0
                while i_k < len(kept):
                    sub = kept[:i_k] + kept[i_k + 1 :]
                    s_iou, s_cov, s_ov, s_hov = grid.eval_shapes_detailed(sub)
                    if s_iou >= iou_goal and s_cov >= cov_goal and s_ov <= ov_goal and s_hov <= hov_goal:
                        kept = sub
                    else:
                        i_k += 1
                chosen = kept
            if len(chosen) < len(tri_shapes):
                return chosen
            return None

    # Cycle 2: Blob-Driven All-56 Shape Fit on Remaining Uncovered Blobs (catches curved swooshes, J-arcs, crescents, lenses, bananas!)
    hit = (covered & grid.target_bits).bit_count()
    if chosen and 0.62 <= (hit / grid.target_cnt) < cov_goal and len(chosen) < budget:
        rem_img = Image.frombytes("1", (grid.gw, grid.gh), remaining.to_bytes((grid.gw * grid.gh) // 8, "big")).convert("L")
        rp = rem_img.load()
        rvis = [[False] * grid.gw for _ in range(grid.gh)]
        rem_blobs = []
        for ry in range(grid.gh):
            for rx in range(grid.gw):
                if rp[rx, ry] >= 128 and not rvis[ry][rx]:
                    q = [(rx, ry)]
                    rvis[ry][rx] = True
                    pts_b = []
                    while q:
                        qx, qy = q.pop()
                        pts_b.append((qx, qy))
                        for nx, ny in ((qx - 1, qy), (qx + 1, qy), (qx, qy - 1), (qx, qy + 1)):
                            if 0 <= nx < grid.gw and 0 <= ny < grid.gh and not rvis[ny][nx] and rp[nx, ny] >= 128:
                                rvis[ny][nx] = True
                                q.append((nx, ny))
                    if len(pts_b) >= min_step_gain:
                        rem_blobs.append(pts_b)
        rem_blobs.sort(key=len, reverse=True)
        blob_shape_pool = [w for w in (101, 102, 109, 119, 120, 122, 127, 128, 129, 130, 132, 136, 138, 139, 2112, 2117, 2119, 2135, 2202, 2203, 2214, 2215, 2222, 2231) if w in V4_SPECS]
        for blob in rem_blobs[: max(0, min(4, budget - len(chosen)))]:
            bxs = [p[0] for p in blob]; bys = [p[1] for p in blob]
            mx_g = sum(bxs) / len(bxs); my_g = sum(bys) / len(bys)
            sxx = sum((x - mx_g) ** 2 for x in bxs)
            syy = sum((y - my_g) ** 2 for y in bys)
            sxy = sum((x - mx_g) * (y - my_g) for x, y in zip(bxs, bys))
            ang_rad = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
            ca, sa = math.cos(ang_rad), math.sin(ang_rad)
            us = [(x - mx_g) * ca + (y - my_g) * sa for x, y in blob]
            vs = [-(x - mx_g) * sa + (y - my_g) * ca for x, y in blob]
            bw_g = max(2.0, max(us) - min(us))
            bh_g = max(2.0, max(vs) - min(vs))
            cu_g, cv_g = 0.5 * (min(us) + max(us)), 0.5 * (min(vs) + max(vs))
            cx_g = mx_g + cu_g * ca - cv_g * sa
            cy_g = my_g + cu_g * sa + cv_g * ca
            cx_f = (cx_g - grid.fx_to_gx_b) / grid.fx_to_gx_m
            cy_f = (cy_g - grid.fy_to_gy_b) / grid.fy_to_gy_m
            bw_f = bw_g / grid.fx_to_gx_m
            bh_f = bh_g / grid.fy_to_gy_m
            b_fill = len(blob) / max(1.0, bw_g * bh_g)
            ang_deg = math.degrees(ang_rad)

            best_bsh = None
            best_bbits = 0
            best_bsc = 0.0
            inv_cov = ~covered
            for w in blob_shape_pool:
                sp = V4_SPECS[w]
                if abs(b_fill - sp["fill_ratio"]) > 0.28:
                    continue
                for rot_off in (0.0, 90.0, 180.0, 270.0):
                    rf = (-(ang_deg + rot_off)) % 360.0
                    swap = rot_off in (90.0, 270.0)
                    sx_f = (bh_f if swap else bw_f) / max(8.0, sp["alpha_w"])
                    sy_f = (bw_f if swap else bh_f) / max(8.0, sp["alpha_h"])
                    if sx_f < 0.005 or sy_f < 0.005:
                        continue
                    cand_b = base_mod.FH6Shape(w, cx_f, -cy_f, sx_f, sy_f, rf, 0.0, color)
                    cbits = grid.raster_shape(cand_b)
                    g_b = (cbits & remaining).bit_count()
                    if g_b < min_step_gain:
                        continue
                    nb = cbits & inv_cov
                    hov_b = (nb & grid.hard_forbid_bits).bit_count()
                    if hov_b > max(5, int(g_b * 0.22)):
                        continue
                    sov_b = (nb & grid.soft_forbid_bits).bit_count()
                    sc_b = g_b - 2.4 * sov_b - 10.5 * hov_b
                    if sc_b > best_bsc:
                        best_bsc, best_bsh, best_bbits = sc_b, cand_b, cbits
            if best_bsh is not None:
                p_bsh, p_bbits, _ = polish_shape_v2(base_mod, best_bsh, grid, remaining, covered, allow_skew=True, steps=2)
                g_p = (p_bbits & remaining).bit_count()
                hov_p = ((p_bbits & inv_cov) & grid.hard_forbid_bits).bit_count()
                if g_p >= min_step_gain and hov_p <= max(5, int(g_p * 0.16)):
                    chosen.append(p_bsh)
                    covered |= p_bbits
                    remaining = grid.target_bits & ~covered
                    hit = (covered & grid.target_bits).bit_count()
                    ov = (covered & grid.forbid_bits).bit_count()
                    hov = (covered & grid.hard_forbid_bits).bit_count()
                    iou = hit / max(1, grid.target_cnt + ov)
                    if iou >= iou_goal and (hit / grid.target_cnt) >= cov_goal and (ov / grid.target_cnt) <= ov_goal and (hov / grid.target_cnt) <= hov_goal:
                        if len(chosen) < len(tri_shapes):
                            return chosen
                        return None

    # Residual triangle patch if >= 85% covered
    hit = (covered & grid.target_bits).bit_count()
    if chosen and (hit / grid.target_cnt) >= 0.85 and len(chosen) < budget:
        for _patch in range(budget - len(chosen)):
            best_t = None
            best_tb = 0
            best_tg = 0
            inv_cov = ~covered
            for tsh in tri_shapes:
                tb = grid.raster_shape(tsh)
                tg = (tb & remaining).bit_count()
                thov = ((tb & inv_cov) & grid.hard_forbid_bits).bit_count()
                if tg > best_tg and thov <= max(4, int(tg * 0.14)):
                    best_tg = tg
                    best_t = tsh
                    best_tb = tb
            if best_t is None or best_tg < min_step_gain:
                break
            chosen.append(best_t)
            covered |= best_tb
            remaining = grid.target_bits & ~covered
            hit = (covered & grid.target_bits).bit_count()
            ov = (covered & grid.forbid_bits).bit_count()
            hov = (covered & grid.hard_forbid_bits).bit_count()
            iou = hit / max(1, grid.target_cnt + ov)
            if iou >= iou_goal and (hit / grid.target_cnt) >= cov_goal and (ov / grid.target_cnt) <= ov_goal and (hov / grid.target_cnt) <= hov_goal:
                if len(chosen) < len(tri_shapes):
                    return chosen
                return None

    return None


# ---------------------------------------------------------------------------
# Painter's-Order Hidden-Boundary Relaxation + Trapezoid-Aware Triangle Merging
# ---------------------------------------------------------------------------
def simplify_hidden_polygon(
    base_mod, poly_px: Sequence[Point], eps: float, vw_area: float, comp_set: set, later_set: set
) -> List[Point]:
    simp = base_mod.simplify_closed_contour(poly_px, eps=eps, vw_area=vw_area)
    if not later_set or len(simp) <= 4:
        return simp

    allowed_set = comp_set | later_set

    def is_hidden_pt(p: Point) -> bool:
        ix, iy = int(round(p[0])), int(round(p[1]))
        touches_later = False
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                q = (ix + dx, iy + dy)
                if q not in allowed_set:
                    return False
                if q in later_set:
                    touches_later = True
        return touches_later

    def seg_stays_in_allowed(a: Point, b: Point) -> bool:
        ln = math.hypot(b[0] - a[0], b[1] - a[1])
        steps = max(2, int(math.ceil(ln / 2.0)))
        for k in range(1, steps):
            t = k / steps
            if (int(round(a[0] + (b[0] - a[0]) * t)), int(round(a[1] + (b[1] - a[1]) * t))) not in allowed_set:
                return False
        return True

    def tri_inside_allowed(a: Point, b: Point, c: Point) -> bool:
        cx = (a[0] + b[0] + c[0]) / 3.0
        cy = (a[1] + b[1] + c[1]) / 3.0
        for q in ((cx, cy), ((a[0] + c[0]) * 0.5, (a[1] + c[1]) * 0.5)):
            if (int(round(q[0])), int(round(q[1]))) not in allowed_set:
                return False
        return seg_stays_in_allowed(a, c)

    out = list(simp)
    changed = True
    max_passes = 8
    while changed and len(out) > 4 and max_passes > 0:
        changed = False
        max_passes -= 1
        i = 0
        while i < len(out) and len(out) > 4:
            a, b, c = out[(i - 1) % len(out)], out[i], out[(i + 1) % len(out)]
            if is_hidden_pt(b) and tri_inside_allowed(a, b, c):
                cr = base_mod._cross(a, b, c)
                if cr <= 0.0 or base_mod._point_seg_dist(b, a, c) <= eps * 1.8:
                    out.pop(i)
                    changed = True
                    continue
            i += 1
    return out


def merge_triangles_v4(
    base_mod,
    tris: List[Tuple[Point, Point, Point]],
    color: RGBA,
    para_tol: float,
    max_skew: float = 1.0,
    min_alt: float = 0.55,
    *,
    outer_ref: Optional[Sequence[Point]] = None,
    holes_ref: Sequence[Sequence[Point]] = (),
    seam_tuck: float = 0.55,
) -> List:
    def qpt(p: Point) -> Tuple[int, int]:
        return (int(round(p[0] * 100)), int(round(p[1] * 100)))

    tris = list(tris)
    if 2 <= len(tris) <= 400:
        for _sweep in range(2):
            flipped_any = False
            edge_map: Dict[Tuple[Tuple[int, int], Tuple[int, int]], List[int]] = {}
            for idx, tri in enumerate(tris):
                for k in range(3):
                    u, v = qpt(tri[k]), qpt(tri[(k + 1) % 3])
                    edge_map.setdefault((u, v) if u < v else (v, u), []).append(idx)
            touched = set()
            for idxs in edge_map.values():
                if len(idxs) != 2:
                    continue
                i, j = idxs
                if i in touched or j in touched:
                    continue
                t1, t2 = tris[i], tris[j]
                q1, q2 = [qpt(p) for p in t1], [qpt(p) for p in t2]
                shared = set(q1) & set(q2)
                if len(shared) != 2:
                    continue
                u_idx = next(k for k in range(3) if q1[k] not in shared)
                opp1, s_a, s_b = t1[u_idx], t1[(u_idx + 1) % 3], t1[(u_idx + 2) % 3]
                opp2 = next(p for p, qp in zip(t2, q2) if qp not in shared)
                quad = [opp1, s_a, opp2, s_b]
                if not base_mod._is_convex_cw(quad, eps=1e-3) or base_mod._is_parallelogram(quad, para_tol):
                    continue
                old_min = min(base_mod._tri_quality(*t1), base_mod._tri_quality(*t2))
                nt1, nt2 = (opp1, s_a, opp2), (opp1, opp2, s_b)
                if min(base_mod._tri_quality(*nt1), base_mod._tri_quality(*nt2)) > old_min * 1.25:
                    tris[i], tris[j] = nt1, nt2
                    touched.add(i); touched.add(j)
                    flipped_any = True
            if not flipped_any:
                break

    edge_map = {}
    for idx, tri in enumerate(tris):
        for k in range(3):
            u, v = qpt(tri[k]), qpt(tri[(k + 1) % 3])
            edge_map.setdefault((u, v) if u < v else (v, u), []).append(idx)

    pairs = []
    for idxs in edge_map.values():
        if len(idxs) != 2:
            continue
        i, j = idxs
        t1, t2 = tris[i], tris[j]
        q1, q2 = [qpt(p) for p in t1], [qpt(p) for p in t2]
        shared = set(q1) & set(q2)
        if len(shared) != 2:
            continue
        u_idx = next(k for k in range(3) if q1[k] not in shared)
        opp1, s_a, s_b = t1[u_idx], t1[(u_idx + 1) % 3], t1[(u_idx + 2) % 3]
        opp2 = next(p for p, qp in zip(t2, q2) if qp not in shared)
        quad = [opp1, s_a, opp2, s_b]
        if not base_mod._is_convex_cw(quad, eps=1e-3):
            continue
        q_fit = base_mod._dilate_quad_seams(quad, outer_ref, holes_ref, inner_d=seam_tuck) if (outer_ref is not None and seam_tuck > 0.0) else quad
        if base_mod._is_parallelogram(quad, para_tol):
            sh = base_mod.make_parallelogram_shape(q_fit[0], q_fit[1], q_fit[2], q_fit[3], color, max_skew=max_skew)
        else:
            sh = make_trapezoid_120_shape(base_mod, q_fit[0], q_fit[1], q_fit[2], q_fit[3], color, max_skew=max_skew)
        if sh is not None:
            pairs.append((abs(base_mod.polygon_signed_area(quad)), i, j, sh))

    pairs.sort(key=lambda item: item[0], reverse=True)
    used = [False] * len(tris)
    shapes = []
    for _area, i, j, sh in pairs:
        if not used[i] and not used[j]:
            used[i] = True; used[j] = True
            shapes.append(sh)

    for idx, tri in enumerate(tris):
        if not used[idx]:
            t_fit = base_mod._dilate_triangle_seams(tri, outer_ref, holes_ref, inner_d=seam_tuck) if (outer_ref is not None and seam_tuck > 0.0) else tri
            shapes.extend(base_mod.make_triangle_shapes(t_fit[0], t_fit[1], t_fit[2], color, max_skew=max_skew, min_alt=min_alt))
    return shapes


# ---------------------------------------------------------------------------
# Full v4 Region Builder & Exact 39-Primitive Preview Renderer
# ---------------------------------------------------------------------------
def build_v4_shapes_from_regions(
    base_mod,
    comp_entries: List[Tuple[object, set, Tuple[int, int, int, int], Optional[RGBA]]],
    palette: List[RGBA],
    work_w: int,
    work_h: int,
    coord_scale: float,
    *,
    cur_eps: float,
    cur_vw: float,
    cur_min_alt: float,
    max_skew: float = 1.0,
    min_region_area: int = 0,
    fast_abort_limit: int = 0,
    drop_trademarks: bool = True,
    use_curve_cover: bool = True,
) -> Optional[List]:
    init_v4_catalog(base_mod)
    half_w, half_h = work_w * 0.5, work_h * 0.5

    def to_fh6_screen(pt: Point) -> Point:
        return ((pt[0] - half_w) * coord_scale, (pt[1] - half_h) * coord_scale)

    def bbox_near(a, b, pad=4):
        return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])

    total_opaque_px = sum(len(c.pixels) for c, _, _, _ in comp_entries)
    color_px_totals = Counter()
    for c, _, _, _ in comp_entries:
        color_px_totals[c.color_idx] += len(c.pixels)

    def is_isolated_trademark(idx_i: int, comp_shapes_len: int, has_hole: bool) -> bool:
        comp, filled, bb, _pcol = comp_entries[idx_i]
        if comp.depth not in (1, 2) or total_opaque_px <= 0:
            return False
        area_frac = len(filled) / float(total_opaque_px)
        bw_i, bh_i = bb[2] - bb[0] + 1, bb[3] - bb[1] + 1
        size_frac = max(bw_i, bh_i) / float(max(work_w, work_h))
        if not (area_frac < 0.0045 and size_frac < 0.075 and (comp_shapes_len >= 5 or (has_hole and comp_shapes_len >= 3))):
            return False
        # Guard B: For depth==2, NEVER drop a rare accent color (like crimson hummingbird eye!)
        if comp.depth == 2 and color_px_totals[comp.color_idx] < 0.03 * total_opaque_px:
            return False
        # Guard A: Never drop a letter belonging to a real small text line!
        cy_i = 0.5 * (bb[1] + bb[3])
        cx_i = 0.5 * (bb[0] + bb[2])
        for j, (c2, _, bb2, _) in enumerate(comp_entries):
            if j == idx_i or c2.depth != comp.depth:
                continue
            bh2 = bb2[3] - bb2[1] + 1
            cy2 = 0.5 * (bb2[1] + bb2[3])
            cx2 = 0.5 * (bb2[0] + bb2[2])
            if 0.45 * bh_i <= bh2 <= 2.2 * bh_i and abs(cy2 - cy_i) <= max(bh_i, bh2) * 1.1:
                if abs(cx2 - cx_i) <= max(bw_i, bh_i) * 8.0:
                    return False
        return True

    para_tol_fh6 = min(1.15, max(0.45, cur_eps * 0.65) * coord_scale)
    all_shapes: List = []

    for idx, (comp, filled, bb, parent_color) in enumerate(comp_entries):
        if len(filled) < min_region_area:
            continue
        color = palette[comp.color_idx]

        later_set = set()
        for j in range(idx + 1, len(comp_entries)):
            if bbox_near(bb, comp_entries[j][2], pad=4):
                for px_pt in comp_entries[j][1]:
                    if bb[0] - 4 <= px_pt[0] <= bb[2] + 4 and bb[1] - 4 <= px_pt[1] <= bb[3] + 4:
                        later_set.add(px_pt)

        loops = base_mod.trace_binary_mask_contours(list(filled), work_w, work_h)
        outer_loops = [lp for lp in loops if base_mod.polygon_signed_area(lp) > 0]
        hole_loops = [lp for lp in loops if base_mod.polygon_signed_area(lp) < 0]

        comp_shapes: List = []
        has_any_hole = False

        for outer in outer_loops:
            raw_holes = [hl for hl in hole_loops if base_mod._point_in_polygon(hl[0], outer)]
            simp_outer_px = simplify_hidden_polygon(base_mod, outer, cur_eps, cur_vw, filled, later_set)
            if len(simp_outer_px) < 3:
                continue
            outer_fh6 = [to_fh6_screen(p) for p in simp_outer_px]

            matched_holes_fh6: List[List[Point]] = []
            for hl in raw_holes:
                if abs(base_mod.polygon_signed_area(hl)) < max(12.0, cur_vw * 1.2):
                    continue
                simp_h = base_mod.simplify_closed_contour(hl, eps=cur_eps, vw_area=cur_vw)
                if len(simp_h) >= 3:
                    matched_holes_fh6.append([to_fh6_screen(p) for p in simp_h])
            if matched_holes_fh6:
                has_any_hole = True

            # 1) Baseline v4 triangulation (with Square 101 + Trapezoid 120 merging + interior seam overlap)
            if matched_holes_fh6:
                bridged = base_mod.bridge_holes_into_outer(outer_fh6, matched_holes_fh6)
                tris = base_mod.ear_clip_triangulate(bridged, preserve_bridges=True)
                tri_sh = merge_triangles_v4(
                    base_mod, tris, color, para_tol_fh6, max_skew=max_skew, min_alt=cur_min_alt,
                    outer_ref=outer_fh6, holes_ref=matched_holes_fh6, seam_tuck=base_mod.SEAM_TUCK_FH6,
                )
            else:
                pieces = base_mod._reflex_partition(outer_fh6, para_tol_fh6)
                is_multi = len(pieces) > 1
                tri_sh = []
                for pc in pieces:
                    pc = base_mod._ensure_cw(base_mod.remove_collinear(pc, eps=1e-4))
                    if len(pc) < 3 or abs(base_mod.polygon_signed_area(pc)) < 1.0:
                        continue
                    if len(pc) == 3:
                        t_f = base_mod._dilate_triangle_seams(tuple(pc), outer_fh6, (), inner_d=base_mod.SEAM_TUCK_FH6) if is_multi else tuple(pc)
                        tri_sh.extend(base_mod.make_triangle_shapes(t_f[0], t_f[1], t_f[2], color, max_skew=max_skew, min_alt=cur_min_alt))
                    elif len(pc) == 4 and base_mod._is_parallelogram(pc, para_tol_fh6):
                        q_f = base_mod._dilate_quad_seams(pc, outer_fh6, (), inner_d=base_mod.SEAM_TUCK_FH6) if is_multi else pc
                        sq = base_mod.make_parallelogram_shape(q_f[0], q_f[1], q_f[2], q_f[3], color, max_skew=max_skew)
                        if sq is not None:
                            tri_sh.append(sq)
                        else:
                            tri_sh.extend(merge_triangles_v4(base_mod, base_mod.ear_clip_triangulate(pc), color, para_tol_fh6, max_skew=max_skew, min_alt=cur_min_alt, outer_ref=outer_fh6, seam_tuck=base_mod.SEAM_TUCK_FH6))
                    elif len(pc) == 4:
                        q_f = base_mod._dilate_quad_seams(pc, outer_fh6, (), inner_d=base_mod.SEAM_TUCK_FH6) if is_multi else pc
                        tr = make_trapezoid_120_shape(base_mod, q_f[0], q_f[1], q_f[2], q_f[3], color, max_skew=max_skew)
                        if tr is not None:
                            tri_sh.append(tr)
                        else:
                            tri_sh.extend(merge_triangles_v4(base_mod, base_mod.ear_clip_triangulate(pc), color, para_tol_fh6, max_skew=max_skew, min_alt=cur_min_alt, outer_ref=outer_fh6, seam_tuck=base_mod.SEAM_TUCK_FH6))
                    else:
                        ts = base_mod.ear_clip_triangulate(pc)
                        tri_sh.extend(merge_triangles_v4(base_mod, ts, color, para_tol_fh6, max_skew=max_skew, min_alt=cur_min_alt, outer_ref=outer_fh6, seam_tuck=base_mod.SEAM_TUCK_FH6 if (is_multi or len(ts) > 1) else 0.0))

            best_loop = tri_sh

            # Only build CompGridV2 & run parametric/curve solvers when component is >= 2 layers!
            if len(best_loop) >= 2:
                if len(outer_loops) == 1:
                    loop_pixels = list(filled)
                else:
                    oxs = [p[0] for p in outer]; oys = [p[1] for p in outer]
                    ox0, ox1, oy0, oy1 = min(oxs), max(oxs), min(oys), max(oys)
                    loop_pixels = [p for p in filled if ox0 - 1 <= p[0] <= ox1 + 1 and oy0 - 1 <= p[1] <= oy1 + 1] or list(filled)

                grid = CompGridV2(loop_pixels, list(later_set), work_w, work_h, coord_scale, max_grid=128)
                tri_iou, tri_cov, tri_ov, tri_hov = grid.eval_shapes_detailed(best_loop)

                # 2) Parametric Exact Builders (Circle, Concentric Rings, Rounded Rect, Frame, D-Shape, All-39)
                param_sh = try_parametric_v2(base_mod, outer_fh6, matched_holes_fh6, color, grid, tri_iou, tri_ov, tri_hov, max_skew=max_skew)
                if param_sh is not None and len(param_sh) < len(best_loop):
                    best_loop = param_sh

                # 3) Opaque Parent-Color Subtractive Overdraw (for depth>=2 concave glyphs — ZERO masks!)
                if parent_color is not None and not matched_holes_fh6 and len(best_loop) >= 8:
                    ov_sh = try_parent_color_overdraw(base_mod, parent_color, color, outer_fh6, grid, best_loop)
                    if ov_sh is not None and len(ov_sh) < len(best_loop):
                        best_loop = ov_sh

                # 4) Deterministic Overlapping Curve + Bar Cover (skip if fast_abort_limit already way exceeded!)
                if use_curve_cover and len(best_loop) >= 4:
                    cov_sh = try_curve_bar_cover_v2(base_mod, outer_fh6, matched_holes_fh6, color, grid, best_loop, tri_iou, tri_cov, tri_ov, tri_hov, max_skew=max_skew)
                    if cov_sh is not None and len(cov_sh) < len(best_loop):
                        best_loop = cov_sh

            comp_shapes.extend(best_loop)

        if drop_trademarks and is_isolated_trademark(idx, len(comp_shapes), has_any_hole):
            continue

        all_shapes.extend(comp_shapes)
        if fast_abort_limit > 0 and len(all_shapes) > int(fast_abort_limit * 1.65):
            return None

    # Cycle 2 Global Pass: Prune completely occluded or sub-pixel redundant shapes!
    if len(all_shapes) >= 15 and (fast_abort_limit == 0 or len(all_shapes) <= int(fast_abort_limit * 1.25)):
        all_shapes = prune_occluded_shapes(base_mod, all_shapes, work_w, work_h, coord_scale)

    return all_shapes


def prune_occluded_shapes(base_mod, shapes: List, work_w: int, work_h: int, coord_scale: float, max_dim_eval: int = 220) -> List:
    """
    Remove any shape that is >= 97% occluded by later-drawn layers (or tiny < 2px sliver on eval grid)
    by scanning BACK-TO-FRONT with a running `occluded_above` bitmask! Fast O(N) single pass!
    """
    if len(shapes) < 12:
        return shapes
    sc = min(1.0, float(max_dim_eval) / max(work_w, work_h))
    ew = max(16, ((int(round(work_w * sc)) + 7) // 8) * 8)
    eh = max(16, int(round(work_h * sc)))
    sx_px = ew / float(work_w)
    sy_px = eh / float(work_h)
    half_w, half_h = work_w * 0.5, work_h * 0.5
    fx_m, fx_b = sx_px / coord_scale, half_w * sx_px
    fy_m, fy_b = sy_px / coord_scale, half_h * sy_px
    sc_p = 64.0 / 130.0

    def raster_eval(s) -> int:
        theta = math.radians(-s.rotation)
        ct, st = math.cos(theta), math.sin(theta)
        a = ct * s.sx * fx_m
        b = (-ct * s.skew - st) * s.sy * fx_m
        tx = s.x * fx_m + fx_b
        c = st * s.sx * fy_m
        d = (-st * s.skew + ct) * s.sy * fy_m
        ty = (-s.y) * fy_m + fy_b
        det = a * d - b * c
        if abs(det) < 1e-10:
            return 0
        inv = 1.0 / det
        ia, ib, ic, id_ = d * inv, -b * inv, -c * inv, a * inv
        itx, ity = -(ia * tx + ib * ty), -(ic * tx + id_ * ty)
        mat = (ia * sc_p, ib * sc_p, (itx + 65.0) * sc_p, ic * sc_p, id_ * sc_p, (ity + 65.0) * sc_p)
        src = V4_PIVOT_IMGS.get(s.word)
        if src is None:
            return 0
        return _img_to_bitmask(src.transform((ew, eh), Image.Transform.AFFINE, mat, resample=Image.Resampling.NEAREST))

    # Walk backwards (top layer down to bottom layer): a shape is redundant if later layers completely cover it!
    occluded_above = 0
    keep_flags = [True] * len(shapes)
    for i in range(len(shapes) - 1, -1, -1):
        s = shapes[i]
        bits = raster_eval(s)
        tot = bits.bit_count()
        if tot == 0:
            # Tiny sub-pixel sliver — only drop if very small area in FH6 coords too!
            if abs(s.sx * s.sy) < 0.0025:
                keep_flags[i] = False
            continue
        vis = (bits & ~occluded_above).bit_count()
        if vis == 0 or (vis <= 1 and tot >= 6 and vis / tot < 0.03):
            keep_flags[i] = False
        else:
            occluded_above |= bits

    return [s for s, k in zip(shapes, keep_flags) if k]


def render_v4_preview(base_mod, shapes: Sequence, work_w: int, work_h: int, coord_scale: float, bg: RGBA = (32, 32, 32, 255)) -> Image.Image:
    init_v4_catalog(base_mod)
    img = Image.new("RGBA", (work_w, work_h), bg)
    draw = ImageDraw.Draw(img, "RGBA")
    half_w, half_h = work_w * 0.5, work_h * 0.5

    def to_px(pt: Point) -> Point:
        return (pt[0] / coord_scale + half_w, pt[1] / coord_scale + half_h)

    sq_loc = [(-64.0, -64.0), (64.0, -64.0), (64.0, 64.0), (-64.0, 64.0)]
    ci_loc = [(math.cos(2 * math.pi * i / 48) * 64.0, math.sin(2 * math.pi * i / 48) * 64.0) for i in range(48)]
    tr_loc = [(0.0, -55.45), (64.0, 55.45), (-64.0, 55.45)]
    rt_loc = [(-63.9, 63.9), (-63.9, -63.9), (63.9, 63.9)]
    trap_loc = [(-32.0, -64.0), (32.0, -64.0), (24.32, 64.0), (-24.32, 64.0)]

    for s in shapes:
        col = bg if s.mask else s.color
        if s.word in (101, 102, 103, 104, 120):
            loc = sq_loc if s.word == 101 else ci_loc if s.word == 102 else tr_loc if s.word == 103 else rt_loc if s.word == 104 else trap_loc
            pts = [to_px(base_mod.transform_fh6_point(lx, ly, s.x, s.y, s.sx, s.sy, s.rotation, s.skew)) for lx, ly in loc]
            draw.polygon(pts, fill=col)
        elif s.word in V4_PIVOT_IMGS:
            corners = [
                to_px(base_mod.transform_fh6_point(lx, ly, s.x, s.y, s.sx, s.sy, s.rotation, s.skew))
                for lx, ly in ((-65.0, -65.0), (65.0, -65.0), (65.0, 65.0), (-65.0, 65.0))
            ]
            x0 = max(0, int(math.floor(min(p[0] for p in corners))) - 2)
            y0 = max(0, int(math.floor(min(p[1] for p in corners))) - 2)
            x1 = min(work_w, int(math.ceil(max(p[0] for p in corners))) + 2)
            y1 = min(work_h, int(math.ceil(max(p[1] for p in corners))) + 2)
            pw, ph = x1 - x0, y1 - y0
            if pw <= 0 or ph <= 0:
                continue
            theta = math.radians(-s.rotation)
            ct, st = math.cos(theta), math.sin(theta)
            a = ct * s.sx / coord_scale
            b = (-ct * s.skew - st) * s.sy / coord_scale
            tx = s.x / coord_scale + half_w - x0
            c = st * s.sx / coord_scale
            d = (-st * s.skew + ct) * s.sy / coord_scale
            ty = (-s.y) / coord_scale + half_h - y0
            det = a * d - b * c
            if abs(det) < 1e-10:
                continue
            inv_det = 1.0 / det
            ia, ib = d * inv_det, -b * inv_det
            ic, id_ = -c * inv_det, a * inv_det
            itx, ity = -(ia * tx + ib * ty), -(ic * tx + id_ * ty)
            sc_p = 64.0 / 130.0
            mat = (ia * sc_p, ib * sc_p, (itx + 65.0) * sc_p, ic * sc_p, id_ * sc_p, (ity + 65.0) * sc_p)
            mask_patch = V4_PIVOT_IMGS[s.word].transform((pw, ph), Image.Transform.AFFINE, mat, resample=Image.Resampling.BILINEAR)
            patch = Image.new("RGBA", (pw, ph), col)
            img.paste(patch, (x0, y0), mask_patch)
        else:
            pts = [to_px(base_mod.transform_fh6_point(lx, ly, s.x, s.y, s.sx, s.sy, s.rotation, s.skew)) for lx, ly in sq_loc]
            draw.polygon(pts, fill=col)

    return img
