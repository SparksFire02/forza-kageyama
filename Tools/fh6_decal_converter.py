#!/usr/bin/env python3
"""
FH6 Multi-Shape Vector Decal Converter (v2 - Layer-Optimized)
=============================================================
Converts flat-color / sponsor logo images (PNG/JPG/WEBP/BMP) into ultra-low-layer
Forza Horizon 6 type-code JSON files using native FH6 geometric primitives:
  - Square (101)         : exact parallelograms / skewed bars
  - Circle (102)         : exact circles / rotated ellipses
  - Triangle (103)       : exact symmetric & wide/obtuse triangles in 1 layer!
  - Right Triangle (104) : exact acute/right/scalene triangles in 1 layer!

Includes:
  - AA-fringe halo suppression (removes 1-2px multi-color edge slivers)
  - Reflex-corner stroke partitioning + Delaunay edge-flipping + parallelogram merging
  - Visvalingam-Whyatt area simplification + binary-search layer budget fitting
  - Built-in Small (<=120), Medium (<=350), and Large (<=1000) presets
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFilter

try:
    import fh6_v4_engine as _v4_engine
except ImportError:
    _v4_dir = str(Path(__file__).resolve().parent)
    if _v4_dir not in sys.path:
        sys.path.insert(0, _v4_dir)
    import fh6_v4_engine as _v4_engine

# ---------------------------------------------------------------------------
# Verified Forza Horizon 6 Native Primitive Constants
# Calibrated against FH6 Paint Studio's measured in-game opaque alpha extents
# ---------------------------------------------------------------------------
TYPECODE_BASE = 0x100000  # 1048576

PRIM_SQUARE = 101                  # Primitives/1   128.0 x 128.0
PRIM_CIRCLE = 102                  # Primitives/2   128.0 x 128.0
PRIM_TRIANGLE = 103                # Primitives/3   128.0 x 110.9
PRIM_RIGHT_TRIANGLE = 104          # Primitives/4   127.8 x 127.8
PRIM_HEXAGON = 105                 # Primitives/5   128.0 x 110.9
PRIM_OCTAGON = 106                 # Primitives/6   128.0 x 128.0
PRIM_ROUNDED_SQUARE = 107          # Primitives/7   128.0 x 128.0
PRIM_STAR = 108                    # Primitives/8   127.9 x 121.7
PRIM_HALF_DISK = 109               # Primitives/9   128.4 x 64.2
PRIM_SQUARE_OUTLINE = 111          # Primitives/11  128.0 x 128.0 (hollow)
PRIM_RING = 112                    # Primitives/12  128.0 x 128.0 (hollow)
PRIM_ROUNDED_SQUARE_OUTLINE = 117  # Primitives/17  128.0 x 128.0 (hollow)
PRIM_QUARTER_DISK = 130            # Primitives/30  128.0 x 128.0 (filled 90-deg sector)
PRIM_CRESCENT_C = 132              # Primitives/32   64.0 x 128.0 (hollow C-arc)
PRIM_PENTAGON = 135                # Primitives/35  127.8 x 121.6
PRIM_CONCAVE_FILLET = 138          # Primitives/38  127.3 x 127.3 (concave corner)

# Measured FH6 in-game opaque alpha extents (fixes the 0.4%-0.55% shrinkage gap!)
MESH_HALF = 64.0
MESH_SIZE = 128.0
RTRI_HALF = 63.9
RTRI_SIZE = 127.8
TRI_HX = 64.0
TRI_HY = 55.45
MAX_SAFE_SKEW = 1.0  # Forza Horizon 6 safe skew range [-1.0, +1.0]
SEAM_TUCK_FH6 = 0.55  # Controlled interior overlap (FH6 units) to eliminate AA hairline seams without outer bloat

PRIM_META = {
    PRIM_SQUARE: ("Primitives", 1, "Square"),
    PRIM_CIRCLE: ("Primitives", 2, "Circle"),
    PRIM_TRIANGLE: ("Primitives", 3, "Triangle"),
    PRIM_RIGHT_TRIANGLE: ("Primitives", 4, "Right Triangle"),
    PRIM_HEXAGON: ("Primitives", 5, "Hexagon"),
    PRIM_OCTAGON: ("Primitives", 6, "Octagon"),
    PRIM_ROUNDED_SQUARE: ("Primitives", 7, "Rounded Square"),
    PRIM_STAR: ("Primitives", 8, "5-Point Star"),
    PRIM_HALF_DISK: ("Primitives", 9, "Half-Disk"),
    PRIM_SQUARE_OUTLINE: ("Primitives", 11, "Square Outline"),
    PRIM_RING: ("Primitives", 12, "Ring"),
    PRIM_ROUNDED_SQUARE_OUTLINE: ("Primitives", 17, "Rounded Square Outline"),
    PRIM_QUARTER_DISK: ("Primitives", 30, "Quarter-Disk"),
    PRIM_CRESCENT_C: ("Primitives", 32, "Crescent-C"),
    PRIM_PENTAGON: ("Primitives", 35, "Pentagon"),
    PRIM_CONCAVE_FILLET: ("Primitives", 38, "Concave Fillet"),
}

EXTENDED_SHAPE_ALPHA_SIZE: Dict[int, Tuple[float, float]] = {
    PRIM_HEXAGON: (128.0, 110.9),
    PRIM_OCTAGON: (128.0, 128.0),
    PRIM_ROUNDED_SQUARE: (128.0, 128.0),
    PRIM_STAR: (127.9, 121.7),
    PRIM_HALF_DISK: (128.4, 64.2),
    PRIM_SQUARE_OUTLINE: (128.0, 128.0),
    PRIM_RING: (128.0, 128.0),
    PRIM_ROUNDED_SQUARE_OUTLINE: (128.0, 128.0),
    PRIM_QUARTER_DISK: (128.0, 128.0),
    PRIM_CRESCENT_C: (64.0, 128.0),
    PRIM_PENTAGON: (127.8, 121.6),
    PRIM_CONCAVE_FILLET: (127.3, 127.3),
}

_EXTENDED_MASKS_CACHE: Optional[Dict[int, dict]] = None


def _load_extended_masks() -> Dict[int, dict]:
    global _EXTENDED_MASKS_CACHE
    if _EXTENDED_MASKS_CACHE is not None:
        return _EXTENDED_MASKS_CACHE
    spec_path = Path(__file__).resolve().parent / "fh6_extended_shapes.json"
    out: Dict[int, dict] = {}
    if spec_path.exists():
        raw = json.loads(spec_path.read_text(encoding="utf-8"))
        for k, v in raw.items():
            w = int(k)
            if w in EXTENDED_SHAPE_ALPHA_SIZE:
                aw, ah = EXTENDED_SHAPE_ALPHA_SIZE[w]
                im = Image.new("L", (64, 64), 0)
                im.putdata([255 if b else 0 for b in v["mask64"]])
                out[w] = {
                    "word": w,
                    "alpha_w": aw,
                    "alpha_h": ah,
                    "fill_ratio": float(v["fill_ratio"]),
                    "hollow": bool(v["hollow"]),
                    "mask_img": im,
                    "mask_bits": bytes(1 if b else 0 for b in v["mask64"]),
                }
    _EXTENDED_MASKS_CACHE = out
    return out

# Realistic FH6 presets designed for placing multiple decals per car panel
SIZE_PRESETS: Dict[str, dict] = {
    "large": {
        "max_layers": 1000,
        "epsilon": 1.6,
        "vw_area": 3.0,
        "min_component_px": 20,
        "merge_dist": 38.0,
        "max_colors": 8,
        "min_tri_alt": 0.55,
    },
    "medium": {
        "max_layers": 400,
        "epsilon": 2.5,
        "vw_area": 10.0,
        "min_component_px": 45,
        "merge_dist": 48.0,
        "max_colors": 6,
        "min_tri_alt": 0.9,
    },
    "small": {
        "max_layers": 160,
        "epsilon": 4.0,
        "vw_area": 26.0,
        "min_component_px": 85,
        "merge_dist": 62.0,
        "max_colors": 5,
        "min_tri_alt": 1.3,
    },
}

PRESET_LABELS: Dict[str, str] = {
    "small": "1-Small",
    "medium": "2-Medium",
    "large": "3-Large",
}


def preset_filename(stem: str, preset_name: str, layer_count: int) -> str:
    label = PRESET_LABELS[preset_name]
    return f"{stem} ({label}, {layer_count}L).json"

Point = Tuple[float, float]
RGBA = Tuple[int, int, int, int]


@dataclass
class FH6Shape:
    word: int
    x: float
    y: float
    sx: float
    sy: float
    rotation: float
    skew: float
    color: RGBA
    mask: bool = False

    def to_dict(self) -> dict:
        if self.word in PRIM_META:
            family, index, name = PRIM_META[self.word]
        else:
            family = "FH6Shape"
            index = int(self.word)
            name = f"FH6_Shape_{self.word}"
        return {
            "type": TYPECODE_BASE + self.word,
            "type_word": self.word,
            "data": [
                round(self.x, 4),
                round(self.y, 4),
                round(self.sx, 6),
                round(self.sy, 6),
                round(self.rotation, 4),
                round(self.skew, 6),
                1 if self.mask else 0,
            ],
            "color": [int(self.color[0]), int(self.color[1]), int(self.color[2]), int(self.color[3])],
            "mask": bool(self.mask),
            "score": 0,
            "resource_family": family,
            "resource_index": index,
            "shape_name": name,
            "source_format": "fh6_typecode",
        }


# ---------------------------------------------------------------------------
# Exact FH6 Affine Transform Decomposition & Forward Verification
# Screen Y-down matrix:
#   M = T(x, -y) * R(-rotation) * SkewX(-skew) * S(sx, sy)
# ---------------------------------------------------------------------------
def decompose_fh6_affine(
    a: float,
    b: float,
    c: float,
    d: float,
    tx: float,
    ty: float,
    *,
    allow_negative_scale: bool = False,
) -> Optional[Tuple[float, float, float, float, float, float]]:
    sx = math.hypot(a, b)
    if sx < 1e-8:
        return None
    det = a * d - b * c
    if abs(det) < 1e-10:
        return None
    if det < 0 and not allow_negative_scale:
        return None
    theta = math.atan2(b / sx, a / sx)
    sy = det / sx
    cos_t = math.cos(-theta)
    sin_t = math.sin(-theta)
    local_c = cos_t * c - sin_t * d
    skew = -(local_c / sy)
    rotation = ((-theta * 180.0 / math.pi) % 360.0 + 360.0) % 360.0
    if abs(rotation - 360.0) < 1e-4:
        rotation = 0.0
    return (tx, -ty, sx, sy, rotation, skew)


def transform_fh6_point(
    lx: float, ly: float, x: float, y: float, sx: float, sy: float, rotation: float, skew: float
) -> Point:
    u = lx * sx
    v = ly * sy
    u = u - skew * v
    theta = math.radians(-rotation)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    return (
        x + u * cos_t - v * sin_t,
        -y + u * sin_t + v * cos_t,
    )


def make_parallelogram_shape(
    p0: Point, p1: Point, p2: Point, p3: Point, color: RGBA, max_skew: float = MAX_SAFE_SKEW
) -> Optional[FH6Shape]:
    cx = (p0[0] + p1[0] + p2[0] + p3[0]) * 0.25
    cy = (p0[1] + p1[1] + p2[1] + p3[1]) * 0.25
    u = (
        ((p1[0] - p0[0]) + (p2[0] - p3[0])) * 0.25,
        ((p1[1] - p0[1]) + (p2[1] - p3[1])) * 0.25,
    )
    v = (
        ((p3[0] - p0[0]) + (p2[0] - p1[0])) * 0.25,
        ((p3[1] - p0[1]) + (p2[1] - p1[1])) * 0.25,
    )

    best: Optional[FH6Shape] = None
    best_abs_skew = float("inf")

    for ux, uy, vx, vy in (
        (u[0], u[1], v[0], v[1]),
        (u[0], u[1], -v[0], -v[1]),
        (v[0], v[1], u[0], u[1]),
        (v[0], v[1], -u[0], -u[1]),
    ):
        a, b = ux / MESH_HALF, uy / MESH_HALF
        c, d = vx / MESH_HALF, vy / MESH_HALF
        dec = decompose_fh6_affine(a, b, c, d, cx, cy, allow_negative_scale=False)
        if dec is None:
            continue
        x, y, sx, sy, rot, skew = dec
        if sx < 1e-4 or sy < 1e-4:
            continue
        if abs(skew) < best_abs_skew:
            best_abs_skew = abs(skew)
            best = FH6Shape(PRIM_SQUARE, x, y, sx, sy, rot, skew, color)

    if best is not None and abs(best.skew) <= max_skew:
        if abs(best.skew) < 1e-4:
            best.skew = 0.0
        return best
    return None


def make_triangle_shapes(
    p0: Point,
    p1: Point,
    p2: Point,
    color: RGBA,
    max_skew: float = MAX_SAFE_SKEW,
    min_alt: float = 0.55,
    _depth: int = 0,
) -> List[FH6Shape]:
    """
    Fit ANY 2D triangle into 1 single FH6 primitive by testing BOTH:
      - Primitives/3  Triangle (103): handles wide/obtuse arc triangles up to 179 deg in 1 layer!
      - Primitives/4  Right Triangle (104): handles acute/right/scalene triangles in 1 layer!
    Picks the single-layer match with minimum |skew|. Only splits if all 12 assignments
    exceed max_skew (extreme scalene obtuse needles).
    """
    area2 = abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
    if area2 < 1e-2:
        return []
    max_edge = max(_dist(p0, p1), _dist(p1, p2), _dist(p2, p0))
    if max_edge < 1e-6 or (area2 / max_edge) < min_alt:
        return []

    pts = [p0, p1, p2]
    best: Optional[FH6Shape] = None
    best_abs_skew = float("inf")

    # 1) Try Primitives/3 Triangle (103): Top=(0,-HY), Right=(+HX,+HY), Left=(-HX,+HY)
    for i in range(3):
        apex = pts[i]
        o1 = pts[(i + 1) % 3]
        o2 = pts[(i + 2) % 3]
        mid = ((o1[0] + o2[0]) * 0.5, (o1[1] + o2[1]) * 0.5)
        tx = (apex[0] + mid[0]) * 0.5
        ty = (apex[1] + mid[1]) * 0.5
        m_c = (mid[0] - apex[0]) / (2.0 * TRI_HY)
        m_d = (mid[1] - apex[1]) / (2.0 * TRI_HY)
        for left_pt, right_pt in ((o1, o2), (o2, o1)):
            m_a = (right_pt[0] - left_pt[0]) / (2.0 * TRI_HX)
            m_b = (right_pt[1] - left_pt[1]) / (2.0 * TRI_HX)
            dec = decompose_fh6_affine(m_a, m_b, m_c, m_d, tx, ty, allow_negative_scale=False)
            if dec is None:
                continue
            x, y, sx, sy, rot, skew = dec
            if sx < 1e-4 or sy < 1e-4:
                continue
            if abs(skew) < best_abs_skew:
                best_abs_skew = abs(skew)
                best = FH6Shape(PRIM_TRIANGLE, x, y, sx, sy, rot, skew, color)

    # 2) Try Primitives/4 Right Triangle (104): C=(-RH,+RH), A=(-RH,-RH), B=(+RH,+RH)
    for i in range(3):
        c_pt = pts[i]
        o1 = pts[(i + 1) % 3]
        o2 = pts[(i + 2) % 3]
        for a_pt, b_pt in ((o1, o2), (o2, o1)):
            m_a = (b_pt[0] - c_pt[0]) / RTRI_SIZE
            m_b = (b_pt[1] - c_pt[1]) / RTRI_SIZE
            m_c = (c_pt[0] - a_pt[0]) / RTRI_SIZE
            m_d = (c_pt[1] - a_pt[1]) / RTRI_SIZE
            tx = (a_pt[0] + b_pt[0]) * 0.5
            ty = (a_pt[1] + b_pt[1]) * 0.5
            dec = decompose_fh6_affine(m_a, m_b, m_c, m_d, tx, ty, allow_negative_scale=False)
            if dec is None:
                continue
            x, y, sx, sy, rot, skew = dec
            if sx < 1e-4 or sy < 1e-4:
                continue
            if abs(skew) < best_abs_skew:
                best_abs_skew = abs(skew)
                best = FH6Shape(PRIM_RIGHT_TRIANGLE, x, y, sx, sy, rot, skew, color)

    if best is not None and abs(best.skew) <= max_skew:
        if abs(best.skew) < 1e-4:
            best.skew = 0.0
        return [best]

    if _depth >= 2:
        if best is not None:
            best.skew = max(-max_skew, min(max_skew, best.skew))
            return [best]
        return []

    # Fallback split along perpendicular altitude from widest vertex -> two exact 90-deg triangles
    best_cos = 2.0
    obtuse_idx = 0
    for i in range(3):
        v = pts[i]
        u1 = (pts[(i + 1) % 3][0] - v[0], pts[(i + 1) % 3][1] - v[1])
        u2 = (pts[(i + 2) % 3][0] - v[0], pts[(i + 2) % 3][1] - v[1])
        l1 = math.hypot(*u1)
        l2 = math.hypot(*u2)
        if l1 < 1e-8 or l2 < 1e-8:
            return []
        cos_a = (u1[0] * u2[0] + u1[1] * u2[1]) / (l1 * l2)
        if cos_a < best_cos:
            best_cos = cos_a
            obtuse_idx = i

    v = pts[obtuse_idx]
    a_pt = pts[(obtuse_idx + 1) % 3]
    b_pt = pts[(obtuse_idx + 2) % 3]
    ab = (b_pt[0] - a_pt[0], b_pt[1] - a_pt[1])
    ab2 = ab[0] * ab[0] + ab[1] * ab[1]
    if ab2 < 1e-8:
        return []
    t = ((v[0] - a_pt[0]) * ab[0] + (v[1] - a_pt[1]) * ab[1]) / ab2
    if t <= 1e-4 or t >= 1.0 - 1e-4:
        return []
    foot = (a_pt[0] + t * ab[0], a_pt[1] + t * ab[1])

    out: List[FH6Shape] = []
    for sub in ((foot, v, a_pt), (foot, v, b_pt)):
        out.extend(make_triangle_shapes(sub[0], sub[1], sub[2], color, max_skew=max_skew, min_alt=min_alt, _depth=_depth + 1))
    return out


def make_ellipse_shape(
    cx: float, cy: float, rx: float, ry: float, angle_deg: float, color: RGBA
) -> FH6Shape:
    rot = (-angle_deg) % 360.0
    return FH6Shape(
        PRIM_CIRCLE,
        x=cx,
        y=-cy,
        sx=rx / MESH_HALF,
        sy=ry / MESH_HALF,
        rotation=rot,
        skew=0.0,
        color=color,
    )


# ---------------------------------------------------------------------------
# Stage 1: Anti-Aliasing-Aware Flat Color Quantization & Fringe Cleanup
# ---------------------------------------------------------------------------
def quantize_flat_colors(
    im: Image.Image,
    max_colors: int = 8,
    alpha_thresh: int = 128,
    merge_dist: float = 38.0,
) -> Tuple[List[List[int]], List[RGBA]]:
    w, h = im.size
    px = im.load()

    bin_counts: Counter = Counter()
    bin_sums: Dict[Tuple[int, int, int], List[int]] = {}

    for y in range(h):
        for x in range(w):
            r, g, b, a = px[x, y]
            if a < 210:
                continue
            is_flat = True
            for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= nx < w and 0 <= ny < h:
                    nr, ng, nb, na = px[nx, ny]
                    if na < 200 or abs(r - nr) + abs(g - ng) + abs(b - nb) > 24:
                        is_flat = False
                        break
            if not is_flat:
                continue
            key = (r >> 3, g >> 3, b >> 3)
            bin_counts[key] += 1
            s = bin_sums.get(key)
            if s is None:
                bin_sums[key] = [r, g, b, 1]
            else:
                s[0] += r
                s[1] += g
                s[2] += b
                s[3] += 1

    if not bin_counts:
        for y in range(h):
            for x in range(w):
                r, g, b, a = px[x, y]
                if a < alpha_thresh:
                    continue
                key = (r >> 3, g >> 3, b >> 3)
                bin_counts[key] += 1
                s = bin_sums.get(key)
                if s is None:
                    bin_sums[key] = [r, g, b, 1]
                else:
                    s[0] += r
                    s[1] += g
                    s[2] += b
                    s[3] += 1

    total_interior = sum(bin_counts.values())
    min_cluster_pixels = max(12, int(total_interior * 0.002))
    clusters: List[List[float]] = []

    for key, _cnt in bin_counts.most_common():
        rs, gs, bs, cnt = bin_sums[key]
        cr, cg, cb = rs / cnt, gs / cnt, bs / cnt
        merged = False
        for cl in clusters:
            mr, mg, mb = cl[0] / cl[3], cl[1] / cl[3], cl[2] / cl[3]
            dist = math.sqrt((cr - mr) ** 2 + (cg - mg) ** 2 + (cb - mb) ** 2)
            if dist <= merge_dist:
                cl[0] += rs
                cl[1] += gs
                cl[2] += bs
                cl[3] += cnt
                merged = True
                break
        if not merged and len(clusters) < max_colors and cnt >= min_cluster_pixels:
            clusters.append([float(rs), float(gs), float(bs), float(cnt)])

    if not clusters:
        top_key = bin_counts.most_common(1)[0][0]
        rs, gs, bs, cnt = bin_sums[top_key]
        clusters.append([float(rs), float(gs), float(bs), float(cnt)])

    palette: List[RGBA] = [
        (int(round(cl[0] / cl[3])), int(round(cl[1] / cl[3])), int(round(cl[2] / cl[3])), 255)
        for cl in clusters
    ]

    label_grid = [[-1] * w for _ in range(h)]
    k = len(palette)
    for y in range(h):
        row = label_grid[y]
        for x in range(w):
            r, g, b, a = px[x, y]
            if a < alpha_thresh:
                continue
            best_i = 0
            best_d = 10**9
            for i in range(k):
                pr, pg, pb, _ = palette[i]
                d = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
                if d < best_d:
                    best_d = d
                    best_i = i
            row[x] = best_i

    # Pass 1: 3x3 speckle cleanup
    cleaned = [row[:] for row in label_grid]
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            c = label_grid[y][x]
            if c < 0:
                continue
            same = 0
            counts: Dict[int, int] = {}
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nc = label_grid[y + dy][x + dx]
                    if nc == c:
                        same += 1
                    elif nc >= 0:
                        counts[nc] = counts.get(nc, 0) + 1
            if same <= 2 and counts:
                best_nc = max(counts.items(), key=lambda kv: kv[1])
                if best_nc[1] >= 4:
                    cleaned[y][x] = best_nc[0]

    # Pass 2: Suppress thin 1-2px AA fringe components wedged between two other opaque colors
    # (e.g. light-purple AA halo between white text and dark-purple background in Tekio logos)
    if k >= 3:
        visited = [[False] * w for _ in range(h)]
        for y in range(h):
            for x in range(w):
                c = cleaned[y][x]
                if c < 0 or visited[y][x]:
                    continue
                q = deque([(x, y)])
                visited[y][x] = True
                pix = []
                perim = 0
                neighbor_colors: Counter = Counter()
                while q:
                    cx, cy = q.popleft()
                    pix.append((cx, cy))
                    for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                        if 0 <= nx < w and 0 <= ny < h:
                            nc = cleaned[ny][nx]
                            if nc == c:
                                if not visited[ny][nx]:
                                    visited[ny][nx] = True
                                    q.append((nx, ny))
                            else:
                                perim += 1
                                if nc >= 0:
                                    neighbor_colors[nc] += 1
                        else:
                            perim += 1
                area = len(pix)
                # Average stroke width ~ 2 * area / perim. If <= 2.3px thick AND sandwiched
                # between >= 2 distinct opaque colors, it's an anti-aliasing fringe halo!
                if len(neighbor_colors) >= 2 and perim > 0 and (2.0 * area / perim) <= 2.3 and area < 2500:
                    # Reassign each fringe pixel to its closest neighboring opaque palette color
                    allowed = list(neighbor_colors.keys())
                    for fx, fy in pix:
                        r, g, b, _ = px[fx, fy]
                        best_c = min(
                            allowed,
                            key=lambda ci: (r - palette[ci][0]) ** 2
                            + (g - palette[ci][1]) ** 2
                            + (b - palette[ci][2]) ** 2,
                        )
                        cleaned[fy][fx] = best_c

    return cleaned, palette


# ---------------------------------------------------------------------------
# Stage 2: Connected Components & Region Containment Tree
# ---------------------------------------------------------------------------
@dataclass
class Component:
    cid: int
    color_idx: int
    pixels: List[Tuple[int, int]]
    bbox: Tuple[int, int, int, int]
    touches_border: bool
    parent_cid: int = -1
    depth: int = 0


def build_component_tree(label_grid: List[List[int]]) -> Tuple[List[Component], List[List[int]]]:
    h = len(label_grid)
    w = len(label_grid[0])
    comp_grid = [[-1] * w for _ in range(h)]
    components: List[Component] = []

    for y in range(h):
        for x in range(w):
            if comp_grid[y][x] != -1:
                continue
            cid = len(components)
            cidx = label_grid[y][x]
            q = deque([(x, y)])
            comp_grid[y][x] = cid
            pixels = []
            mnx = mxx = x
            mny = mxy = y
            touches = False
            while q:
                cx, cy = q.popleft()
                pixels.append((cx, cy))
                if cx < mnx:
                    mnx = cx
                if cx > mxx:
                    mxx = cx
                if cy < mny:
                    mny = cy
                if cy > mxy:
                    mxy = cy
                if cx == 0 or cy == 0 or cx == w - 1 or cy == h - 1:
                    touches = True
                for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                    if 0 <= nx < w and 0 <= ny < h and comp_grid[ny][nx] == -1 and label_grid[ny][nx] == cidx:
                        comp_grid[ny][nx] = cid
                        q.append((nx, ny))
            components.append(Component(cid, cidx, pixels, (mnx, mny, mxx, mxy), touches))

    adj: List[set] = [set() for _ in range(len(components))]
    for y in range(h):
        row = comp_grid[y]
        for x in range(w):
            c = row[x]
            if x + 1 < w:
                c2 = row[x + 1]
                if c != c2:
                    adj[c].add(c2)
                    adj[c2].add(c)
            if y + 1 < h:
                c2 = comp_grid[y + 1][x]
                if c != c2:
                    adj[c].add(c2)
                    adj[c2].add(c)

    dist_outside = [-1] * len(components)
    q_init = []
    for comp in components:
        if comp.touches_border:
            dist_outside[comp.cid] = 0 if comp.color_idx == -1 else 1
            q_init.append(comp.cid)

    visited = [False] * len(components)
    q = deque(sorted(q_init, key=lambda cid: dist_outside[cid]))
    for cid in q:
        visited[cid] = True

    while q:
        u = q.popleft()
        for v in adj[u]:
            if not visited[v]:
                visited[v] = True
                components[v].parent_cid = u
                dist_outside[v] = dist_outside[u] + 1
                q.append(v)

    for comp in components:
        comp.depth = dist_outside[comp.cid] if dist_outside[comp.cid] >= 0 else 1

    return components, comp_grid


# ---------------------------------------------------------------------------
# Stage 3: Pixel-Crack Contour Tracing + Douglas-Peucker + Visvalingam-Whyatt
# ---------------------------------------------------------------------------
def trace_binary_mask_contours(mask_pixels: Sequence[Tuple[int, int]], w: int, h: int) -> List[List[Point]]:
    pix_set = set(mask_pixels)
    outgoing: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}

    def add_edge(u: Tuple[int, int], v: Tuple[int, int]) -> None:
        outgoing.setdefault(u, []).append(v)

    for x, y in pix_set:
        if (x, y - 1) not in pix_set:
            add_edge((x, y), (x + 1, y))
        if (x + 1, y) not in pix_set:
            add_edge((x + 1, y), (x + 1, y + 1))
        if (x, y + 1) not in pix_set:
            add_edge((x + 1, y + 1), (x, y + 1))
        if (x - 1, y) not in pix_set:
            add_edge((x, y + 1), (x, y))

    loops: List[List[Point]] = []
    while outgoing:
        start = next(iter(outgoing))
        nxt_list = outgoing[start]
        nxt = nxt_list.pop()
        if not nxt_list:
            del outgoing[start]
        loop = [(float(start[0]), float(start[1]))]
        prev = start
        curr = nxt
        while curr != start:
            loop.append((float(curr[0]), float(curr[1])))
            cand = outgoing.get(curr)
            if not cand:
                break
            if len(cand) == 1:
                chosen = cand.pop()
                del outgoing[curr]
            else:
                dx = curr[0] - prev[0]
                dy = curr[1] - prev[1]
                rx, ry = -dy, dx
                best_idx = 0
                best_score = -10
                for idx, v in enumerate(cand):
                    vx, vy = v[0] - curr[0], v[1] - curr[1]
                    score = vx * rx + vy * ry
                    if score > best_score:
                        best_score = score
                        best_idx = idx
                chosen = cand.pop(best_idx)
                if not cand:
                    del outgoing[curr]
            prev = curr
            curr = chosen

        cleaned = remove_collinear(loop)
        if len(cleaned) >= 3:
            loops.append(cleaned)

    return loops


def polygon_signed_area(pts: Sequence[Point]) -> float:
    s = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return 0.5 * s


def remove_collinear(pts: Sequence[Point], eps: float = 1e-6) -> List[Point]:
    out = list(pts)
    changed = True
    while changed and len(out) >= 3:
        changed = False
        nxt: List[Point] = []
        n = len(out)
        for i in range(n):
            a = out[(i - 1) % n]
            b = out[i]
            c = out[(i + 1) % n]
            cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if abs(cross) <= eps:
                changed = True
            else:
                nxt.append(b)
        out = nxt
    return out


def _point_seg_dist(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2))
    return math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))


def _dp_open(pts: Sequence[Point], eps: float) -> List[int]:
    if len(pts) <= 2:
        return [0, len(pts) - 1]
    stack = [(0, len(pts) - 1)]
    keep = {0, len(pts) - 1}
    while stack:
        i0, i1 = stack.pop()
        a, b = pts[i0], pts[i1]
        best_d = -1.0
        best_i = -1
        for i in range(i0 + 1, i1):
            d = _point_seg_dist(pts[i], a, b)
            if d > best_d:
                best_d = d
                best_i = i
        if best_d > eps and best_i != -1:
            keep.add(best_i)
            stack.append((i0, best_i))
            stack.append((best_i, i1))
    return sorted(keep)


def visvalingam_whyatt_closed(pts: List[Point], min_area: float, max_dev: float) -> List[Point]:
    """Drop least-visually-significant vertices (smallest triangle area) first in O(n) sweeps."""
    if min_area <= 0.0 or len(pts) <= 4:
        return pts
    out = list(pts)
    for _sweep in range(6):
        n = len(out)
        if n <= 4:
            break
        nxt: List[Point] = []
        removed = False
        i = 0
        while i < n:
            if len(out) - (i - len(nxt)) <= 4:
                nxt.append(out[i])
                i += 1
                continue
            a = nxt[-1] if nxt else out[n - 1]
            b = out[i]
            c = out[(i + 1) % n]
            tri_a = 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
            if tri_a < min_area and _point_seg_dist(b, a, c) <= max_dev:
                removed = True
                i += 1
                # Keep next vertex to avoid cascading collapse in same sweep
                if i < n:
                    nxt.append(out[i])
                    i += 1
            else:
                nxt.append(b)
                i += 1
        out = nxt
        if not removed:
            break
    return out


def simplify_closed_contour(raw_pts: Sequence[Point], eps: float, vw_area: float = 0.0) -> List[Point]:
    n = len(raw_pts)
    if n <= 3:
        return list(raw_pts)

    p0 = raw_pts[0]
    i_far1 = max(range(n), key=lambda i: (raw_pts[i][0] - p0[0]) ** 2 + (raw_pts[i][1] - p0[1]) ** 2)
    pf1 = raw_pts[i_far1]
    i_far2 = max(range(n), key=lambda i: (raw_pts[i][0] - pf1[0]) ** 2 + (raw_pts[i][1] - pf1[1]) ** 2)

    if i_far1 == i_far2:
        return list(raw_pts[:3])

    rot = list(raw_pts[i_far1:]) + list(raw_pts[:i_far1])
    split = (i_far2 - i_far1) % n

    half1 = rot[: split + 1]
    half2 = rot[split:] + [rot[0]]

    k1 = _dp_open(half1, eps)
    k2 = _dp_open(half2, eps)
    kept_idx = k1[:-1] + [split + idx for idx in k2[:-1]]

    if len(kept_idx) <= 140:
        changed = True
        while changed and len(kept_idx) > 3:
            changed = False
            m = len(kept_idx)
            for j in range(m):
                prev_i = kept_idx[(j - 1) % m]
                next_i = kept_idx[(j + 1) % m]
                a = rot[prev_i % n]
                b = rot[next_i % n]
                span = (next_i - prev_i) % n
                if span == 0:
                    continue
                max_d = 0.0
                for step in range(1, span):
                    d = _point_seg_dist(rot[(prev_i + step) % n], a, b)
                    if d > max_d:
                        max_d = d
                        if max_d > eps:
                            break
                if max_d <= eps:
                    kept_idx.pop(j)
                    changed = True
                    break

    m = len(kept_idx)
    if m < 3:
        return [rot[i % n] for i in kept_idx]

    lines: List[Tuple[float, float, float]] = []
    for j in range(m):
        i0 = kept_idx[j]
        i1 = kept_idx[(j + 1) % m]
        span = (i1 - i0) % n
        seg_pts = [rot[(i0 + s) % n] for s in range(span + 1)]
        if len(seg_pts) >= 4:
            mx = sum(p[0] for p in seg_pts) / len(seg_pts)
            my = sum(p[1] for p in seg_pts) / len(seg_pts)
            sxx = sum((p[0] - mx) ** 2 for p in seg_pts)
            syy = sum((p[1] - my) ** 2 for p in seg_pts)
            sxy = sum((p[0] - mx) * (p[1] - my) for p in seg_pts)
            ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
            nx, ny = -math.sin(ang), math.cos(ang)
            c_val = -(nx * mx + ny * my)
            lines.append((nx, ny, c_val))
        else:
            p_a, p_b = rot[i0 % n], rot[i1 % n]
            dx, dy = p_b[0] - p_a[0], p_b[1] - p_a[1]
            ln = math.hypot(dx, dy)
            if ln < 1e-8:
                lines.append((0.0, 1.0, -p_a[1]))
            else:
                nx, ny = -dy / ln, dx / ln
                lines.append((nx, ny, -(nx * p_a[0] + ny * p_a[1])))

    refined: List[Point] = []
    for j in range(m):
        orig = rot[kept_idx[j] % n]
        a1, b1, c1 = lines[(j - 1) % m]
        a2, b2, c2 = lines[j]
        det = a1 * b2 - a2 * b1
        if abs(det) > 0.12:
            ix = (b1 * c2 - b2 * c1) / det
            iy = (c1 * a2 - c2 * a1) / det
            if math.hypot(ix - orig[0], iy - orig[1]) <= max(1.8, eps * 1.5):
                refined.append((ix, iy))
                continue
        refined.append(orig)

    refined = remove_collinear(refined, eps=1e-4)
    if vw_area > 0.0:
        refined = visvalingam_whyatt_closed(refined, min_area=vw_area, max_dev=max(1.5, eps * 1.4))

    changed = True
    while changed and len(refined) > 3:
        changed = False
        m = len(refined)
        for j in range(m):
            a = refined[(j - 1) % m]
            b = refined[j]
            c = refined[(j + 1) % m]
            if _point_seg_dist(b, a, c) <= eps * 0.75:
                v1 = (b[0] - a[0], b[1] - a[1])
                v2 = (c[0] - b[0], c[1] - b[1])
                l1, l2 = math.hypot(*v1), math.hypot(*v2)
                if l1 > 1e-6 and l2 > 1e-6:
                    cos_t = (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)
                    if cos_t > 0.95:
                        refined.pop(j)
                        changed = True
                        break
    return refined


# ---------------------------------------------------------------------------
# Stage 4: Multi-Shape Decomposition + Edge Flipping + Parallelogram Merging
# ---------------------------------------------------------------------------
def _cross(o: Point, a: Point, b: Point) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _ensure_cw(poly: List[Point]) -> List[Point]:
    if polygon_signed_area(poly) < 0:
        return list(reversed(poly))
    return list(poly)


def _is_convex_cw(poly: Sequence[Point], eps: float = -1e-4) -> bool:
    n = len(poly)
    if n < 3:
        return False
    for i in range(n):
        if _cross(poly[i], poly[(i + 1) % n], poly[(i + 2) % n]) < eps:
            return False
    return True


def _point_in_triangle(p: Point, a: Point, b: Point, c: Point) -> bool:
    c1 = _cross(a, b, p)
    c2 = _cross(b, c, p)
    c3 = _cross(c, a, p)
    has_neg = (c1 < -1e-7) or (c2 < -1e-7) or (c3 < -1e-7)
    has_pos = (c1 > 1e-7) or (c2 > 1e-7) or (c3 > 1e-7)
    return not (has_neg and has_pos)


def _point_in_polygon(p: Point, poly: Sequence[Point]) -> bool:
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-18) + x1):
            inside = not inside
    return inside


def _segments_properly_intersect(a: Point, b: Point, c: Point, d: Point) -> bool:
    d1 = _cross(a, b, c)
    d2 = _cross(a, b, d)
    d3 = _cross(c, d, a)
    d4 = _cross(c, d, b)
    return ((d1 > 1e-7 and d2 < -1e-7) or (d1 < -1e-7 and d2 > 1e-7)) and (
        (d3 > 1e-7 and d4 < -1e-7) or (d3 < -1e-7 and d4 > 1e-7)
    )


def _ray_segment_intersection(
    origin: Point, direction: Point, a: Point, b: Point
) -> Optional[Tuple[float, float, Point]]:
    vx, vy = b[0] - a[0], b[1] - a[1]
    dx, dy = direction
    denom = dx * vy - dy * vx
    if abs(denom) < 1e-10:
        return None
    wx, wy = a[0] - origin[0], a[1] - origin[1]
    t = (wx * vy - wy * vx) / denom
    u = (wx * dy - wy * dx) / denom
    if t > 1e-4 and -1e-5 <= u <= 1.0 + 1e-5:
        u_clamped = max(0.0, min(1.0, u))
        return (t, u_clamped, (a[0] + u_clamped * vx, a[1] + u_clamped * vy))
    return None


def _is_parallelogram(poly: Sequence[Point], tol: float) -> bool:
    if len(poly) != 4:
        return False
    p0, p1, p2, p3 = poly
    mx1, my1 = (p0[0] + p2[0]) * 0.5, (p0[1] + p2[1]) * 0.5
    mx2, my2 = (p1[0] + p3[0]) * 0.5, (p1[1] + p3[1]) * 0.5
    diag_err = math.hypot(mx1 - mx2, my1 - my2) * 2.0
    min_side = min(_dist(p0, p1), _dist(p1, p2), _dist(p2, p3), _dist(p3, p0))
    return diag_err <= max(tol, min_side * 0.09)


def _try_fit_ellipse(poly: Sequence[Point]) -> Optional[Tuple[float, float, float, float, float]]:
    if len(poly) < 7 or not _is_convex_cw(poly):
        return None
    mx = sum(p[0] for p in poly) / len(poly)
    my = sum(p[1] for p in poly) / len(poly)
    area = 0.0
    cx = cy = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        a = (x0 - mx) * (y1 - my) - (x1 - mx) * (y0 - my)
        area += a
        cx += (mx + x0 + x1) * a
        cy += (my + y0 + y1) * a
    if abs(area) < 1.0:
        return None
    cx /= 3.0 * area
    cy /= 3.0 * area
    poly_area = 0.5 * abs(area)

    w_sum = 0.0
    sxx = syy = sxy = 0.0
    for i in range(n):
        p = poly[i]
        w = 0.5 * (_dist(poly[(i - 1) % n], p) + _dist(p, poly[(i + 1) % n]))
        dx, dy = p[0] - cx, p[1] - cy
        sxx += w * dx * dx
        syy += w * dy * dy
        sxy += w * dx * dy
        w_sum += w
    if w_sum < 1e-6:
        return None
    sxx /= w_sum
    syy /= w_sum
    sxy /= w_sum
    ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    cos_a, sin_a = math.cos(ang), math.sin(ang)

    uxs = []
    uys = []
    for p in poly:
        dx, dy = p[0] - cx, p[1] - cy
        uxs.append(dx * cos_a + dy * sin_a)
        uys.append(-dx * sin_a + dy * cos_a)
    rx = 0.5 * (max(uxs) - min(uxs))
    ry = 0.5 * (max(uys) - min(uys))
    if rx < 1.5 or ry < 1.5:
        return None
    du = 0.5 * (max(uxs) + min(uxs))
    dv = 0.5 * (max(uys) + min(uys))
    cx += du * cos_a - dv * sin_a
    cy += du * sin_a + dv * cos_a

    ell_area = math.pi * rx * ry
    if abs(poly_area - ell_area) / max(poly_area, ell_area) > 0.055:
        return None
    max_rel_err = 0.0
    for p in poly:
        dx, dy = p[0] - cx, p[1] - cy
        u = (dx * cos_a + dy * sin_a) / rx
        v = (-dx * sin_a + dy * cos_a) / ry
        max_rel_err = max(max_rel_err, abs(math.hypot(u, v) - 1.0))
    if max_rel_err > 0.09:
        return None
    return (cx, cy, rx, ry, math.degrees(ang))


def _split_polygon_by_chord(
    poly: List[Point], v_idx: int, edge_idx: int, hit_pt: Point, u_param: float
) -> Optional[Tuple[List[Point], List[Point]]]:
    n = len(poly)
    if edge_idx == v_idx or (edge_idx + 1) % n == v_idx:
        return None

    snap_j: Optional[int] = None
    if u_param < 1e-3:
        snap_j = edge_idx
    elif u_param > 1.0 - 1e-3:
        snap_j = (edge_idx + 1) % n

    if snap_j is not None:
        if snap_j == v_idx or (snap_j - v_idx) % n in (1, n - 1):
            return None
        p1: List[Point] = []
        i = v_idx
        while True:
            p1.append(poly[i])
            if i == snap_j:
                break
            i = (i + 1) % n
        p2: List[Point] = []
        i = snap_j
        while True:
            p2.append(poly[i])
            if i == v_idx:
                break
            i = (i + 1) % n
    else:
        p1 = []
        i = v_idx
        while True:
            p1.append(poly[i])
            if i == edge_idx:
                p1.append(hit_pt)
                break
            i = (i + 1) % n
        p2 = [hit_pt]
        i = (edge_idx + 1) % n
        while True:
            p2.append(poly[i])
            if i == v_idx:
                break
            i = (i + 1) % n

    p1 = remove_collinear(p1, eps=1e-4)
    p2 = remove_collinear(p2, eps=1e-4)
    if len(p1) < 3 or len(p2) < 3:
        return None
    if polygon_signed_area(p1) <= 1.0 or polygon_signed_area(p2) <= 1.0:
        return None
    return (p1, p2)


def _reflex_partition(poly: List[Point], para_tol: float, depth: int = 0) -> List[List[Point]]:
    poly = _ensure_cw(remove_collinear(poly, eps=1e-4))
    n = len(poly)
    if n <= 4 or n > 120 or depth > 35:
        return [poly]

    reflex = [i for i in range(n) if _cross(poly[(i - 1) % n], poly[i], poly[(i + 1) % n]) < -1e-2]
    if not reflex:
        return [poly]

    best_split: Optional[Tuple[List[Point], List[Point]]] = None
    best_score = -1e9

    for r_idx in reflex:
        v = poly[r_idx]
        v_prev = poly[(r_idx - 1) % n]
        v_next = poly[(r_idx + 1) % n]

        for src in (v_prev, v_next):
            dx, dy = v[0] - src[0], v[1] - src[1]
            ln = math.hypot(dx, dy)
            if ln < 1e-6:
                continue
            direction = (dx / ln, dy / ln)

            best_t = float("inf")
            best_hit = None
            for e_idx in range(n):
                if e_idx == r_idx or (e_idx + 1) % n == r_idx:
                    continue
                res = _ray_segment_intersection(v, direction, poly[e_idx], poly[(e_idx + 1) % n])
                if res is not None and res[0] < best_t:
                    best_t = res[0]
                    best_hit = (e_idx, res[1], res[2])

            if best_hit is None:
                continue
            e_idx, u_param, hit_pt = best_hit
            mid = ((v[0] + hit_pt[0]) * 0.5, (v[1] + hit_pt[1]) * 0.5)
            if not _point_in_polygon(mid, poly):
                continue

            split = _split_polygon_by_chord(poly, r_idx, e_idx, hit_pt, u_param)
            if split is None:
                continue
            p1, p2 = split

            r1 = sum(1 for i in range(len(p1)) if _cross(p1[(i - 1) % len(p1)], p1[i], p1[(i + 1) % len(p1)]) < -1e-2)
            r2 = sum(1 for i in range(len(p2)) if _cross(p2[(i - 1) % len(p2)], p2[i], p2[(i + 1) % len(p2)]) < -1e-2)
            reflex_reduced = len(reflex) - (r1 + r2)

            score = reflex_reduced * 100.0 - best_t * 0.05
            if _is_parallelogram(p1, para_tol) or len(p1) == 3:
                score += 65.0
            if _is_parallelogram(p2, para_tol) or len(p2) == 3:
                score += 65.0
            if r1 == 0:
                score += 20.0
            if r2 == 0:
                score += 20.0
            if u_param < 1e-3 and e_idx in reflex:
                score += 50.0
            elif u_param > 1.0 - 1e-3 and ((e_idx + 1) % n) in reflex:
                score += 50.0

            if score > best_score:
                best_score = score
                best_split = split

    if best_split is not None and best_score > 0:
        return _reflex_partition(best_split[0], para_tol, depth + 1) + _reflex_partition(
            best_split[1], para_tol, depth + 1
        )
    return [poly]


def ear_clip_triangulate(poly: Sequence[Point], *, preserve_bridges: bool = False) -> List[Tuple[Point, Point, Point]]:
    pts = list(poly) if preserve_bridges else _ensure_cw(remove_collinear(list(poly), eps=1e-5))
    if len(pts) < 3:
        return []
    if len(pts) == 3:
        return [(pts[0], pts[1], pts[2])]

    tris: List[Tuple[Point, Point, Point]] = []
    guard = len(pts) * 4 + 20
    greedy_quality = len(pts) <= 120
    while len(pts) > 3 and guard > 0:
        guard -= 1
        n = len(pts)
        reflex_idx = [
            j for j in range(n) if _cross(pts[(j - 1) % n], pts[j], pts[(j + 1) % n]) <= 1e-6
        ]
        best_ear = -1
        best_quality = -1.0
        for i in range(n):
            a = pts[(i - 1) % n]
            b = pts[i]
            c = pts[(i + 1) % n]
            area2 = _cross(a, b, c)
            if area2 <= 1e-6:
                continue
            mnx = min(a[0], b[0], c[0]) - 1e-6
            mxx = max(a[0], b[0], c[0]) + 1e-6
            mny = min(a[1], b[1], c[1]) - 1e-6
            mxy = max(a[1], b[1], c[1]) + 1e-6
            im1 = (i - 1) % n
            ip1 = (i + 1) % n
            has_inside = False
            for j in reflex_idx:
                if j == i or j == im1 or j == ip1:
                    continue
                pj = pts[j]
                if pj[0] < mnx or pj[0] > mxx or pj[1] < mny or pj[1] > mxy:
                    continue
                if pj == a or pj == b or pj == c:
                    continue
                if _point_in_triangle(pj, a, b, c):
                    has_inside = True
                    break
            if has_inside:
                continue
            if not greedy_quality:
                best_ear = i
                break
            perim = _dist(a, b) + _dist(b, c) + _dist(c, a)
            quality = area2 / (perim * perim + 1e-9)
            if quality > best_quality:
                best_quality = quality
                best_ear = i
        if best_ear == -1:
            removed = False
            for i in range(n):
                a, b, c = pts[(i - 1) % n], pts[i], pts[(i + 1) % n]
                if abs(_cross(a, b, c)) <= 1e-5:
                    pts.pop(i)
                    removed = True
                    break
            if removed:
                continue
            best_ear = max(range(n), key=lambda i: _cross(pts[(i - 1) % n], pts[i], pts[(i + 1) % n]))
        a = pts[(best_ear - 1) % n]
        b = pts[best_ear]
        c = pts[(best_ear + 1) % n]
        if _cross(a, b, c) > 1e-5:
            tris.append((a, b, c))
        pts.pop(best_ear)

    if len(pts) == 3 and _cross(pts[0], pts[1], pts[2]) > 1e-5:
        tris.append((pts[0], pts[1], pts[2]))
    return tris


def bridge_holes_into_outer(outer: List[Point], holes: List[List[Point]]) -> List[Point]:
    poly = _ensure_cw(list(outer))
    hole_items = []
    for h in holes:
        hc = list(reversed(_ensure_cw(h)))
        max_i = max(range(len(hc)), key=lambda i: (hc[i][0], -hc[i][1]))
        hole_items.append((hc[max_i][0], max_i, hc))
    hole_items.sort(key=lambda item: item[0], reverse=True)

    for _mx, h_idx, hole in hole_items:
        m = hole[h_idx]
        n = len(poly)
        best_x = float("inf")
        hit_edge = -1
        hit_pt: Optional[Point] = None
        for i in range(n):
            a = poly[i]
            b = poly[(i + 1) % n]
            if (a[1] <= m[1] < b[1]) or (b[1] <= m[1] < a[1]):
                if abs(b[1] - a[1]) < 1e-12:
                    continue
                t = (m[1] - a[1]) / (b[1] - a[1])
                ix = a[0] + t * (b[0] - a[0])
                if ix >= m[0] - 1e-6 and ix < best_x:
                    best_x = ix
                    hit_edge = i
                    hit_pt = (ix, m[1])

        best_v = -1
        if hit_edge != -1 and hit_pt is not None:
            a_i = hit_edge
            b_i = (hit_edge + 1) % n
            p_idx = a_i if poly[a_i][0] >= poly[b_i][0] else b_i
            p_pt = poly[p_idx]
            best_v = p_idx
            best_angle = float("inf")
            for i in range(n):
                if i == p_idx:
                    continue
                v = poly[i]
                if v == m or v == p_pt:
                    continue
                if _cross(poly[(i - 1) % n], v, poly[(i + 1) % n]) >= 0:
                    continue
                if _point_in_triangle(v, m, hit_pt, p_pt):
                    ang = abs(math.atan2(v[1] - m[1], v[0] - m[0]))
                    if ang < best_angle or (abs(ang - best_angle) < 1e-6 and _dist(m, v) < _dist(m, poly[best_v])):
                        best_angle = ang
                        best_v = i

        if best_v == -1:
            best_d = float("inf")
            for i in range(n):
                v = poly[i]
                mid = ((m[0] + v[0]) * 0.5, (m[1] + v[1]) * 0.5)
                if not _point_in_polygon(mid, poly) or _point_in_polygon(mid, hole):
                    continue
                ok = True
                for j in range(n):
                    j2 = (j + 1) % n
                    if j == i or j2 == i:
                        continue
                    if _segments_properly_intersect(m, v, poly[j], poly[j2]):
                        ok = False
                        break
                if ok:
                    d = _dist(m, v)
                    if d < best_d:
                        best_d = d
                        best_v = i
        if best_v == -1:
            best_v = min(range(n), key=lambda i: _dist(m, poly[i]))

        rotated_hole = hole[h_idx:] + hole[:h_idx]
        poly = poly[: best_v + 1] + rotated_hole + [rotated_hole[0], poly[best_v]] + poly[best_v + 1 :]

    return poly


def _tri_quality(a: Point, b: Point, c: Point) -> float:
    area2 = abs(_cross(a, b, c))
    if area2 <= 1e-6:
        return 0.0
    p = _dist(a, b) + _dist(b, c) + _dist(c, a)
    return area2 / (p * p + 1e-9)


def _try_fit_extended_primitive(
    outer_fh6: List[Point],
    holes_fh6: List[List[Point]],
    color: RGBA,
) -> Optional[FH6Shape]:
    """
    Match a polygon (solid or single-hole) against FH6 Paint Studio's measured native
    Primitives (105..138): Hexagon, Octagon, Rounded Square, 5-Point Star, Half-Disk,
    Square Outline, Ring, Rounded Square Outline, Quarter-Disk, Crescent-C, Pentagon,
    Concave Fillet. Verified by exact 64x64 raster IoU (>=0.955 solid / >=0.945 hollow).
    """
    masks = _load_extended_masks()
    if not masks or len(outer_fh6) < 5 or len(holes_fh6) > 1:
        return None

    is_hollow = len(holes_fh6) == 1
    outer_area = abs(polygon_signed_area(outer_fh6))
    if outer_area < 25.0:
        return None
    hole_area = abs(polygon_signed_area(holes_fh6[0])) if is_hollow else 0.0
    net_area = outer_area - hole_area
    if net_area < 15.0:
        return None

    # Compute PCA major axis of outer contour
    xs = [p[0] for p in outer_fh6]
    ys = [p[1] for p in outer_fh6]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    pca_deg = math.degrees(0.5 * math.atan2(2.0 * sxy, sxx - syy))

    # Build candidate angles (deduplicated within 3 deg)
    raw_angles = [0.0, 90.0, 180.0, 270.0, pca_deg, pca_deg + 90.0, pca_deg + 180.0, pca_deg + 270.0]
    if not is_hollow:
        raw_angles.extend([45.0, 135.0, 225.0, 315.0, pca_deg + 45.0, pca_deg - 45.0])
    cand_angles: List[float] = []
    for a in raw_angles:
        am = a % 360.0
        if all(min(abs(am - b), 360.0 - abs(am - b)) > 3.0 for b in cand_angles):
            cand_angles.append(am)

    # Filter candidate shapes by hollow/solid and fill-ratio band
    candidates = [m for m in masks.values() if m["hollow"] == is_hollow]
    if not candidates:
        return None

    best_iou = 0.0
    best_shape: Optional[FH6Shape] = None
    min_iou = 0.945 if is_hollow else 0.955

    for ang_deg in cand_angles:
        rad = math.radians(ang_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        # Rotate polygon into shape-local frame (u, v)
        u_pts = [((p[0] - mx) * ca + (p[1] - my) * sa, -(p[0] - mx) * sa + (p[1] - my) * ca) for p in outer_fh6]
        us = [q[0] for q in u_pts]
        vs = [q[1] for q in u_pts]
        min_u, max_u = min(us), max(us)
        min_v, max_v = min(vs), max(vs)
        bw = max_u - min_u
        bh = max_v - min_v
        if bw < 4.0 or bh < 4.0:
            continue
        box_fill = net_area / (bw * bh)

        # Quick fill-ratio filter before rasterizing
        plausible = [m for m in candidates if abs(box_fill - m["fill_ratio"]) <= 0.11]
        if not plausible:
            continue

        # Rasterize rotated polygon (and hole if hollow) onto 64x64 grid matching template bbox
        im = Image.new("L", (64, 64), 0)
        dr = ImageDraw.Draw(im)
        sx_grid = 63.0 / bw
        sy_grid = 63.0 / bh
        dr.polygon([((u - min_u) * sx_grid, (v - min_v) * sy_grid) for u, v in u_pts], fill=255)
        if is_hollow:
            h_pts = [((p[0] - mx) * ca + (p[1] - my) * sa, -(p[0] - mx) * sa + (p[1] - my) * ca) for p in holes_fh6[0]]
            dr.polygon([((u - min_u) * sx_grid, (v - min_v) * sy_grid) for u, v in h_pts], fill=0)
        poly_bits = bytes(1 if v >= 128 else 0 for v in im.tobytes())

        cu = 0.5 * (min_u + max_u)
        cv = 0.5 * (min_v + max_v)
        cx = mx + cu * ca - cv * sa
        cy = my + cu * sa + cv * ca

        for m in plausible:
            t_bits = m["mask_bits"]
            inter = 0
            union = 0
            for pb, tb in zip(poly_bits, t_bits):
                if pb and tb:
                    inter += 1
                    union += 1
                elif pb or tb:
                    union += 1
            if union == 0:
                continue
            iou = inter / union
            # Guard Rounded Square (107) so it never steals sharp-cornered rectangles from Square (101)
            if m["word"] == PRIM_ROUNDED_SQUARE:
                sq_iou = sum(poly_bits) / len(poly_bits)
                if iou < 0.975 or iou <= sq_iou + 0.012:
                    continue
            if iou >= min_iou and iou > best_iou:
                # Verify reasonable aspect ratio (avoid extreme distortion on rings/stars/outlines)
                sx_fh6 = bw / m["alpha_w"]
                sy_fh6 = bh / m["alpha_h"]
                if sx_fh6 < 1e-4 or sy_fh6 < 1e-4:
                    continue
                if m["word"] in (PRIM_SQUARE_OUTLINE, PRIM_RING, PRIM_ROUNDED_SQUARE_OUTLINE):
                    ar = max(sx_fh6, sy_fh6) / min(sx_fh6, sy_fh6)
                    if ar > 1.85:
                        continue
                best_iou = iou
                rot_fh6 = (-ang_deg) % 360.0
                if abs(rot_fh6 - 360.0) < 1e-4:
                    rot_fh6 = 0.0
                best_shape = FH6Shape(
                    word=m["word"],
                    x=cx,
                    y=-cy,
                    sx=sx_fh6,
                    sy=sy_fh6,
                    rotation=rot_fh6,
                    skew=0.0,
                    color=color,
                )

    return best_shape


def _point_in_component(pt: Point, outer: Sequence[Point], holes: Sequence[Sequence[Point]]) -> bool:
    if not _point_in_polygon(pt, outer):
        return False
    for hl in holes:
        if _point_in_polygon(pt, hl):
            return False
    return True


def _dilate_triangle_seams(
    tri: Tuple[Point, Point, Point],
    outer: Sequence[Point],
    holes: Sequence[Sequence[Point]],
    inner_d: float = SEAM_TUCK_FH6,
    outer_d: float = 0.0,
) -> Tuple[Point, Point, Point]:
    """
    Expand internal seam edges of a triangle outward into its same-color neighbors
    by `inner_d` FH6 units while keeping outer/hole silhouette edges razor-sharp (`outer_d=0`).
    Any shifted vertex that would step outside the component polygon is clamped to <= 0.35 FH6 units
    so corners never spike or bloat while internal seams still overlap solidly (0 gaps!).
    """
    pts = list(tri)
    if _cross(pts[0], pts[1], pts[2]) < 0:
        pts = [pts[0], pts[2], pts[1]]
    p0, p1, p2 = pts
    area2 = abs(_cross(p0, p1, p2))
    max_e = max(_dist(p0, p1), _dist(p1, p2), _dist(p2, p0))
    if area2 < 1e-3 or max_e < 1e-5:
        return tri
    alt = area2 / max_e
    cap_in = min(inner_d, max(0.18, alt * 0.22))
    cap_out = min(outer_d, max(0.0, alt * 0.05))

    lines = []
    edge_is_internal = []
    for k in range(3):
        a = pts[k]
        b = pts[(k + 1) % 3]
        dx, dy = b[0] - a[0], b[1] - a[1]
        ln = math.hypot(dx, dy)
        if ln < 1e-6:
            return tri
        nx, ny = dy / ln, -dx / ln
        opp = pts[(k + 2) % 3]
        if (opp[0] - a[0]) * nx + (opp[1] - a[1]) * ny > 0:
            nx, ny = -nx, -ny
        mid = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
        probe = (mid[0] + nx * 0.35, mid[1] + ny * 0.35)
        is_internal = _point_in_component(probe, outer, holes)
        edge_is_internal.append(is_internal)
        d = cap_in if is_internal else cap_out
        ax, ay = a[0] + nx * d, a[1] + ny * d
        c_val = -(nx * ax + ny * ay)
        lines.append((nx, ny, c_val))

    if not any(edge_is_internal):
        return tri

    new_pts: List[Point] = []
    for k in range(3):
        orig = pts[k]
        prev_in = edge_is_internal[(k - 1) % 3]
        curr_in = edge_is_internal[k]
        if not prev_in and not curr_in:
            new_pts.append(orig)
            continue
        a1, b1, c1 = lines[(k - 1) % 3]
        a2, b2, c2 = lines[k]
        det = a1 * b2 - a2 * b1
        if abs(det) > 1e-4:
            ix = (b1 * c2 - b2 * c1) / det
            iy = (c1 * a2 - c2 * a1) / det
            shift = math.hypot(ix - orig[0], iy - orig[1])
            inside = _point_in_component((ix, iy), outer, holes)
            max_allowed = cap_in * 1.6 if inside else min(0.32, cap_in * 0.6)
            if shift <= max_allowed:
                new_pts.append((ix, iy))
            else:
                ux = (ix - orig[0]) / shift
                uy = (iy - orig[1]) / shift
                new_pts.append((orig[0] + ux * max_allowed, orig[1] + uy * max_allowed))
        else:
            new_pts.append(orig)
    return (new_pts[0], new_pts[1], new_pts[2])


def _dilate_quad_seams(
    quad: List[Point],
    outer: Sequence[Point],
    holes: Sequence[Sequence[Point]],
    inner_d: float = SEAM_TUCK_FH6,
    outer_d: float = 0.0,
) -> List[Point]:
    """Expand ONLY internal edges of a parallelogram outward into same-color neighbors."""
    q = _ensure_cw(list(quad))
    if len(q) != 4:
        return q
    shifts = []
    any_internal = False
    for k in range(4):
        a, b = q[k], q[(k + 1) % 4]
        dx, dy = b[0] - a[0], b[1] - a[1]
        ln = math.hypot(dx, dy)
        if ln < 1e-6:
            return q
        nx, ny = dy / ln, -dx / ln
        opp = q[(k + 2) % 4]
        if (opp[0] - a[0]) * nx + (opp[1] - a[1]) * ny > 0:
            nx, ny = -nx, -ny
        mid = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
        probe = (mid[0] + nx * 0.35, mid[1] + ny * 0.35)
        perp_w = abs((opp[0] - a[0]) * nx + (opp[1] - a[1]) * ny)
        is_internal = _point_in_component(probe, outer, holes)
        if is_internal:
            any_internal = True
        d = min(inner_d, max(0.18, perp_w * 0.22)) if is_internal else min(outer_d, max(0.0, perp_w * 0.05))
        shifts.append((nx, ny, d))

    if not any_internal:
        return q

    lines = []
    for k in range(4):
        nx, ny, d = shifts[k]
        a = q[k]
        ax, ay = a[0] + nx * d, a[1] + ny * d
        lines.append((nx, ny, -(nx * ax + ny * ay)))

    out_q: List[Point] = []
    for k in range(4):
        a1, b1, c1 = lines[(k - 1) % 4]
        a2, b2, c2 = lines[k]
        det = a1 * b2 - a2 * b1
        if abs(det) > 1e-4:
            ix = (b1 * c2 - b2 * c1) / det
            iy = (c1 * a2 - c2 * a1) / det
            if math.hypot(ix - q[k][0], iy - q[k][1]) <= 1.2:
                out_q.append((ix, iy))
                continue
        out_q.append(q[k])
    return out_q


def merge_triangles_to_shapes(
    tris: List[Tuple[Point, Point, Point]],
    color: RGBA,
    para_tol: float,
    max_skew: float = MAX_SAFE_SKEW,
    min_alt: float = 0.55,
    *,
    outer_ref: Optional[Sequence[Point]] = None,
    holes_ref: Sequence[Sequence[Point]] = (),
    seam_tuck: float = SEAM_TUCK_FH6,
) -> List[FH6Shape]:
    """
    1) Run a fast Delaunay-like edge-flip pass to eliminate skinny needles & expose parallelograms.
    2) Greedily pair adjacent triangles forming a parallelogram into 1 Square (101).
    3) Apply internal-edge-only seam dilation so adjacent shapes overlap cleanly in FH6 (0 gaps!).
    4) Emit each remaining triangle as 1 Triangle (103) or Right Triangle (104).
    """
    def qpt(p: Point) -> Tuple[int, int]:
        return (int(round(p[0] * 100)), int(round(p[1] * 100)))

    tris = list(tris)

    # Edge-flip pass (max 2 sweeps) to improve triangle quality before merging
    if 2 <= len(tris) <= 400:
        for _sweep in range(2):
            flipped_any = False
            edge_map: Dict[Tuple[Tuple[int, int], Tuple[int, int]], List[int]] = {}
            for idx, tri in enumerate(tris):
                for k in range(3):
                    u = qpt(tri[k])
                    v = qpt(tri[(k + 1) % 3])
                    ek = (u, v) if u < v else (v, u)
                    edge_map.setdefault(ek, []).append(idx)
            touched = set()
            for idxs in edge_map.values():
                if len(idxs) != 2:
                    continue
                i, j = idxs
                if i in touched or j in touched:
                    continue
                t1, t2 = tris[i], tris[j]
                q1 = [qpt(p) for p in t1]
                q2 = [qpt(p) for p in t2]
                shared = set(q1) & set(q2)
                if len(shared) != 2:
                    continue
                u_idx = next(k for k in range(3) if q1[k] not in shared)
                opp1 = t1[u_idx]
                s_a = t1[(u_idx + 1) % 3]
                s_b = t1[(u_idx + 2) % 3]
                opp2 = next(p for p, qp in zip(t2, q2) if qp not in shared)
                quad = [opp1, s_a, opp2, s_b]
                if not _is_convex_cw(quad, eps=1e-3):
                    continue
                if _is_parallelogram(quad, para_tol):
                    continue  # Already a parallelogram; no flip needed
                old_min = min(_tri_quality(*t1), _tri_quality(*t2))
                nt1 = (opp1, s_a, opp2)
                nt2 = (opp1, opp2, s_b)
                new_min = min(_tri_quality(*nt1), _tri_quality(*nt2))
                if new_min > old_min * 1.25:
                    tris[i] = nt1
                    tris[j] = nt2
                    touched.add(i)
                    touched.add(j)
                    flipped_any = True
            if not flipped_any:
                break

    edge_map = {}
    for idx, tri in enumerate(tris):
        for k in range(3):
            u = qpt(tri[k])
            v = qpt(tri[(k + 1) % 3])
            ek = (u, v) if u < v else (v, u)
            edge_map.setdefault(ek, []).append(idx)

    pairs: List[Tuple[float, int, int, FH6Shape]] = []
    for idxs in edge_map.values():
        if len(idxs) != 2:
            continue
        i, j = idxs
        t1, t2 = tris[i], tris[j]
        q1 = [qpt(p) for p in t1]
        q2 = [qpt(p) for p in t2]
        shared = set(q1) & set(q2)
        if len(shared) != 2:
            continue
        u_idx = next(k for k in range(3) if q1[k] not in shared)
        opp1 = t1[u_idx]
        s_a = t1[(u_idx + 1) % 3]
        s_b = t1[(u_idx + 2) % 3]
        opp2 = next(p for p, qp in zip(t2, q2) if qp not in shared)
        quad = [opp1, s_a, opp2, s_b]
        if _is_parallelogram(quad, para_tol):
            if outer_ref is not None and seam_tuck > 0.0:
                q_fit = _dilate_quad_seams(quad, outer_ref, holes_ref, inner_d=seam_tuck)
            else:
                q_fit = quad
            sh = make_parallelogram_shape(q_fit[0], q_fit[1], q_fit[2], q_fit[3], color, max_skew=max_skew)
            if sh is not None:
                pairs.append((abs(polygon_signed_area(quad)), i, j, sh))

    pairs.sort(key=lambda item: item[0], reverse=True)
    used = [False] * len(tris)
    shapes: List[FH6Shape] = []
    for _area, i, j, sh in pairs:
        if not used[i] and not used[j]:
            used[i] = True
            used[j] = True
            shapes.append(sh)

    for idx, tri in enumerate(tris):
        if not used[idx]:
            if outer_ref is not None and seam_tuck > 0.0:
                t_fit = _dilate_triangle_seams(tri, outer_ref, holes_ref, inner_d=seam_tuck)
            else:
                t_fit = tri
            shapes.extend(make_triangle_shapes(t_fit[0], t_fit[1], t_fit[2], color, max_skew=max_skew, min_alt=min_alt))

    return shapes


def decompose_simple_polygon(
    poly: List[Point],
    color: RGBA,
    para_tol: float,
    max_skew: float = MAX_SAFE_SKEW,
    min_alt: float = 0.55,
    *,
    seam_tuck: float = SEAM_TUCK_FH6,
    use_extended_shapes: bool = True,
) -> List[FH6Shape]:
    poly = _ensure_cw(remove_collinear(poly, eps=1e-4))
    if len(poly) < 3 or abs(polygon_signed_area(poly)) < 1.0:
        return []

    if len(poly) == 3:
        return make_triangle_shapes(poly[0], poly[1], poly[2], color, max_skew=max_skew, min_alt=min_alt)
    if len(poly) == 4 and _is_parallelogram(poly, para_tol):
        sh = make_parallelogram_shape(poly[0], poly[1], poly[2], poly[3], color, max_skew=max_skew)
        if sh is not None:
            return [sh]
    ell = _try_fit_ellipse(poly)
    if ell is not None:
        return [make_ellipse_shape(*ell, color)]
    if use_extended_shapes:
        ext = _try_fit_extended_primitive(poly, [], color)
        if ext is not None:
            return [ext]

    pieces = _reflex_partition(poly, para_tol)
    is_multi = len(pieces) > 1
    shapes: List[FH6Shape] = []
    for piece in pieces:
        piece = _ensure_cw(remove_collinear(piece, eps=1e-4))
        if len(piece) < 3 or abs(polygon_signed_area(piece)) < 1.0:
            continue
        if len(piece) == 3:
            t_fit = _dilate_triangle_seams(tuple(piece), poly, (), inner_d=seam_tuck) if (is_multi and seam_tuck > 0.0) else tuple(piece)
            shapes.extend(make_triangle_shapes(t_fit[0], t_fit[1], t_fit[2], color, max_skew=max_skew, min_alt=min_alt))
            continue
        if len(piece) == 4 and _is_parallelogram(piece, para_tol):
            q_fit = _dilate_quad_seams(piece, poly, (), inner_d=seam_tuck) if (is_multi and seam_tuck > 0.0) else piece
            sh = make_parallelogram_shape(q_fit[0], q_fit[1], q_fit[2], q_fit[3], color, max_skew=max_skew)
            if sh is not None:
                shapes.append(sh)
                continue
        ell_p = _try_fit_ellipse(piece)
        if ell_p is not None and not is_multi:
            shapes.append(make_ellipse_shape(*ell_p, color))
            continue
        if use_extended_shapes and not is_multi:
            ext_p = _try_fit_extended_primitive(piece, [], color)
            if ext_p is not None:
                shapes.append(ext_p)
                continue
        tris = ear_clip_triangulate(piece)
        shapes.extend(
            merge_triangles_to_shapes(
                tris,
                color,
                para_tol,
                max_skew=max_skew,
                min_alt=min_alt,
                outer_ref=poly,
                holes_ref=(),
                seam_tuck=seam_tuck if (is_multi or len(tris) > 1) else 0.0,
            )
        )

    return shapes


# ---------------------------------------------------------------------------
# Stage 5: Full Image-to-FH6 Conversion (with Binary-Search Budget Fit)
# ---------------------------------------------------------------------------
def convert_image_to_fh6(
    image_path: Path,
    *,
    max_dim: int = 1600,
    max_colors: int = 8,
    epsilon: float = 1.6,
    vw_area: float = 3.0,
    fh6_width: float = 960.0,
    merge_dist: float = 38.0,
    max_skew: float = MAX_SAFE_SKEW,
    min_component_px: int = 20,
    min_tri_alt: float = 0.55,
    max_layers: int = 1000,
    drop_trademarks: bool = True,
    use_v4: bool = True,
) -> Tuple[List[FH6Shape], dict]:
    _v4_engine.init_v4_catalog(sys.modules[__name__])
    im = Image.open(image_path).convert("RGBA")
    bbox = im.getbbox()
    if bbox is None:
        raise ValueError(f"Image is completely transparent: {image_path}")
    crop = im.crop(bbox)
    orig_w, orig_h = crop.size

    # Standardize source resolution: ENLARGE small or thin-banner images to a crisp working size
    # (max_dim=1600 standard, or up to 2000px if short side < 280px) so curves & fine details are distinguishable!
    max_side = max(orig_w, orig_h)
    min_side = min(orig_w, orig_h)
    if max_side < max_dim:
        scale_work = float(max_dim) / float(max_side)
    elif max_side > max_dim:
        scale_work = float(max_dim) / float(max_side)
    else:
        scale_work = 1.0
    if min_side * scale_work < 280.0 and max_side * scale_work < 2000.0:
        scale_work = min(2000.0 / float(max_side), 280.0 / float(max(1, min_side)))

    work_w = max(8, int(round(orig_w * scale_work)))
    work_h = max(8, int(round(orig_h * scale_work)))
    if (work_w, work_h) != (orig_w, orig_h):
        work_im = crop.resize((work_w, work_h), Image.Resampling.LANCZOS)
        if scale_work > 1.08:
            # Gentle edge-preserving clarity on enlarged small logos (keeps RGB + alpha razor-sharp!)
            rgb = work_im.convert("RGB").filter(ImageFilter.UnsharpMask(radius=1.0, percent=65, threshold=4))
            a_ch = work_im.getchannel("A")
            work_im = Image.merge("RGBA", (*rgb.split(), a_ch))
    else:
        work_im = crop

    coord_scale = fh6_width / float(work_w)
    half_w = work_w * 0.5
    half_h = work_h * 0.5

    def to_fh6_screen(pt: Point) -> Point:
        return ((pt[0] - half_w) * coord_scale, (pt[1] - half_h) * coord_scale)

    def trace_v4_entries(cur_max_colors: int, cur_merge_dist: float, cur_min_comp: int):
        label_grid, pal = quantize_flat_colors(work_im, max_colors=cur_max_colors, merge_dist=cur_merge_dist)
        components, _ = build_component_tree(label_grid)
        children_by_parent: Dict[int, List[Component]] = {}
        comp_by_id: Dict[int, Component] = {c.cid: c for c in components}
        for comp in components:
            if comp.parent_cid >= 0:
                children_by_parent.setdefault(comp.parent_cid, []).append(comp)

        opaque_comps = [c for c in components if c.color_idx >= 0 and len(c.pixels) >= cur_min_comp]
        entries = []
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
                    parent_col = pal[pcomp.color_idx]
            entries.append((comp, filled, bb, parent_col))
        entries.sort(key=lambda item: (item[0].depth, -len(item[1])))
        return entries, pal

    def trace_regions(cur_max_colors: int, cur_merge_dist: float, cur_min_comp: int):
        label_grid, pal = quantize_flat_colors(work_im, max_colors=cur_max_colors, merge_dist=cur_merge_dist)
        components, _ = build_component_tree(label_grid)
        children_by_parent: Dict[int, List[Component]] = {}
        for comp in components:
            if comp.parent_cid >= 0:
                children_by_parent.setdefault(comp.parent_cid, []).append(comp)

        opaque_comps = [c for c in components if c.color_idx >= 0 and len(c.pixels) >= cur_min_comp]
        opaque_comps.sort(key=lambda c: (c.depth, -len(c.pixels)))

        traced: List[Tuple[RGBA, int, List[Point], List[List[Point]]]] = []
        for comp in opaque_comps:
            color = pal[comp.color_idx]
            filled_pixels = set(comp.pixels)
            stack = list(children_by_parent.get(comp.cid, []))
            while stack:
                ch = stack.pop()
                if ch.color_idx == -1 and ch.parent_cid == comp.cid:
                    if len(ch.pixels) < cur_min_comp:
                        filled_pixels.update(ch.pixels)
                    continue
                filled_pixels.update(ch.pixels)
                stack.extend(children_by_parent.get(ch.cid, []))

            loops = trace_binary_mask_contours(list(filled_pixels), work_w, work_h)
            outer_loops = [lp for lp in loops if polygon_signed_area(lp) > 0]
            hole_loops = [lp for lp in loops if polygon_signed_area(lp) < 0]
            for outer in outer_loops:
                matched_raw_holes = [hl for hl in hole_loops if _point_in_polygon(hl[0], outer)]
                traced.append((color, len(filled_pixels), outer, matched_raw_holes))
        return traced, pal

    def build_for_params(
        traced, cur_eps: float, cur_vw: float, cur_min_alt: float, min_region_area: int = 0, fast_abort_limit: int = 0
    ) -> Optional[List[FH6Shape]]:
        if use_v4:
            return _v4_engine.build_v4_shapes_from_regions(
                sys.modules[__name__],
                traced,
                palette,
                work_w,
                work_h,
                coord_scale,
                cur_eps=cur_eps,
                cur_vw=cur_vw,
                cur_min_alt=cur_min_alt,
                max_skew=max_skew,
                min_region_area=min_region_area,
                fast_abort_limit=fast_abort_limit,
                drop_trademarks=drop_trademarks,
                use_curve_cover=True,
            )
        # Legacy v3 path
        simplified_batch = []
        est_tris = 0
        for color, area_px, outer, raw_holes in traced:
            if area_px < min_region_area:
                continue
            simp_outer = simplify_closed_contour(outer, eps=cur_eps, vw_area=cur_vw)
            if len(simp_outer) < 3:
                continue
            matched_holes: List[List[Point]] = []
            h_verts = 0
            for hl in raw_holes:
                if abs(polygon_signed_area(hl)) < max(12.0, cur_vw * 1.2):
                    continue
                simp_h = simplify_closed_contour(hl, eps=cur_eps, vw_area=cur_vw)
                if len(simp_h) >= 3:
                    matched_holes.append([to_fh6_screen(p) for p in simp_h])
                    h_verts += len(simp_h) + 2
            est_tris += max(1, len(simp_outer) + h_verts - 2)
            if fast_abort_limit > 0 and est_tris > int(fast_abort_limit * 1.9):
                return None
            simplified_batch.append((color, [to_fh6_screen(p) for p in simp_outer], matched_holes))

        para_tol_fh6 = min(1.15, max(0.45, cur_eps * 0.65) * coord_scale)
        shapes_out: List[FH6Shape] = []
        for color, outer_fh6, matched_holes in simplified_batch:
            if matched_holes:
                ext_h = _try_fit_extended_primitive(outer_fh6, matched_holes, color)
                if ext_h is not None:
                    shapes_out.append(ext_h)
                    continue
                bridged = bridge_holes_into_outer(outer_fh6, matched_holes)
                tris = ear_clip_triangulate(bridged, preserve_bridges=True)
                shapes_out.extend(
                    merge_triangles_to_shapes(
                        tris,
                        color,
                        para_tol_fh6,
                        max_skew=max_skew,
                        min_alt=cur_min_alt,
                        outer_ref=outer_fh6,
                        holes_ref=matched_holes,
                        seam_tuck=SEAM_TUCK_FH6,
                    )
                )
            else:
                shapes_out.extend(
                    decompose_simple_polygon(
                        outer_fh6,
                        color,
                        para_tol_fh6,
                        max_skew=max_skew,
                        min_alt=cur_min_alt,
                        seam_tuck=SEAM_TUCK_FH6,
                        use_extended_shapes=True,
                    )
                )
        return shapes_out

    tracer = trace_v4_entries if use_v4 else trace_regions
    traced_regions, palette = tracer(max_colors, merge_dist, min_component_px)
    used_eps = float(epsilon)
    used_vw = float(vw_area)
    all_shapes = build_for_params(traced_regions, used_eps, used_vw, min_tri_alt, fast_abort_limit=max_layers)

    # Binary-search minimum simplification factor that fits cleanly within max_layers
    if max_layers > 0 and (all_shapes is None or len(all_shapes) > max_layers):
        lo = 1.0
        hi = 1.7
        best_shapes: Optional[List[FH6Shape]] = None
        best_factor = 1.0

        def eval_factor(f: float) -> Optional[List[FH6Shape]]:
            cur_e = epsilon * f
            cur_v = max(vw_area, 3.0) * (f ** 1.8)
            cur_a = min_tri_alt * (f ** 0.5)
            min_reg = int(min_component_px * (f ** 1.5)) if f > 2.2 else 0
            return build_for_params(traced_regions, cur_e, cur_v, cur_a, min_region_area=min_reg, fast_abort_limit=max_layers)

        found_fit = False
        for _ in range(10):
            cand = eval_factor(hi)
            if cand is not None and len(cand) <= max_layers:
                best_shapes = cand
                best_factor = hi
                found_fit = True
                break
            lo = hi
            hi *= 1.65

        if not found_fit and len(palette) > 3:
            traced_regions, palette = tracer(min(4, max_colors), merge_dist * 1.6, min_component_px * 2)
            lo = 1.0
            hi = 2.0
            for _ in range(9):
                cand = eval_factor(hi)
                if cand is not None and len(cand) <= max_layers:
                    best_shapes = cand
                    best_factor = hi
                    found_fit = True
                    break
                lo = hi
                hi *= 1.65

        if found_fit and best_shapes is not None:
            for _ in range(4):
                mid = 0.5 * (lo + hi)
                cand = eval_factor(mid)
                if cand is not None and len(cand) <= max_layers:
                    best_shapes = cand
                    best_factor = mid
                    hi = mid
                else:
                    lo = mid
            all_shapes = best_shapes
            used_eps = round(epsilon * best_factor, 2)
            used_vw = round(max(vw_area, 3.0) * (best_factor ** 1.8), 1)
        else:
            all_shapes = build_for_params(traced_regions, epsilon * hi, max(vw_area, 3.0) * (hi ** 1.8), min_tri_alt) or []
            if len(all_shapes) > max_layers:
                all_shapes = sorted(all_shapes, key=lambda s: abs(s.sx * s.sy), reverse=True)[:max_layers]
    elif all_shapes is None:
        all_shapes = []

    stats = {
        "source_size": (orig_w, orig_h),
        "work_size": (work_w, work_h),
        "fh6_size": (round(fh6_width, 2), round(work_h * coord_scale, 2)),
        "palette": palette,
        "total_shapes": len(all_shapes),
        "by_primitive": dict(Counter(PRIM_META[s.word][2] for s in all_shapes)),
        "max_abs_skew": round(max((abs(s.skew) for s in all_shapes), default=0.0), 4),
        "used_epsilon": used_eps,
        "used_vw_area": used_vw,
        "coord_scale": coord_scale,
        "work_image": work_im,
    }
    return all_shapes, stats


def render_fh6_preview(
    shapes: Sequence[FH6Shape],
    work_w: int,
    work_h: int,
    coord_scale: float,
    bg: RGBA = (32, 32, 32, 255),
) -> Image.Image:
    return _v4_engine.render_v4_preview(sys.modules[__name__], shapes, work_w, work_h, coord_scale, bg=bg)


def compute_match_score(source_im: Image.Image, rendered_im: Image.Image) -> dict:
    w, h = source_im.size
    sp = source_im.load()
    rp = rendered_im.load()
    total = 0
    exact_close = 0
    abs_err = 0.0
    for y in range(h):
        for x in range(w):
            sr, sg, sb, sa = sp[x, y]
            rr, rg, rb, ra = rp[x, y]
            if sa < 128 and ra < 128:
                continue
            total += 1
            if sa < 128 or ra < 128:
                abs_err += 255.0
                continue
            d = (abs(sr - rr) + abs(sg - rg) + abs(sb - rb)) / 3.0
            abs_err += d
            if d < 25.0:
                exact_close += 1
    return {
        "match_pct": round(100.0 * exact_close / max(1, total), 2),
        "mean_rgb_error": round(abs_err / max(1, total), 2),
    }


def save_fh6_json(shapes: Sequence[FH6Shape], out_path: Path, preset_name: str = "custom") -> None:
    _v4_engine.init_v4_catalog(sys.modules[__name__])
    payload = {
        "format": "fh6_typecode_json_v1",
        "generator": "fh6_decal_converter_v5_allshapes",
        "preset": preset_name,
        "shapes": [s.to_dict() for s in shapes],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert sponsor logo PNG/JPG/WEBP into layer-optimized FH6 multi-shape JSONs."
    )
    parser.add_argument("input", type=Path, help="Input image path (PNG, JPG, WEBP, BMP)")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output JSON path (single preset mode)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Root directory for Small/Medium/Large folders")
    parser.add_argument("--preset", choices=["small", "medium", "large", "all"], default="all",
                        help="Layer budget preset: small (<=120), medium (<=350), large (<=1000), or all (default: all)")
    parser.add_argument("--preview", type=Path, default=None, help="Save comparison preview PNG")
    parser.add_argument("--max-dim", type=int, default=1600, help="Working resolution max side (default: 1600)")
    parser.add_argument("--max-colors", type=int, default=None, help="Override max palette colors")
    parser.add_argument("--epsilon", type=float, default=None, help="Override base contour epsilon")
    parser.add_argument("--width", type=float, default=960.0, help="Target width in FH6 units (default: 960)")
    parser.add_argument("--merge-dist", type=float, default=None, help="Override RGB color cluster merge distance")
    parser.add_argument("--max-layers", type=int, default=None, help="Override max layer cap")
    parser.add_argument("--no-skew", action="store_true", help="Disable skew (use only 0-skew shapes)")
    args = parser.parse_args()

    max_skew = 0.0 if args.no_skew else MAX_SAFE_SKEW
    presets_to_run = ["large", "medium", "small"] if args.preset == "all" else [args.preset]

    rendered_rows = []
    work_im_ref = None

    for pname in presets_to_run:
        cfg = dict(SIZE_PRESETS[pname])
        if args.max_colors is not None:
            cfg["max_colors"] = args.max_colors
        if args.epsilon is not None:
            cfg["epsilon"] = args.epsilon
        if args.merge_dist is not None:
            cfg["merge_dist"] = args.merge_dist
        if args.max_layers is not None:
            cfg["max_layers"] = args.max_layers

        shapes, stats = convert_image_to_fh6(
            args.input,
            max_dim=args.max_dim,
            max_colors=cfg["max_colors"],
            epsilon=cfg["epsilon"],
            vw_area=cfg["vw_area"],
            fh6_width=args.width,
            merge_dist=cfg["merge_dist"],
            max_skew=max_skew,
            min_component_px=cfg["min_component_px"],
            min_tri_alt=cfg["min_tri_alt"],
            max_layers=cfg["max_layers"],
        )

        if args.output is not None and len(presets_to_run) == 1:
            out_path = args.output
        else:
            base_out = args.out_dir if args.out_dir is not None else args.input.parent
            label = PRESET_LABELS[pname]
            # Remove any stale previous layer-count version for this stem + tier
            if base_out.exists():
                prefix = f"{args.input.stem} ({label},"
                for old in base_out.iterdir():
                    if old.is_file() and old.name.startswith(prefix) and old.suffix.lower() == ".json":
                        old.unlink()
            out_path = base_out / preset_filename(args.input.stem, pname, len(shapes))

        save_fh6_json(shapes, out_path, preset_name=pname)
        work_im = stats.pop("work_image")
        if work_im_ref is None:
            work_im_ref = work_im
        work_w, work_h = stats["work_size"]
        rendered = render_fh6_preview(shapes, work_w, work_h, stats["coord_scale"], bg=(0, 0, 0, 0))
        metrics = compute_match_score(work_im, rendered)
        rendered_rows.append((pname, rendered, stats, metrics))

        print(
            f"[{pname.upper():6s}] {out_path.name:42s} | layers={stats['total_shapes']:4d}/{cfg['max_layers']:<4d} "
            f"| match={metrics['match_pct']:5.1f}% | eps={stats['used_epsilon']:<4.1f} | {stats['by_primitive']}"
        )

    if args.preview is not None and work_im_ref is not None:
        w, h = work_im_ref.size
        pad, label_h = 18, 24
        n_rows = 1 + len(rendered_rows)
        comp = Image.new("RGB", (w + pad * 2, n_rows * (h + label_h) + (n_rows + 1) * pad), (32, 32, 32))
        draw = ImageDraw.Draw(comp)
        bg_tile = Image.new("RGBA", (w, h), (48, 48, 48, 255))

        y_cur = pad
        draw.text((pad, y_cur), f"ORIGINAL: {args.input.name}", fill=(220, 220, 220))
        comp.paste(Image.alpha_composite(bg_tile, work_im_ref).convert("RGB"), (pad, y_cur + label_h))
        y_cur += h + label_h + pad

        for pname, rend, st, met in rendered_rows:
            draw.text(
                (pad, y_cur),
                f"{pname.upper()} — {st['total_shapes']} layers | match {met['match_pct']}% | {st['by_primitive']}",
                fill=(120, 235, 150),
            )
            comp.paste(Image.alpha_composite(bg_tile, rend).convert("RGB"), (pad, y_cur + label_h))
            y_cur += h + label_h + pad

        args.preview.parent.mkdir(parents=True, exist_ok=True)
        comp.save(args.preview)
        print(f"Preview PNG: {args.preview}")


if __name__ == "__main__":
    main()
