"""Forza Livery Lab by カゲヤマ — Full 1,400-Shape Native Forza Vector Catalog Loader.

Lazily loads exact 128x128 native Forza triangle meshes from:
  - <AppRoot>/assets/vector/shape_geometry.json.gz + shape_names.json
  - OR sibling ../Forza Livery Studio/assets/vector/

Renders crisp anti-aliased white-alpha PNG sprites on demand per folder (cached in memory)
so startup remains < 1 second while unlocking all 1,400 Xbox One / PC Forza vinyl shapes
across clean folders + all 12 Native Forza Font Families (exact vector glyphs).
"""
from __future__ import annotations

import base64
import gzip
import io
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

# Clean Forza folder definitions: (folder_id, display_label, hundred_buckets)
FORZA_FOLDERS: List[Tuple[str, str, List[int]]] = [
    ("Primitives",         "Primitives",         [100]),
    ("Stripes & Splits",   "Stripes & Splits",   [300]),
    ("Curves & Swirls",    "Curves & Swirls",    [2100, 2300]),
    ("Gradients & Trails", "Gradients & Trails", [200, 2200, 2400]),
    ("Racing & Flags",     "Racing & Flags",     [500]),
    ("Flames",             "Flames",             [600]),
    ("Tears & Rips",       "Tears & Rips",       [400]),
    ("Paint Splats",       "Paint Splats",       [700]),
    ("Tribals & Patterns", "Tribals & Patterns", [800]),
    ("Lightning",          "Lightning",          [900]),
    ("Animals & Icons",    "Animals & Icons",    [1000]),
]

FONT_BUCKETS = {1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000,
                2500, 2600, 2700, 2800, 2900, 3000, 3100, 3200, 3300, 3400, 3500, 3600, 3700, 3800}


class FullForzaCatalog:
    def __init__(self, app_root: Path):
        self.app_root = app_root
        self.loaded = False
        self.available = False
        self.shapes_geo: Dict[str, Dict] = {}
        self.shape_names: Dict[str, str] = {}
        self.valid_ids: List[int] = []
        self.sprite_cache: Dict[int, Dict] = {}
        self.vector_cache: Dict[int, Optional[List[List[List[float]]]]] = {}
        self.folder_map: Dict[str, List[int]] = {}
        self._vector_dir = self._find_vector_dir()
        self.available = self._vector_dir is not None

    def _find_vector_dir(self) -> Optional[Path]:
        cands = [
            self.app_root / "assets" / "vector",
            self.app_root.parent / "Forza Livery Studio" / "assets" / "vector",
            Path(r"D:\Forza Livery Tools\Forza Livery Studio\assets\vector"),
            Path(r"D:\Forza Livery Studio\assets\vector"),
        ]
        for c in cands:
            if (c / "shape_geometry.json.gz").exists() and (c / "shape_names.json").exists():
                return c
        return None

    def ensure_loaded(self) -> bool:
        if self.loaded:
            return self.available
        self.loaded = True
        if not self._vector_dir:
            self.available = False
            return False
        try:
            with gzip.open(self._vector_dir / "shape_geometry.json.gz", "rt", encoding="utf-8") as f:
                geo = json.load(f)
            raw_names = json.loads((self._vector_dir / "shape_names.json").read_text(encoding="utf-8"))
            self.shapes_geo = geo.get("shapes", {})
            for k, v in raw_names.items():
                self.shape_names[k] = v.get("name", f"Shape {k}") if isinstance(v, dict) else str(v)

            # Filter to Xbox One / PC Forza catalog (IDs < 10000)
            self.valid_ids = sorted(
                int(k) for k in self.shapes_geo.keys()
                if k.isdigit() and int(k) < 10000
            )
            by_bucket: Dict[int, List[int]] = {}
            for wid in self.valid_ids:
                b = (wid // 100) * 100
                by_bucket.setdefault(b, []).append(wid)

            for fid, _, buckets in FORZA_FOLDERS:
                ids: List[int] = []
                for b in buckets:
                    ids.extend(by_bucket.get(b, []))
                self.folder_map[fid] = ids
            self.available = True
        except Exception:
            self.available = False
        return self.available

    def get_folder_summary(self) -> List[Dict]:
        if not self.ensure_loaded():
            return []
        out = []
        for fid, label, _ in FORZA_FOLDERS:
            out.append({"id": fid, "label": label, "count": len(self.folder_map.get(fid, []))})
        return out

    def get_vector_contours(self, word: int) -> Optional[List[List[List[float]]]]:
        """Extract exact closed boundary polygon loops in Canvas2D local space (x, -y).

        Returns None for soft-alpha gradient shapes so the renderer falls back to
        their smooth alpha-gradient sprite. For all solid Forza vector shapes & fonts,
        cancels shared internal triangle edges so Canvas2D Path2D fills with zero seams
        at infinite resolution.
        """
        if word in self.vector_cache:
            return self.vector_cache[word]
        if not self.ensure_loaded():
            return None
        s = self.shapes_geo.get(str(word))
        if not s:
            self.vector_cache[word] = None
            return None
        verts = s.get("vertices") or []
        tris = s.get("triangles") or []
        if not verts or not tris:
            self.vector_cache[word] = None
            return None

        # Detect soft-alpha gradient shapes (let them use smooth gradient sprites)
        solid_tris = []
        for t in tris:
            if len(t) < 3:
                continue
            v0, v1, v2 = verts[t[0]], verts[t[1]], verts[t[2]]
            a0, a1, a2 = float(v0[2]), float(v1[2]), float(v2[2])
            if a0 <= 0.01 and a1 <= 0.01 and a2 <= 0.01:
                continue
            if a0 < 0.90 or a1 < 0.90 or a2 < 0.90:
                self.vector_cache[word] = None
                return None
            solid_tris.append((v0, v1, v2))

        if not solid_tris:
            self.vector_cache[word] = None
            return None

        # Quantize vertex coords to 0.01 to merge coincident shared vertices cleanly
        def qpt(v):
            return (round(float(v[0]), 2), round(-float(v[1]), 2))

        # Count directed boundary half-edges; cancel opposite pairs (internal edges)
        edge_counts: Dict[Tuple[Tuple[float, float], Tuple[float, float]], int] = {}
        for v0, v1, v2 in solid_tris:
            p0, p1, p2 = qpt(v0), qpt(v1), qpt(v2)
            # Ensure consistent CCW orientation in Canvas2D (x, -y) before edge cancellation
            area2 = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])
            if abs(area2) < 1e-4:
                continue
            tri_pts = (p0, p1, p2) if area2 > 0 else (p0, p2, p1)
            for a, b in ((tri_pts[0], tri_pts[1]), (tri_pts[1], tri_pts[2]), (tri_pts[2], tri_pts[0])):
                if a == b:
                    continue
                rev = (b, a)
                if edge_counts.get(rev, 0) > 0:
                    edge_counts[rev] -= 1
                    if edge_counts[rev] == 0:
                        del edge_counts[rev]
                else:
                    edge_counts[(a, b)] = edge_counts.get((a, b), 0) + 1

        # Build adjacency list of remaining boundary edges and chain into closed loops
        adj: Dict[Tuple[float, float], List[Tuple[float, float]]] = {}
        for (a, b), cnt in edge_counts.items():
            for _ in range(cnt):
                adj.setdefault(a, []).append(b)

        contours: List[List[List[float]]] = []
        while adj:
            start = next(iter(adj))
            loop = [start]
            curr = start
            guard = 0
            while curr in adj and adj[curr] and guard < 20000:
                guard += 1
                nxt = adj[curr].pop()
                if not adj[curr]:
                    del adj[curr]
                if nxt == start:
                    break
                loop.append(nxt)
                curr = nxt
            if len(loop) >= 3:
                contours.append([[p[0], p[1]] for p in loop])

        result = contours if contours else None
        self.vector_cache[word] = result
        return result

    def render_shape_item(self, word: int, size: int = 160) -> Optional[Dict]:
        if word in self.sprite_cache:
            return self.sprite_cache[word]
        if not self.ensure_loaded():
            return None
        key = str(word)
        s = self.shapes_geo.get(key)
        if not s:
            return None
        verts = s.get("vertices") or []
        tris = s.get("triangles") or []
        if not verts or not tris:
            return None

        # Compute bounding extent (usually [-64, 64], occasionally wider for wide flames/fonts)
        xs = [v[0] for v in verts]
        ys = [v[1] for v in verts]
        max_ext = max(64.0, max(abs(x) for x in xs), max(abs(y) for y in ys))
        ss = size * 2  # 2x supersampling for crisp anti-aliased edges
        half = ss * 0.5
        sc = (half * 0.94) / max_ext

        alpha_im = Image.new("L", (ss, ss), 0)
        dr = ImageDraw.Draw(alpha_im)
        for t in tris:
            if len(t) < 3:
                continue
            v0, v1, v2 = verts[t[0]], verts[t[1]], verts[t[2]]
            a0, a1, a2 = float(v0[2]), float(v1[2]), float(v2[2])
            if a0 <= 0.01 and a1 <= 0.01 and a2 <= 0.01:
                continue
            if a0 >= 0.95 and a1 >= 0.95 and a2 >= 0.95:
                fill_a = 255
            else:
                fill_a = max(16, min(255, int(round(((a0 + a1 + a2) / 3.0) * 255.0))))
            poly = [
                (half + v0[0] * sc, half - v0[1] * sc),
                (half + v1[0] * sc, half - v1[1] * sc),
                (half + v2[0] * sc, half - v2[1] * sc),
            ]
            dr.polygon(poly, fill=fill_a)

        alpha_ds = alpha_im.resize((size, size), Image.Resampling.LANCZOS)
        rgba = Image.new("RGBA", (size, size), (255, 255, 255, 0))
        rgba.putalpha(alpha_ds)
        buf = io.BytesIO()
        rgba.save(buf, format="PNG", optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        name = self.shape_names.get(key, f"Shape {word}")
        b = (word // 100) * 100
        folder = "Fonts" if b in FONT_BUCKETS else "Primitives"
        for fid, _, buckets in FORZA_FOLDERS:
            if b in buckets:
                folder = fid
                break

        item = {
            "word": int(word),
            "name": name,
            "folder": folder,
            "category": "fonts" if b in FONT_BUCKETS else "forza",
            "is_popular": False,
            "is_curve": b in (2100, 2300),
            "alpha_w": round(max(1.0, max(xs) - min(xs)), 2),
            "alpha_h": round(max(1.0, max(ys) - min(ys)), 2),
            "sprite": f"data:image/png;base64,{b64}",
            "contours": self.get_vector_contours(int(word)),
        }
        self.sprite_cache[word] = item
        return item

    def get_folder_shapes(self, folder: str, query: str = "", limit: int = 80) -> List[Dict]:
        if not self.ensure_loaded():
            return []
        q = query.strip().lower()
        if q:
            matches = [
                wid for wid in self.valid_ids
                if q in self.shape_names.get(str(wid), "").lower() or q in str(wid)
            ][:limit]
            return [it for wid in matches if (it := self.render_shape_item(wid)) is not None]

        ids = self.folder_map.get(folder, [])
        return [it for wid in ids if (it := self.render_shape_item(wid)) is not None]
