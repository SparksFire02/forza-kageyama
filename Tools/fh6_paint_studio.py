r"""FH6 Paint Studio — Interactive Forza Paint Studio-style Decal Editor & Tracer.

Run:
    python "D:\Sponsor Logos\Tools\fh6_paint_studio.py"
Opens http://127.0.0.1:8765 in your browser with all 56 verified FH6 native shapes,
Photoshop-style alignment snapping (Smart Guides, Grid, Angle), reference image
trace overlay, eyedropper, and 1:1 FH6 JSON import/export.
"""
from __future__ import annotations

import base64
import io
import json
import mimetypes
import re
import socket
import sys
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List

from PIL import Image, ImageDraw, ImageFilter, ImageFont

if getattr(sys, "frozen", False):
    BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    ROOT = Path(sys.executable).resolve().parent
    TOOLS = BUNDLE_DIR
    UI_DIR = BUNDLE_DIR / "studio_ui"
else:
    TOOLS = Path(__file__).resolve().parent
    ROOT = TOOLS.parent
    UI_DIR = TOOLS / "studio_ui"

DECALS = ROOT / "Decals"
SOURCES = ROOT / "Sources"
# Auto-link sibling "../Sponsor Logos/Decals" & "Sources" when organized under Forza Livery Tools/
_SIBLING_LOGOS = ROOT.parent / "Sponsor Logos"
if not DECALS.exists() and (_SIBLING_LOGOS / "Decals").exists():
    DECALS = _SIBLING_LOGOS / "Decals"
if not SOURCES.exists() and (_SIBLING_LOGOS / "Sources").exists():
    SOURCES = _SIBLING_LOGOS / "Sources"

if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import fh6_ai_bridge as ai_bridge
import fh6_decal_converter as conv
import fh6_fill_solver as fill_solver
import fh6_full_catalog as full_catalog
import fh6_v4_engine as v4
import fh6_v6_optimizer as v6

CATALOG_CACHE: List[Dict] = []
FONT_CATALOG_CACHE: Dict[str, List[Dict]] = {}
FULL_CATALOG = full_catalog.FullForzaCatalog(ROOT)

POPULAR_WORDS = [101, 102, 122, 109, 130, 120, 103, 104, 112, 129, 132, 127, 136, 139, 2201, 2202, 2203, 2214, 2222, 2232]
CURVE_WORDS = {102, 109, 112, 122, 127, 129, 130, 132, 136, 139, 2201, 2202, 2203, 2214, 2222, 2232}
OUTLINE_WORDS = {111, 112, 113, 114, 115, 116, 117, 118, 119, 131, 134, 140, 2201, 2232}
BADGE_WORDS = {105, 106, 107, 108, 110, 121, 123, 124, 125, 126, 128, 133, 135, 137, 2108, 2117, 2135, 2301}

# Native Forza Font Families -> (display_name, upper_base_id, lower_base_id, windows_ttf_candidates)
FORZA_FONTS = {
    "arial":          ("Arial",           1900, 2000, ["arialbd.ttf", "arial.ttf"]),
    "impact":         ("Impact",          2900, 3000, ["impact.ttf", "arialbd.ttf"]),
    "century_gothic": ("Century Gothic",  3700, 3800, ["GOTHICB.TTF", "GOTHIC.TTF", "arial.ttf"]),
    "convection":     ("Convection",      1100, 1200, ["segoeuib.ttf", "arialbd.ttf"]),
    "times":          ("Times New Roman", 3300, 3400, ["timesbd.ttf", "times.ttf"]),
    "magneto":        ("Magneto",         1300, 1400, ["MAGNETOB.TTF", "arialbd.ttf"]),
    "freestyle":      ("Freestyle",       1500, 1600, ["FREESCPT.TTF", "arial.ttf"]),
    "pristina":       ("Pristina",        1700, 1800, ["PRISTINA.TTF", "arial.ttf"]),
    "brush":          ("Brush MT",        2700, 2800, ["BRUSHSCI.TTF", "arial.ttf"]),
    "english":        ("English MT",      2500, 2600, ["OLDENGL.TTF", "timesbd.ttf"]),
    "playbill":       ("Playbill",        3100, 3200, ["PLAYBILL.TTF", "impact.ttf"]),
    "elephant":       ("Elephant",        3500, 3600, ["ELEPHNT.TTF", "timesbd.ttf"]),
}

UPPER_CHARS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890!?@&")
LOWER_CHARS = list("abcdefghijklmnopqrstuvwxyz1234567890!?@&")


def _load_ttf(candidates: List[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    win_fonts = Path(r"C:\Windows\Fonts")
    for fn in candidates:
        p = win_fonts / fn
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_font_catalog(family: str = "arial", case: str = "upper") -> List[Dict]:
    key = f"{family}:{case}"
    if key in FONT_CATALOG_CACHE:
        return FONT_CATALOG_CACHE[key]
    info = FORZA_FONTS.get(family, FORZA_FONTS["arial"])
    disp, up_base, lo_base, ttfs = info
    is_lower = (case == "lower")
    base_id = lo_base if is_lower else up_base
    chars = LOWER_CHARS if is_lower else UPPER_CHARS
    font = _load_ttf(ttfs, 96)

    items: List[Dict] = []
    use_native_vec = FULL_CATALOG.ensure_loaded()
    for idx, ch in enumerate(chars, 1):
        word = base_id + idx
        if use_native_vec:
            vec_item = FULL_CATALOG.render_shape_item(word, size=140)
            if vec_item:
                vec_copy = dict(vec_item)
                vec_copy["char"] = ch
                vec_copy["name"] = f"{disp} {ch}"
                items.append(vec_copy)
                continue
        im = Image.new("RGBA", (128, 128), (255, 255, 255, 0))
        dr = ImageDraw.Draw(im)
        bbox = dr.textbbox((0, 0), ch, font=font)
        tw, th = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
        # Scale down if glyph overflows 112px
        use_font = font
        if max(tw, th) > 110:
            sc = 104.0 / float(max(tw, th))
            use_font = _load_ttf(ttfs, max(18, int(96 * sc)))
            bbox = dr.textbbox((0, 0), ch, font=use_font)
            tw, th = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
        ox = (128 - tw) * 0.5 - bbox[0]
        oy = (128 - th) * 0.5 - bbox[1]
        dr.text((ox, oy), ch, font=use_font, fill=(255, 255, 255, 255))
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        items.append({
            "word": int(word),
            "name": f"{disp} {ch}",
            "char": ch,
            "folder": "Fonts",
            "category": "fonts",
            "is_popular": False,
            "is_curve": False,
            "alpha_w": float(tw),
            "alpha_h": float(th),
            "sprite": f"data:image/png;base64,{b64}",
        })
    FONT_CATALOG_CACHE[key] = items
    return items


def make_smooth_hd_alpha(alpha_64: Image.Image, word: int, size: int = 512) -> Image.Image:
    """Upscale 64x64 FH6 pivot mask to a razor-sharp, anti-aliased 512x512 curve sprite."""
    # Preserve razor-sharp corners on straight-edged polygons; smooth curves cleanly on all curved shapes
    sharp_poly = {101, 103, 104, 120}
    up = alpha_64.resize((size, size), Image.Resampling.BICUBIC)
    if word in sharp_poly:
        blur = up.filter(ImageFilter.GaussianBlur(radius=1.6))
        return blur.point(lambda v: 0 if v < 116 else (255 if v > 140 else int((v - 116) * 255 / 24)))
    # Curved shapes: smooth out 64x64 stair-stepping into a silky-smooth vector contour,
    # then apply a tight anti-aliased ramp for crisp edges at any zoom!
    blur = up.filter(ImageFilter.GaussianBlur(radius=5.2))
    return blur.point(lambda v: 0 if v < 118 else (255 if v > 138 else int((v - 118) * 255 / 20)))


def build_catalog() -> List[Dict]:
    """Export all verified FH6 native shapes as crisp 512x512 anti-aliased white-alpha PNG data URIs."""
    v4.init_v4_catalog(conv)
    items: List[Dict] = []
    # Sort: popular first in curated order, then remaining sorted by type_word
    pop_rank = {w: i for i, w in enumerate(POPULAR_WORDS)}
    words = sorted(v4.V4_PIVOT_IMGS.keys(), key=lambda w: (0, pop_rank[w]) if w in pop_rank else (1, w))

    for w in words:
        alpha_im = make_smooth_hd_alpha(v4.V4_PIVOT_IMGS[w], w, size=512)
        rgba = Image.new("RGBA", alpha_im.size, (255, 255, 255, 0))
        rgba.putalpha(alpha_im)
        buf = io.BytesIO()
        rgba.save(buf, format="PNG", optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        meta = conv.PRIM_META.get(w, ("", 0, str(w)))
        spec = v4.V4_SPECS.get(w, {})
        cat = "popular" if w in pop_rank else ("curves" if w in CURVE_WORDS else "other")
        if w in OUTLINE_WORDS:
            folder = "Outlines & Frames"
        elif w >= 2100 or w in {127, 129, 132, 136, 139}:
            folder = "Curves & Arcs"
        elif w in BADGE_WORDS:
            folder = "Badges & Accents"
        else:
            folder = "Primitives"
        item_vec = FULL_CATALOG.render_shape_item(w) if FULL_CATALOG.available else None
        items.append({
            "word": int(w),
            "name": meta[2] if meta[2] else spec.get("name", f"Shape {w}"),
            "folder": folder,
            "category": cat,
            "is_popular": w in pop_rank,
            "is_curve": w in CURVE_WORDS,
            "alpha_w": float(spec.get("alpha_w", 128.0)),
            "alpha_h": float(spec.get("alpha_h", 128.0)),
            "sprite": item_vec["sprite"] if item_vec else f"data:image/png;base64,{b64}",
            "contours": item_vec.get("contours") if item_vec else None,
        })
    return items


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass  # Keep console clean

    def _send_json(self, obj, status: int = 200) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, data: bytes, ctype: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            html = (UI_DIR / "index.html").read_bytes()
            self._send_bytes(html, "text/html; charset=utf-8")
            return

        if path == "/api/lan_info":
            lan_ip = get_lan_ip()
            port = self.server.server_address[1]
            self._send_json({
                "lan_ip": lan_ip,
                "port": port,
                "lan_url": f"http://{lan_ip}:{port}/" if lan_ip else "",
                "local_url": f"http://127.0.0.1:{port}/",
                "default_save_dir": str(DECALS),
            })
            return

        if path == "/api/pick_folder":
            try:
                import subprocess
                initial = qs.get("initial", [str(DECALS)])[0] or str(DECALS)
                ps_script = (
                    "Add-Type -AssemblyName System.Windows.Forms; "
                    "$f = New-Object System.Windows.Forms.FolderBrowserDialog; "
                    "$f.Description = 'Choose Save Folder for Forza Design Studio Project'; "
                    "$f.UseDescriptionForTitle = $true; "
                    f"if (Test-Path '{initial.replace(chr(39), chr(39)*2)}') {{ $f.SelectedPath = '{initial.replace(chr(39), chr(39)*2)}' }}; "
                    "if ($f.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $f.SelectedPath }"
                )
                res = subprocess.run(
                    ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
                    capture_output=True, text=True, timeout=120,
                    creationflags=0x08000000 if sys.platform == "win32" else 0,
                )
                picked = (res.stdout or "").strip()
                self._send_json({"ok": bool(picked), "path": picked})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
            return

        if path == "/api/catalog":
            folders = FULL_CATALOG.get_folder_summary() if FULL_CATALOG.available else []
            self._send_json({
                "shapes": CATALOG_CACHE,
                "full_available": FULL_CATALOG.available,
                "total_shapes": len(FULL_CATALOG.valid_ids) if FULL_CATALOG.available else len(CATALOG_CACHE),
                "folders": folders,
            })
            return

        if path == "/api/folder_shapes":
            folder = qs.get("folder", [""])[0]
            q = qs.get("q", [""])[0]
            items = FULL_CATALOG.get_folder_shapes(folder, query=q, limit=120)
            self._send_json({"folder": folder, "q": q, "shapes": items})
            return

        if path == "/api/shape_sprite":
            try:
                wid = int(qs.get("word", ["0"])[0])
                it = FULL_CATALOG.render_shape_item(wid)
                if it:
                    self._send_json({"ok": True, "shape": it})
                else:
                    self._send_json({"ok": False, "error": "Not found"}, 404)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            return

        if path == "/api/fonts":
            family = (qs.get("family", ["arial"])[0] or "arial").lower()
            case = (qs.get("case", ["upper"])[0] or "upper").lower()
            shapes_list = build_font_catalog(family, case)
            families = [{"id": k, "name": v[0]} for k, v in FORZA_FONTS.items()]
            self._send_json({"family": family, "case": case, "families": families, "shapes": shapes_list})
            return

        if path == "/api/decals":
            custom_dir = qs.get("dir", [""])[0].strip()
            scan_dir = Path(custom_dir) if custom_dir else DECALS
            if scan_dir.exists() and scan_dir.is_dir():
                json_paths = list(scan_dir.glob("*.json"))
                files = sorted([p.name for p in json_paths], key=str.lower)
                recent = [
                    {
                        "name": p.name,
                        "path": str(p),
                        "dir": str(p.parent),
                        "mtime": int(p.stat().st_mtime * 1000),
                    }
                    for p in sorted(json_paths, key=lambda x: x.stat().st_mtime, reverse=True)[:30]
                ]
            else:
                files, recent = [], []
            self._send_json({"files": files, "recent": recent, "dir": str(scan_dir)})
            return

        if path == "/api/decal":
            full_p = qs.get("path", [""])[0].strip()
            name = qs.get("name", [""])[0].strip()
            if full_p:
                target = Path(full_p)
                if target.suffix.lower() != ".json" or not target.is_file():
                    self._send_json({"error": "File not found"}, 404)
                    return
            else:
                target = (DECALS / Path(name).name)
                if not name or not target.is_file():
                    self._send_json({"error": "File not found"}, 404)
                    return
            self._send_bytes(target.read_bytes(), "application/json; charset=utf-8")
            return

        if path == "/api/sources":
            exts = {".png", ".jpg", ".jpeg", ".webp"}
            files = sorted([p.name for p in SOURCES.iterdir() if p.is_file() and p.suffix.lower() in exts], key=str.lower) if SOURCES.exists() else []
            self._send_json({"files": files})
            return

        if path == "/api/source":
            name = qs.get("name", [""])[0]
            target = (SOURCES / Path(name).name)
            if not name or not target.exists():
                self._send_json({"error": "Source not found"}, 404)
                return
            ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            self._send_bytes(target.read_bytes(), ctype)
            return

        self.send_error(404)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/save":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                raw_name = str(body.get("name", "Untitled")).strip()
                # Strip existing "(123L).json" suffix if user re-saves an opened file
                stem = re.sub(r"\s*\(\d+L\)\.json$", "", raw_name, flags=re.IGNORECASE)
                stem = re.sub(r"\.json$", "", stem, flags=re.IGNORECASE)
                stem = re.sub(r'[<>:"/\\|?*]', "_", stem).strip() or "Untitled"

                layers_in = body.get("shapes", [])
                fh6_shapes = []
                for s in layers_in:
                    x, y, sx, sy, rot, skew = [float(v) for v in s["data"][:6]]
                    col = tuple(int(c) for c in s["color"])
                    fh6_shapes.append(
                        conv.FH6Shape(
                            int(s["type_word"]),
                            round(x, 4),
                            round(y, 4),
                            round(sx, 6),
                            round(sy, 6),
                            round(rot % 360.0, 4),
                            round(skew, 6),
                            col,
                            bool(s.get("mask", False)),
                        )
                    )
                custom_dir = str(body.get("save_dir", "")).strip()
                target_dir = Path(custom_dir) if custom_dir else DECALS
                target_dir.mkdir(parents=True, exist_ok=True)
                out_path = target_dir / f"{stem} ({len(fh6_shapes)}L).json"
                v6.save_optimized_json(fh6_shapes, out_path)
                self._send_json({"ok": True, "filename": out_path.name, "path": str(out_path), "dir": str(target_dir), "layers": len(fh6_shapes)})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
            return

        if parsed.path == "/api/fill_region":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                poly = body.get("polygon")
                mask_b64 = body.get("mask_png")
                bounds = body.get("bounds")
                color = tuple(int(c) for c in body.get("color", [235, 64, 52, 255]))
                max_shapes = int(body.get("max_shapes", 16))
                allowance = str(body.get("allowance", "balanced"))
                clean_90 = bool(body.get("clean_90", False))
                res = fill_solver.solve_area_fill(
                    polygon_world=[(float(p[0]), float(p[1])) for p in poly] if poly else None,
                    mask_png_b64=mask_b64,
                    mask_bounds_world=tuple(float(v) for v in bounds) if bounds else None,
                    color=color,
                    max_shapes=max_shapes,
                    allowance=allowance,
                    clean_90=clean_90,
                )
                self._send_json({"ok": True, **res})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
            return

        if parsed.path == "/api/ai_chat":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                reply = ai_bridge.call_ai_provider(
                    provider=str(body.get("provider", "gemini")),
                    api_key=str(body.get("api_key", "")).strip(),
                    model=str(body.get("model", "")).strip(),
                    messages=body.get("messages") or [],
                    canvas_context=str(body.get("canvas_context", "")),
                    image_data_url=body.get("image_data_url") or None,
                    base_url=str(body.get("base_url", "")).strip(),
                )
                self._send_json({"ok": True, "reply": reply})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
            return

        if parsed.path == "/api/lining_fit":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                pts = [(float(p[0]), float(p[1])) for p in body.get("points", [])]
                width = float(body.get("width", 12.0))
                smoothness = float(body.get("smoothness", 0.25))
                round_caps = bool(body.get("round_caps", True))
                color = tuple(int(c) for c in body.get("color", [235, 64, 52, 255]))
                res = fill_solver.solve_lining_stroke(
                    points_world=pts,
                    width=width,
                    color=color,
                    smoothness=smoothness,
                    round_caps=round_caps,
                )
                self._send_json({"ok": True, **res})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
            return

        self.send_error(404)


def get_lan_ip() -> str:
    """Best-effort detection of this PC's LAN IPv4 address for tablet/phone access."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except Exception:
        pass
    return ""


def is_port_in_use(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.4):
            return True
    except OSError:
        return False


def main() -> None:
    global CATALOG_CACHE
    port = 8765
    no_browser = "--no-browser" in sys.argv
    local_only = "--local-only" in sys.argv
    for arg in sys.argv[1:]:
        if arg.startswith("--port="):
            port = int(arg.split("=", 1)[1])

    local_url = f"http://127.0.0.1:{port}/"
    if is_port_in_use(port):
        print(f"Forza Design Studio by カゲヤマ is already running at {local_url}", flush=True)
        if not no_browser:
            webbrowser.open(local_url)
        return

    print("Forza Design Studio by カゲヤマ — Loading verified FH6 native shape library...", flush=True)
    CATALOG_CACHE = build_catalog()
    print(f"Loaded {len(CATALOG_CACHE)} verified FH6 native shapes.", flush=True)

    bind_host = "127.0.0.1" if local_only else "0.0.0.0"
    server = ThreadingHTTPServer((bind_host, port), StudioHandler)
    lan_ip = get_lan_ip()
    print(f"Forza Design Studio (PC):     {local_url}", flush=True)
    if not local_only and lan_ip:
        print(f"Forza Design Studio (Tablet): http://{lan_ip}:{port}/  (open on Android tablet on same Wi-Fi)", flush=True)
    if not no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(local_url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Forza Design Studio.")


if __name__ == "__main__":
    main()
