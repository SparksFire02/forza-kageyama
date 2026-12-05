r"""Build standalone native Windows desktop application: Forza Design Studio.exe

Usage:
    python Tools/build_exe.py

Outputs:
    D:\Forza Livery Tools\Forza Design Studio\Forza Design Studio.exe
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
DIST_DIR = ROOT
WORK_DIR = TOOLS / "_pyinstaller_build"
ICON_PATH = TOOLS / "forza_design_studio.ico"


def generate_app_icon(ico_path: Path) -> None:
    """Generate a crisp multi-resolution Photoshop-style 'Ds' Windows .ico."""
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded navy tile (#001e36) with Adobe cyan border (#31a8ff)
    pad = 12
    radius = 44
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=radius,
        fill=(0, 30, 54, 255),
        outline=(49, 168, 255, 255),
        width=12,
    )

    # Crisp 'Ll' monogram centered
    font = None
    for font_name in ["segoeuib.ttf", "arialbd.ttf", "calibrib.ttf"]:
        candidate = Path(r"C:\Windows\Fonts") / font_name
        if candidate.exists():
            try:
                font = ImageFont.truetype(str(candidate), 132)
                break
            except Exception:
                pass
    if font is None:
        font = ImageFont.load_default()

    text = "Ds"
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (size - tw) / 2 - bbox[0]
    ty = (size - th) / 2 - bbox[1] - 4
    draw.text((tx, ty), text, fill=(49, 168, 255, 255), font=font)

    img.save(
        ico_path,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )


def main() -> None:
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR, ignore_errors=True)

    generate_app_icon(ICON_PATH)

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--name", "Forza Design Studio",
        "--icon", str(ICON_PATH),
        "--distpath", str(DIST_DIR),
        "--workpath", str(WORK_DIR),
        "--specpath", str(WORK_DIR),
        "--paths", str(TOOLS),
        "--add-data", f"{TOOLS / 'studio_ui' / 'index.html'};studio_ui",
        "--add-data", f"{TOOLS / 'fh6_extended_shapes.json'};.",
        "--collect-all", "webview",
        "--collect-all", "clr_loader",
        "--collect-all", "pythonnet",
        "--hidden-import", "fh6_paint_studio",
        "--hidden-import", "fh6_ai_bridge",
        "--hidden-import", "fh6_decal_converter",
        "--hidden-import", "fh6_fill_solver",
        "--hidden-import", "fh6_full_catalog",
        "--hidden-import", "fh6_v4_engine",
        "--hidden-import", "fh6_v6_optimizer",
        "--hidden-import", "PIL",
        "--hidden-import", "PIL.Image",
        "--hidden-import", "PIL.ImageDraw",
        "--hidden-import", "PIL.ImageFilter",
        str(TOOLS / "fh6_desktop_app.py"),
    ]
    print("Running:", " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        sys.exit(res.returncode)

    shutil.rmtree(WORK_DIR, ignore_errors=True)
    exe_path = DIST_DIR / "Forza Design Studio.exe"
    size_mb = exe_path.stat().st_size / (1024 * 1024)
    print(f"\nBuilt standalone desktop executable: {exe_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
