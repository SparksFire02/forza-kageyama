<div align="center">

<img src="assets/hero-banner.png" alt="Forza Design Studio by カゲヤマ — Vinyls & Decals · Designs · Forza Horizon 6" width="100%" />

<br/>

[![Latest Release](https://img.shields.io/github/v/release/kageyama-kito/forza-design-studio?label=Release&color=31a8ff&style=flat-square)](https://github.com/kageyama-kito/forza-design-studio/releases)
[![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11-001e36?style=flat-square&logo=windows&logoColor=31a8ff)](https://github.com/kageyama-kito/forza-design-studio/releases)
[![Game](https://img.shields.io/badge/Forza%20Horizon%206-Vinyls%20%26%20Decals-001e36?style=flat-square)](#key-features)

**Vinyls & Decals · Designs · Forza Horizon 6**

[Download Latest Release (v4.3.0)](https://github.com/kageyama-kito/forza-design-studio/releases) · [Key Features](#key-features) · [Quick Start](#quick-start) · [Changelog](CHANGELOG.md)

</div>

---

## What is Forza Design Studio?

**Forza Design Studio by カゲヤマ** is a standalone Windows desktop application built specifically for creating custom **Vinyls & Decals** and **Designs** for **Forza Horizon 6**.

Just download and double-click `Forza Design Studio.exe` — no browser tabs, no setup scripts, and no extra runtimes required.

---

## What Problem Does It Solve?

Designing detailed **Vinyls & Decals** inside a game editor can be slow and restrictive. Placing hundreds of primitive shapes one by one, aligning curves by eye, managing complex layer stacks, and tracing reference artwork all take hours of repetitive effort.

**Forza Design Studio** brings the speed and precision of a dedicated desktop design workspace directly to Forza Horizon 6's native shape library:
- **Work faster** with mouse, keyboard shortcuts, or a tablet stylus over Wi-Fi.
- **Stay 100% native** — every shape, font, and generative stroke is built from authentic Forza Horizon 6 vector primitives.
- **Organize complex Designs effortlessly** with layer groups, live masks, custom reusable shapes, and precision guides.

---

## Key Features

### Native Forza Horizon 6 Shapes & Razor-Sharp Vectors
- **1,400+ Native Shapes & 12 Font Families:** Browse the complete Forza catalog by category or search instantly, plus type full words directly onto the canvas using native Forza fonts.
- **Infinite-Resolution Rendering:** Every shape and letter renders as a crisp vector contour — staying sharp at up to **15× scale** and **1600% zoom** with zero pixelation.
- **Click-or-Drag Placement & Custom Shapes:** Click to stamp at default size or drag to size live on canvas, and save any multi-layer creation into your own reusable **Custom Shapes** library.

### Built for Complex Designs
- **Layers, Groups & Live Masks:** Organize up to **3,000 layers** with collapsible **Layer Groups** (`Ctrl+G`), live **Mask** cutouts, quick opacity/color/lock controls, and drag-to-reorder.
- **Precision Guides & Reference Tracing:** Overlay any reference image (`T`), sample pure colors with the Eyedropper (`I`), and align accurately with rulers, smart guides, custom guides, and grid/angle snapping.
- **Customizable Multi-Column Workspace:** Dock, tab, stack, and resize panels across a dark native Windows workspace — and save your favorite layouts.

### Faster Creation with Generative Tools, Stylus & AI
- **Generative Shape Tools:** Paint closed regions (**Area Fill `P`**), draw smooth curves (**Lining Stroke `L`**), or click-fill traced areas (**Magic Bucket `B`**) to automatically build clean native Forza shapes.
- **Tablet & Stylus Support over Local Wi-Fi:** Connect an iPad or Android tablet in one click (`Window → Copy Tablet LAN Link`) for natural stylus drawing and two-finger pinch-to-zoom.
- **Optional `✦ AI` Assistant Drawer:** Toggle a built-in AI drawer supporting **Google Gemini**, **OpenAI**, **Anthropic Claude**, **OpenRouter**, or **Local Ollama** with image tracing and one-click canvas placement.

---

## Quick Start

### Windows Standalone App *(Recommended)*
1. Go to the [**Releases**](https://github.com/kageyama-kito/forza-design-studio/releases) page and download **`Forza Design Studio.exe`**.
2. Double-click to launch, pick a canvas ratio and save folder on the Home screen, and start creating **Vinyls & Decals**.

---

<details>
<summary><strong>Run from Source (For Developers — Python 3.11+)</strong></summary>

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   pip install pywebview
   ```
2. Launch the desktop app:
   ```bash
   python Tools/fh6_desktop_app.py
   ```
3. Build the standalone `.exe`:
   ```bash
   pip install pyinstaller
   python Tools/build_exe.py
   ```

</details>

## Version History

Currently on **v4.3.0**. See [CHANGELOG.md](CHANGELOG.md) for the full release history.
