# Changelog

All notable changes to **Forza Design Studio by カゲヤマ** are documented in this file.

## [v4.3.0] — 2026-12-05 — Rebranded to Forza Design Studio by カゲヤマ
- **Application Rebrand (`Forza Design Studio.exe`):**
  - Rebranded the application, launch splash screen, Home screen, AI assistant, desktop window title, and documentation to **Forza Design Studio by カゲヤマ** with a custom **`Ds`** badge and multi-resolution Windows `.ico` icon (`Tools/forza_design_studio.ico`).
  - Built standalone native Windows desktop executable **`Forza Design Studio.exe`** and published to GitHub Release `v4.3.0`.

## [v4.2.1] — 2026-12-05 — Vinyls & Decals Terminology & Launch Splash Polish
- **Vinyls & Decals Terminology (`Tools/studio_ui/index.html`, `README.md`):** Standardized user-facing copy across the Home screen, project defaults, Open modal, AI assistant, and GitHub documentation to use **Vinyls & Decals** consistently.
- **Launch Splash Screen Visibility:** Extended the post-render splash hold (`1.75s` after first animation frame) so the `Forza Livery Lab by カゲヤマ` launch artwork displays cleanly in the fast-loading standalone desktop `.exe`.
- **Rebuilt Standalone Desktop `Forza Livery Lab.exe`:** Published to GitHub Release `v4.2.1`.

## [v4.2.0] — 2026-12-05 — Infinite-Resolution Native Vector Rendering (`Path2D`)
- **Exact Vector Contour Extraction (`Tools/fh6_full_catalog.py`, `Tools/fh6_paint_studio.py`):**
  - Replaced raster upscaling on core shapes with exact closed boundary-contour extraction (`get_vector_contours`) directly from the native Forza vector triangle meshes, cancelling all shared internal triangle edges so there are zero internal seams.
  - Automatically attaches exact native vector contours to all **56 core/popular shapes**, all **1,400+ catalog shapes**, and all **12 native Forza font families** (960 glyphs), while keeping smooth alpha-gradient sprites for soft Gradients.
- **GPU-Accelerated `Path2D` Canvas Renderer (`Tools/studio_ui/index.html`):**
  - Upgraded `drawShape()` and live click-and-drag placement previews to render pre-compiled `Path2D` vector paths (`ctx.fill(vpath, 'evenodd')`), eliminating jagged or uneven curves at any scale.
- **Rebuilt Standalone Desktop `Forza Livery Lab.exe`:** Published to GitHub Release `v4.2.0`.

## [v4.1.0] — 2026-12-05 — Home / Create Project Screen, Custom Save Folder & Transparency Default
- **Home / Create Project Screen (`Tools/studio_ui/index.html`, `Tools/fh6_paint_studio.py`):**
  - Launches into a two-column **Home / Create Project** screen right after startup (and reopenable anytime via `File → New Project / Home…`).
  - **Recent Projects (Left):** Automatically lists recently saved `.json` projects with folder paths & timestamps, plus one-click open and **`Open JSON…`** from disk.
  - **Create New Project (Right):** Set **Project Name**, pick **Canvas Aspect Ratio** from 6 visual preset tiles, choose **Canvas Background** (`Transparency` default), and customize your **Save Folder on PC** with a native Windows **`Browse…`** folder picker (`/api/pick_folder`).
- **Transparency-First Canvas Default:**
  - Moved **`Transparency`** to the #1 top option and default in both the Create Project screen and the docked canvas bottom bar.
- **Cleaner Top Menu Bar:**
  - Moved the Tablet LAN link out of the top bar into **`Window → Copy Tablet LAN Link`**.
- **Rebuilt Standalone Desktop `Forza Livery Lab.exe`:** Published to GitHub Release `v4.1.0`.

## [v4.0.0] — 2026-12-05 — Standalone Native Windows Desktop Application (`Forza Livery Lab.exe`)
- **True Standalone Windows Desktop App (`Tools/fh6_desktop_app.py`, `Tools/build_exe.py`):**
  - `Forza Livery Lab.exe` now runs as a self-contained native Windows desktop application powered by Edge WebView2 — no external browser tab, no address bar, and no console window (`--windowed`).
  - Features a **Windows 11 Immersive Dark Title Bar**, opens maximized at desktop scale (`min 1024×680`), and ships with a custom multi-resolution **`Ll` Windows `.ico` icon**.
  - **Persistent Desktop Storage:** Stores WebView2 profile & `localStorage` in `%APPDATA%\ForzaLiveryLab\WebView2` so saved workspace layouts, custom shapes, frequently used shapes, and AI settings persist across launches.
  - **Clean Lifecycle + LAN Tablet Support:** Closing the desktop window cleanly shuts down the embedded backend server while still supporting local Wi-Fi tablet drawing while open.
- **Rebuilt `Forza Livery Lab.exe`:** Published to GitHub Release `v4.0.0`.

## [v3.8.0] — 2026-12-05 — Top Menu Bar, Clean Properties & Right-Click Context Menu
- **Application Top Menu Bar (`Tools/studio_ui/index.html`):**
  - Replaced top action buttons with native dropdown menus (**`File`**, **`Edit`**, **`Layer`**, **`Select`**, **`View`**, **`Window`**) with hover-switching, shortcut hints, and `Ctrl+S` quick save.
  - Moved the **Workspace Layout Switcher** (`Default Layout` / `Save Layout` / `Reset`) to the top-right corner and removed the duplicate `✦ AI` button from the top bar so only the far-right vertical edge rail toggles the AI drawer.
- **Right-Click Context Menu (Canvas Shapes & Layer Rows):**
  - Right-clicking any shape on the canvas or any layer row opens a dark context menu with **Transform** (`Flip Horizontal`, `Flip Vertical`, `Mirror Symmetry H/V`, `Rotate 90° CW/CCW`, `Reset Rotation & Skew`), **Arrange** (`Bring to Front/Forward/Backward/Back`), and **Edit & Layer** (`Cut`, `Copy`, `Paste`, `Paste in Place`, `Duplicate`, `Group`, `Ungroup`, `Toggle Layer Mask`, `Delete`).
- **Streamlined Properties Panel:**
  - Removed `Flip H / V / Sym H / V` and `Arrange & Edit` buttons from **Properties**, keeping it focused on Shape, Align & Distribute, numeric Transform, and Appearance controls.
- **Rebuilt `Forza Livery Lab.exe`:** Published to GitHub Release `v3.8.0`.

## [v3.7.0] — 2026-12-05 — Docked Canvas Bar, Aspect Ratios, Resizable Stacks, Saved Layouts & Layers Upgrades
- **Docked Canvas Bottom Edge Bar:** Built zoom, background (`White`, `Grey`, `Black`, `Transparency`, `Custom…`), Aspect Ratio (`1:1`, `16:9`, `4:3`, `2:1`, `3:1`, `9:16`), and grid controls cleanly into the bottom edge of the canvas area.
- **Resizable Vertical Stacks & Saveable Named Layouts:** Added draggable vertical splitters between stacked workspace panels and named workspace layout presets persisted in `localStorage`.
- **Layers Panel Upgrades:** Moved the Layer Count (`0 / 3,000 layers`) badge into the Layers header and added collapsible **Layer Groups** (`Ctrl+G` / `Ctrl+Shift+G`), live **Layer Mask** cutouts (`◧ Mask`), plus quick **Color**, **Opacity**, **Visibility**, and **Lock** controls synced with Properties.
- **Rebuilt `Forza Livery Lab.exe`:** Published to GitHub Release `v3.7.0`.

## [v3.6.0] — 2026-12-05 — White Default Color, Click-or-Drag Shape Placement & Full-Edge Rulers
- **White Default Color:** Active foreground and newly placed shapes default to pure white (`#ffffff`).
- **Click-or-Drag Shape Placement:** Clicking a shape in **Shapes** arms it instead of auto-dropping onto the canvas; single-click places at default size, click-and-drag sizes live on the canvas (`Shift` for 1:1, `Alt` from center, `Esc` to cancel).
- **Full-Edge Rulers:** Fixed ruler sizing with `calc(100% - 20px)` and a live `ResizeObserver` so both rulers stay flush to the edges during any resize or layout change.
- **Rebuilt `Forza Livery Lab.exe`:** Published to GitHub Release `v3.6.0`.

## [v3.5.1] — 2026-12-05 — Cleaner Layers Panel + Top/Bottom Layer Shortcuts
- Removed the redundant 8-button toolbar from the Layers panel to maximize vertical space for the layer list.
- Added `Ctrl+]` (Bring to Top) and `Ctrl+[` (Send to Bottom) keyboard shortcuts.
- **Rebuilt `Forza Livery Lab.exe`:** Published to GitHub Release `v3.5.1`.

## [v3.5.0] — 2026-12-05 — Multi-Column Vertical/Horizontal Docking + Separate AI Drawer
- Upgraded the workspace to support up to **2 vertical columns per side**, horizontal tab snapping, and vertical panel stacking with drag-and-drop indicators.
- Separated the **`✦ AI` Assistant** out of the workspace docks into its own independent collapsible far-right drawer with a dedicated vertical edge rail.
- **Rebuilt `Forza Livery Lab.exe`:** Published to GitHub Release `v3.5.0`.

## [v3.4.0] — 2026-12-05 — Full 1,400+ Native Forza Shape Catalog
- Added lazy per-folder loading (`Tools/fh6_full_catalog.py`) for all 1,400+ native Forza vector shapes and 12 native Forza font families.
- Upgraded the Shape Browser to a compact 2-column no-scroll 16-folder grid with global search by name or `type_word` ID.
- **Rebuilt `Forza Livery Lab.exe`:** Published to GitHub Release `v3.4.0`.

## [v3.3.0] — 2026-12-05 — Frequently Used & Custom Shapes Folders + No-Scroll Folder List
- Removed folder scrolling so all shape folders are always visible at a glance while only the shape grid scrolls.
- Added **`⏱ Frequently Used`** (auto-ranked usage tracking) and **`✦ Custom Shapes`** (save, place, and delete reusable multi-layer groups with thumbnail previews).
- **Rebuilt `Forza Livery Lab.exe`:** Published to GitHub Release `v3.3.0`.

## [v3.2.0] — 2026-12-05 — Snappable Docks, Shape Folders & 12 Native Forza Fonts
- Added snappable Left/Right dock panels with drag-and-drop and `Reset Layout`.
- Organized shapes into clickable folders and added `/api/fonts` serving all 12 native Forza font families (`1101–3840`) with one-click **Type Word → Place**.
- **Rebuilt `Forza Livery Lab.exe`:** Published to GitHub Release `v3.2.0`.

## [v3.1.0] — 2026-12-05 — Built-In AI Livery Designer (`✦ AI`)
- Added `Tools/fh6_ai_bridge.py` and the built-in AI assistant supporting **Google Gemini**, **OpenAI**, **Anthropic Claude**, **OpenRouter**, and **Local Ollama**, with Vision image attachment and one-click canvas placement of generated `fh6_shapes`.
- **Rebuilt `Forza Livery Lab.exe`:** Published to GitHub Release `v3.1.0`.

## [v3.0.1] — 2026-12-05 — Standalone Folder Organization
- Separated Forza Livery Lab into its own dedicated folder with automatic `Decals/` and `Sources/` discovery.

## [v3.0.0] — 2026-12-05 — Forza Livery Lab by カゲヤマ + Area Fill, Lining & Magic Bucket
- Introduced **Forza Livery Lab by カゲヤマ** branding, custom `Ll` badge, and launch splash screen.
- Added generative shape tools (`Tools/fh6_fill_solver.py`): **Area Fill (`P`)**, **Lining Stroke (`L`)**, and **Magic Bucket (`B`)**.
- **Built `Forza Livery Lab.exe`:** Published to GitHub Release `v3.0.0`.

## [v2.0.0] — 2026-12-05 — Pro Dark Studio UI Redesign
- Redesigned the workspace into a sleek dark studio UI with vertical SVG tool rail, contextual options bar, floating transform HUD, and status bar.

## [v1.6.0] — 2026-12-05 — Standalone Windows Executable
- Added `Tools/build_exe.py` for single-file PyInstaller `.exe` builds with frozen-safe resource paths.

## [v1.5.0] — 2026-12-05 — Initial Release
- Interactive web-based FH6 Vinyls & Decals editor with 56 verified native shapes, multi-layer selection & group transforms, smart guides, rulers, custom guides, reference image tracer, pure eyedropper, and Android tablet stylus & pinch-zoom support over LAN.
