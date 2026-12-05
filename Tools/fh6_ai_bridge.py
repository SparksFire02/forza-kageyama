"""Forza Design Studio by カゲヤマ — Multi-Provider AI Chat & Vision Design Bridge.

Supports:
  - Google Gemini (generativelanguage.googleapis.com)
  - OpenAI / ChatGPT (api.openai.com)
  - Anthropic Claude (api.anthropic.com)
  - OpenRouter (openrouter.ai)
  - Local Ollama (http://127.0.0.1:11434)

Uses Python stdlib urllib.request only (zero extra pip dependencies, frozen .exe safe).
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Dict, List, Optional

SYSTEM_PROMPT = """You are the built-in AI Livery Designer & Coach inside **Forza Design Studio by カゲヤマ** (a Photoshop-style Forza Horizon 6 vinyl decal editor).

You can help users in three ways:
1. **Explain the app & shortcuts:**
   - Move/Transform (V), Multi-Select (+Multi / Shift+Click / Marquee drag), Area Fill (P: Freehand Paint or Click Polygon -> auto-fills with native FH6 shapes), Lining Stroke (L: draws curved/straight lines using chained FH6 shapes), Magic Bucket (B: clicks any colored region on a Trace Image to flood-fill with FH6 shapes), Eyedropper (I: samples pure 100% color), Hand/Pan (H or Space), Snap (S), Grid (G), Trace Visibility (T), Rulers (Ctrl+R), Custom Guides (Ctrl+;), Full Canvas (Tab), Flip H/V & Sym H/V.
2. **Design custom vinyl decals from a text description** (e.g., racing stripes, number plates, JDM crests, geometric typography, sponsor badges).
3. **Trace or analyze an attached Reference Trace Image / Canvas snapshot** and output clean, layer-efficient native FH6 shapes.

### FH6 Coordinate & Shape Spec (CRITICAL when outputting shapes)
- Coordinate system: Origin `(0, 0)` is canvas center; **+X is Right**, **+Y is Up**. Typical artboard is `1400 x 1400` (`x, y` in `[-650, 650]`).
- Base primitive size at `sx = 1.0, sy = 1.0` is **128 x 128** canvas units (`width = abs(sx) * 128`, `height = abs(sy) * 128`).
- `rot`: degrees counter-clockwise (`0` = upright, `90` = 90 deg CCW). Prefer clean 90-degree multiples (`0, 90, 180, 270`) + `skew` (`[-1.5, 1.5]`) for crisp typography & motorsport graphics!
- Negative `sx` or `sy` flips the shape horizontally/vertically.
- Painter's order: index 0 is bottom (background), last item is top (foreground).
- Verified native FH6 `type_word` IDs:
  - `101`: Square | `102`: Circle | `103`: Triangle | `104`: Right Triangle
  - `109`: Half-Disk | `112`: Ring | `120`: Trapezoid | `122`: Rounded Square
  - `127`: Crescent Blade | `129`: Quarter-Ring Band | `130`: Quarter-Disk | `132`: C-Arc
  - `136`: Thin Crescent | `138`: Concave Fillet | `139`: Thick Crescent
  - `2201`: Thin Ring | `2202`: Dome Arc | `2203`: Thin 90-Arc | `2214`: J-Arc | `2222`: Sweep Arc | `2232`: Open C-Ring

### Outputting Placeable Shapes
Whenever the user asks you to design, draw, trace, or add shapes to the canvas, include a fenced JSON block labeled `fh6_shapes` like this:
```fh6_shapes
[
  {"type_word": 101, "data": [0, 0, 4.0, 1.5, 0, 0.25, 0, 0], "color": [220, 25, 35, 255]},
  {"type_word": 102, "data": [0, 0, 1.2, 1.2, 0, 0, 0, 0], "color": [255, 255, 255, 255]}
]
```
Keep explanations concise, practical, and tailored to Forza livery craftsmanship."""


def _http_post_json(url: str, payload: Dict, headers: Dict[str, str], timeout: int = 90) -> Dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
        msg = f"HTTP {e.code}"
        try:
            j = json.loads(err_body)
            if isinstance(j.get("error"), dict):
                msg += ": " + str(j["error"].get("message") or j["error"])
            elif j.get("error"):
                msg += ": " + str(j["error"])
            elif j.get("message"):
                msg += ": " + str(j["message"])
        except Exception:
            if err_body:
                msg += ": " + err_body[:240]
        raise RuntimeError(msg) from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Connection failed: {e.reason}") from e


def _strip_data_url(img_data_url: str) -> tuple[str, str]:
    """Return (mime_type, raw_base64) from a data:image/...;base64,... string."""
    if img_data_url.startswith("data:") and "," in img_data_url:
        hdr, b64 = img_data_url.split(",", 1)
        mime = hdr[5:].split(";")[0] or "image/jpeg"
        return mime, b64
    return "image/jpeg", img_data_url


def call_ai_provider(
    provider: str,
    api_key: str,
    model: str,
    messages: List[Dict],
    canvas_context: str = "",
    image_data_url: Optional[str] = None,
    base_url: str = "",
) -> str:
    """Relay a chat request (with optional vision image) to the selected AI provider."""
    provider = (provider or "gemini").lower().strip()
    sys_text = SYSTEM_PROMPT
    if canvas_context:
        sys_text += f"\n\n### Current Live Canvas State\n{canvas_context}"

    if provider == "gemini":
        if not api_key:
            raise RuntimeError("Please enter your Google Gemini API key.")
        mdl = model or "gemini-2.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"
        contents = []
        for idx, m in enumerate(messages):
            role = "model" if m.get("role") == "assistant" else "user"
            parts: List[Dict] = [{"text": str(m.get("content", ""))}]
            if image_data_url and idx == len(messages) - 1 and role == "user":
                mime, b64 = _strip_data_url(image_data_url)
                parts.append({"inline_data": {"mime_type": mime, "data": b64}})
            contents.append({"role": role, "parts": parts})
        payload = {
            "system_instruction": {"parts": [{"text": sys_text}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.45},
        }
        res = _http_post_json(url, payload, {})
        cands = res.get("candidates") or []
        if not cands:
            raise RuntimeError("Gemini returned no candidates.")
        parts_out = cands[0].get("content", {}).get("parts") or []
        return "".join(str(p.get("text", "")) for p in parts_out).strip()

    if provider in ("openai", "openrouter"):
        if not api_key:
            raise RuntimeError(f"Please enter your {provider.title()} API key.")
        if provider == "openai":
            url = (base_url.rstrip("/") if base_url else "https://api.openai.com/v1") + "/chat/completions"
            mdl = model or "gpt-4o-mini"
            hdrs = {"Authorization": f"Bearer {api_key}"}
        else:
            url = (base_url.rstrip("/") if base_url else "https://openrouter.ai/api/v1") + "/chat/completions"
            mdl = model or "google/gemini-2.5-flash"
            hdrs = {
                "Authorization": f"Bearer {api_key}",
                "HTTP-Referer": "http://localhost:8765",
                "X-Title": "Forza Design Studio by Kageyama",
            }
        oa_msgs: List[Dict] = [{"role": "system", "content": sys_text}]
        for idx, m in enumerate(messages):
            role = "assistant" if m.get("role") == "assistant" else "user"
            text = str(m.get("content", ""))
            if image_data_url and idx == len(messages) - 1 and role == "user":
                oa_msgs.append({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text},
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                    ],
                })
            else:
                oa_msgs.append({"role": role, "content": text})
        res = _http_post_json(url, {"model": mdl, "messages": oa_msgs, "temperature": 0.45}, hdrs)
        choices = res.get("choices") or []
        if not choices:
            raise RuntimeError(f"{provider.title()} returned no choices.")
        return str(choices[0].get("message", {}).get("content", "")).strip()

    if provider == "anthropic":
        if not api_key:
            raise RuntimeError("Please enter your Anthropic Claude API key.")
        url = "https://api.anthropic.com/v1/messages"
        mdl = model or "claude-sonnet-4-20250514"
        cl_msgs: List[Dict] = []
        for idx, m in enumerate(messages):
            role = "assistant" if m.get("role") == "assistant" else "user"
            text = str(m.get("content", ""))
            if image_data_url and idx == len(messages) - 1 and role == "user":
                mime, b64 = _strip_data_url(image_data_url)
                cl_msgs.append({
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}},
                        {"type": "text", "text": text},
                    ],
                })
            else:
                cl_msgs.append({"role": role, "content": text})
        hdrs = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        payload = {"model": mdl, "max_tokens": 2048, "system": sys_text, "messages": cl_msgs}
        res = _http_post_json(url, payload, hdrs)
        blocks = res.get("content") or []
        return "".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text").strip()

    if provider == "ollama":
        ep = (base_url.rstrip("/") if base_url else "http://127.0.0.1:11434") + "/api/chat"
        mdl = model or "llama3.2-vision"
        ol_msgs: List[Dict] = [{"role": "system", "content": sys_text}]
        for idx, m in enumerate(messages):
            role = "assistant" if m.get("role") == "assistant" else "user"
            entry: Dict = {"role": role, "content": str(m.get("content", ""))}
            if image_data_url and idx == len(messages) - 1 and role == "user":
                _, b64 = _strip_data_url(image_data_url)
                entry["images"] = [b64]
            ol_msgs.append(entry)
        res = _http_post_json(ep, {"model": mdl, "messages": ol_msgs, "stream": False}, {})
        return str(res.get("message", {}).get("content", "")).strip()

    raise RuntimeError(f"Unsupported AI provider: {provider}")
