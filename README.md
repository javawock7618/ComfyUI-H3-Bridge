# ComfyUI-H3-Bridge

[日本語 README はこちら](./README.ja.md)

An all-in-one **MiniMax-H3** ComfyUI custom node for **Video A–B Bridge**, **Head Cut → Video B**, **Video A Extend**, **Video A Loop**, and **Video A Retake**, featuring an interactive timeline UI with playback preview, lightweight filmstrip trimmer (`🎞 ON / OFF`), audio waveform view, collapsible I/O slots, vertical resize support, reference image slots (0–4), aspect-matched Pass 2 Latent Upscale, VideoDeflicker, and smooth overlap blending.

Compatible with both **Nodes 1.0** and **Nodes 2.0 (Frontend 1.61+)**.

> **Note:** This custom node was created with **Gemini**. Released under the **GNU General Public License v3.0 (GPL-3.0)** — see [LICENSE](./LICENSE).

---

## What's New in v0.2.3

- **Source Audio Driven (`Src Audio Driven`, Default ON)**:
  - Automatically reuses remaining source video audio to drive MiniMax-H3 audio-synchronized video generation whenever source audio exists in the generated span:
    - **`a_extend`**: Uses trimmed tail audio after `a_end`. If the extension exceeds the remaining source audio, locks the covered portion and seamlessly lets H3 generate the continuation tail (hybrid mode).
    - **`a_retake`**: Drives the interior retake span with the original audio and preserves 100% lossless original Video A audio in `combined_audio`.
    - **`head_b`**: Uses trimmed leading audio before `b_start` (with seamless hybrid head generation if the head cut is longer than the available source audio).
  - Keeps the video `noise_mask` at `1.0` (unrestricted video motion) while locking only the covered audio latent tokens (`0.0`).
  - Bypasses `VAEDecodeAudio` for lossless raw audio passthrough whenever the source audio covers 100% of the generated span.
  - Added a **`Src Audio Driven`** toggle at the top of the right-hand Sampler panel (saved in `timeline_state`, preserving full backward compatibility with existing workflows).

## What's New in v0.2.2

- **Exact Source Aspect-Ratio & Isotropic 1/2 Pass 1 → Pass 2 Alignment**:
  - Automatically matches Pass 1 resolution `(width, height)` to the source video's actual aspect ratio and prefers an exact isotropic 1/2 scale of Pass 2 (`upscale_width / 2`, `upscale_height / 2`) when valid (e.g., `1920×1088` → Pass 1 `960×544` → Pass 2 `1920×1088`, `0.00%` aspect distortion and exact `2.000x` scaling).
  - Eliminates subtle background warping and seam drift across all 5 modes (`ab`, `head_b`, `a_extend`, `a_loop`, `a_retake`).
- **Faster Pipeline & Lower Peak RAM/VRAM**:
  - Added Pass 1 conditioning/guide and Pass 2 reference conditioning CPU LRU cache (skips redundant CLIP and guide encoding on re-runs with different seeds).
  - Pre-allocated single-buffer overlap assembly with GPU chunked bicubic interpolation, eliminating redundant full-clip intermediate copies.
  - Preserved clean Pass 1 audio latents for Pass 2 upscaling and unified `NestedTensor` device alignment.
- **Seam & Guide Reliability Fixes**:
  - Separated generation guide length (`offset_frames`) from tight 5-frame smoothstep (S-curve) combine blending.
  - Fixed Pass 2 `MiniMaxH3AddGuide` `up_latent` propagation and padded short boundary guides (`< offset`) consistently across Pass 1 and Pass 2 in all modes.
  - Aligned `a_retake` frame count strictly inside the interior region so boundary seams remain intact.
  - Added ComfyUI V3 Autogrow (`ref_images`) support for `MiniMaxH3ReferenceToVideo` and `"hidden": {"unique_id": "UNIQUE_ID"}` for reliable stage progress updates.
- **Frontend Stability**:
  - Throttled resize waveform/state updates and prevented `control_after_generate` conflicts.

## Previous Highlights (v0.2.0)

- **Video A Extend (`a_extend`) Mode**: Extend trimmed Video A forward (Video B not required / locked).
- **Lightweight Filmstrip & `🎞 ON / OFF` Toggle**: Dedicated offscreen thumbnail decoder with fixed timeline caching.
- **Collapsible I/O Slots (`▾ I/O` / `▸ I/O`)**: Connection count badge (`in→out`), Nodes 1.0 / 2.0 compatible, preserved across reloads and copies.
- **Vertical Resize & Aspect-Synced Upscale W/H Swap**.

---

## Supported Modes

| Mode | Required Video | Description |
| :--- | :--- | :--- |
| **Video A → Bridge → Video B** (`ab`) | Video A + Video B | Generates a smooth bridge connecting trimmed Video A to trimmed Video B. |
| **Head Cut → Video B** (`head_b`) | Video B | Generates a leading cut that flows smoothly into Video B. |
| **Video A Extend** (`a_extend`) | Video A | Extends the end of trimmed Video A forward. |
| **Video A Loop** (`a_loop`) | Video A | Generates a looping transition from the end of Video A back to its start. |
| **Video A Retake** (`a_retake`) | Video A | Regenerates an interior trimmed range of Video A while keeping the original total frame count and surrounding segments intact. *(Requires an interior trim range; edge trims show a warning.)* |

---

## Installation

### ComfyUI Registry / ComfyUI-Manager
Search for **`ComfyUI-H3-Bridge`** (`comfyui-h3-bridge`) or install via CLI:
```bash
comfy node registry-install comfyui-h3-bridge
```

### Manual Installation
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/javawock7618/ComfyUI-H3-Bridge.git
cd ComfyUI-H3-Bridge
pip install -r requirements.txt
```
Restart ComfyUI and hard-reload your browser (`Ctrl + F5` / `Cmd + Shift + R`).

See [workflows/ComfyUI-H3-Bridge-example.json](./workflows/ComfyUI-H3-Bridge-example.json) for an example workflow.

---

## License

GNU General Public License v3.0 (GPL-3.0) — see [LICENSE](./LICENSE).
