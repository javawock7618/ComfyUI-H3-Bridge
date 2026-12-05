# ComfyUI-H3-Bridge

[日本語版 README はこちら](./README.ja.md)

An all-in-one ComfyUI custom node for **MiniMax-H3** video bridging: generate intermediate bridges between Video A and Video B, leading head cuts, trailing video extensions (**Video A Extend**), seamless loops, or interior retakes—complete with timeline preview, lightweight frame-strip trimming with ON/OFF toggle, waveform inspection, collapsible I/O slots, vertical resize support, persistent prompts/reference images, optional latent upscaling (with automatic aspect-ratio orientation swap) and deflickering, and overlap-blended assembly.

Compatible with both **Nodes 1.0** and **Nodes 2.0**.

> **Note:** This custom node was created with **Gemini** and is released under the **GNU General Public License v3.0 (GPL-3.0)** — see [LICENSE](LICENSE).

---

## What's New in v0.2.0

- **Video A Extend (`a_extend`) Mode**: The mirror counterpart to `Head Cut -> Video B`. Continues directly after the end of trimmed Video A (`Video A -> Generated Extension`) without requiring Video B.
- **Lightweight Filmstrip & `🎞 ON / OFF` Toggle**: Uses a dedicated off-screen `<video>` decoder with fixed full-timeline caching so dragging trim handles never triggers stuttering or re-decoding. Includes an `🎞 ON / OFF` button (persisted across reloads) to disable thumbnails completely when desired.
- **Collapsible I/O Slots (`▾ I/O` / `▸ I/O`)**: Collapse or expand input/output sockets with a live connection-count badge (e.g. `(4→2)`), safe across Nodes 1.0 & Nodes 2.0, copy/paste, and workflow tab switching.
- **Vertical Resize Support**: Dragging the node taller smoothly expands the internal preview stage across both Nodes 1.0 and Nodes 2.0 (Frontend 1.61+).
- **Auto-Swap `Upscale W / H` by Aspect Ratio**: Switching `Aspect Ratio` between portrait (`9:16`, `3:4`) and landscape (`16:9`, `4:3`, `21:9`) automatically swaps `Upscale W` and `Upscale H` in the UI, with a matching backend safeguard at runtime.

---

## Bridge Modes & Assembly Order

- **`ab` (Video A -> Bridge -> Video B)**: Uses Video A tail and Video B head as guides and overlap-blends `Video A -> Generated Bridge -> Video B`.
  ![Mode AB](assets/mode_ab.png)
- **`head_b` (Head Cut -> Video B)**: Locks Video A, generates a leading cut into Video B, and overlap-blends `Generated Cut -> Video B`.
  ![Mode Head B](assets/mode_head_b.png)
- **`a_extend` (Video A Extend — Video A -> Extend)**: Locks Video B, uses the trailing `overlap_offset` frames and audio of trimmed Video A as the start guide only, and overlap-blends `Video A -> Generated Extension`.
- **`a_loop` (Video A Loop)**: Locks Video B, uses Video A tail as start guide and Video A head as end guide, trims the trailing overlap portion from the generated segment during assembly, and overlap-blends `Video A + Trimmed Generated Bridge` so repeat playback loops smoothly back to the start.
  ![Mode A Loop](assets/mode_a_loop.png)
- **`a_retake` (Video A Retake)**: Locks Video B and splits Video A by trim bounds into leading (`[0, a_start]`), retake (`[a_start, a_end]`), and trailing (`[a_end, 1]`) segments, aligning the output frame count and audio duration to the original Video A.
  - **Interior range required**: Both leading and trailing segments must remain (`a_start > 0` and `a_end < 1`). Selecting either edge shows a real-time warning (`Warning: Retake requires interior trim`) and halts execution safely.
  ![Mode A Retake](assets/mode_a_retake.png)

---

## Overview & Layout

1. **Top Sockets (Inputs & Outputs)**
   - **Inputs**: `model` (`MODEL`), `clip` (`CLIP`), `vae_video` (`VAE`), `vae_audio` (`VAE`), optional `prompt_input` (`STRING`), optional `latent_upscale_model` (`LATENT_UPSCALE_MODEL`), and optional `optical_flow_model` (`*`).
   - **Outputs**: `cut_image` (`IMAGE`), `cut_audio` (`AUDIO`), `combined_image` (`IMAGE`), `combined_audio` (`AUDIO`), and `fps` (`FLOAT`).
2. **Left Column — Timeline, Trim Bar, Waveform, Reference Images & Prompt**
   - **Top Status & Mode Bar**: Collapsible `▾ I/O` button, active duration readout for A / Bridge (or Extend) / B, 5 mode buttons (`ab`, `head_b`, `a_extend`, `a_loop`, `a_retake`), and a live progress bar (`0%`–`100%`).
   - **Video A / Bridge / Video B Track Row**:
     - **Video A & Video B Slots**: Load clips via drag-and-drop or the folder button. Includes a preview player above a frame-strip trim bar with `🎞 ON / OFF` toggle, `-` / `1.0x` / `+` zoom controls, draggable trim handles (`Shift + Click` snaps the nearest handle), and playback/volume/mute controls.
     - **Bridge / Extend Slot**: Sets generated duration (`bridgeSec`) via slider or direct numeric input.
   - **Audio Waveform Section**: Visualizes Video A and Video B waveforms with active trimmed ranges and the bridge region.
   - **Reference Images Section (`REF 0`–`REF 3`)**: Four optional image slots supporting drop, folder picker, clear (`×`), and drag-and-drop reordering.
   - **Prompt Section**: Multiline prompt box with a `prompt_input` (`STRING`) connection indicator and quick connect/unlink button.
3. **Right Column — Sampler & Upscale Panel**
   - Controls for `overlap_offset` (`5`, `22`, `39`, `56`), `aspect_ratio`, `megapixels`, `sampler_name`, `scheduler`, `steps`, `cfg`, `noise_seed` (with post-run seed mode selector: Fixed / +1 / -1 / Randomize), `ref_image_size`, `enable_latent_upscale`, `latent_upscale_steps`, `upscale_width`, `upscale_height` (auto-swapped on aspect ratio orientation change), `enable_deflicker`, `deflicker_strength`, and `fps`, plus a `Compact` / `Expand` toggle.

---

## Progress Stages

- `Conditioning...` (15%): Loading media/guides and preparing conditioning
- `Sampling...` (40%–65%): Running sampling
- `Upscaling...` (65%): Running latent upscale when `enable_latent_upscale` is enabled
- `VAE decoding...` (82%): Decoding video and audio latents and resizing
- `Deflickering...` (91%): Running deflicker when `enable_deflicker` is enabled
- `Combining timeline...` (94%): Assembling and overlap-blending output tracks
- `Completed` (100%): Finished

---

## Unconnected Optional Model Fallback

- If `enable_latent_upscale` is enabled without `latent_upscale_model` connected, upscaling is skipped and execution continues at base resolution.
- If `enable_deflicker` is enabled without `optical_flow_model` connected, execution completes using built-in temporal luminance smoothing and frame blending.

---

## Installation

1. Clone or place `ComfyUI-H3-Bridge` inside `ComfyUI/custom_nodes/`:
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/javawock7618/ComfyUI-H3-Bridge.git
   ```
2. Install dependencies if needed:
   ```bash
   pip install -r ComfyUI-H3-Bridge/requirements.txt
   ```
3. Restart ComfyUI and hard-reload your browser (`Ctrl + F5` / `Cmd + Shift + R`).
4. See [workflows/ComfyUI-H3-Bridge-example.json](workflows/ComfyUI-H3-Bridge-example.json) for an example workflow.

---

## License

GNU General Public License v3.0 (GPL-3.0) — see [LICENSE](LICENSE).
