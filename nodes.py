import base64
from collections import OrderedDict
import gc
import io
import inspect
import json
import math
import os
import numpy as np
import torch
import folder_paths
import nodes


_BRIDGE_COND_CACHE = OrderedDict()
_BRIDGE_COND_CACHE_MAX = 4


def _file_fingerprint(rel_path: str):
    if not rel_path or str(rel_path).strip() in ("", "none"):
        return ("", 0, 0)
    try:
        full_path = folder_paths.get_annotated_filepath(str(rel_path).strip())
        if full_path and os.path.exists(full_path):
            st = os.stat(full_path)
            return (str(rel_path).strip(), int(st.st_mtime_ns), int(st.st_size))
    except Exception:
        pass
    return (str(rel_path).strip(), 0, 0)


def _is_nested_tensor(obj) -> bool:
    return (
        obj is not None
        and not isinstance(obj, torch.Tensor)
        and hasattr(obj, "unbind")
        and callable(getattr(obj, "unbind", None))
    )


def _clone_to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu").clone()
    if _is_nested_tensor(obj):
        try:
            return type(obj)(tuple(_clone_to_cpu(t) for t in obj.unbind()))
        except Exception:
            return obj
    if isinstance(obj, dict):
        return {k: _clone_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_to_cpu(v) for v in obj)
    return obj


def _align_latent_dict_devices(latent_dict: dict) -> dict:
    """Ensure all NestedTensor members in `samples` and `noise_mask` share the exact same device."""
    if not isinstance(latent_dict, dict) or "samples" not in latent_dict:
        return latent_dict
    samples = latent_dict["samples"]
    out = dict(latent_dict)
    tgt_dev = None
    try:
        import comfy.model_management as mm
        tgt_dev = mm.intermediate_device()
    except Exception:
        tgt_dev = None

    if _is_nested_tensor(samples):
        mems = list(samples.unbind())
        if tgt_dev is None:
            for t in mems:
                if isinstance(t, torch.Tensor):
                    tgt_dev = t.device
                    break
        if tgt_dev is not None:
            out["samples"] = type(samples)(tuple(t.to(device=tgt_dev) if isinstance(t, torch.Tensor) else t for t in mems))
    elif isinstance(samples, torch.Tensor):
        if tgt_dev is None:
            tgt_dev = samples.device
        else:
            out["samples"] = samples.to(device=tgt_dev)

    if tgt_dev is not None and "noise_mask" in out and out["noise_mask"] is not None:
        nm = out["noise_mask"]
        if _is_nested_tensor(nm):
            out["noise_mask"] = type(nm)(tuple(t.to(device=tgt_dev) if isinstance(t, torch.Tensor) else t for t in nm.unbind()))
        elif isinstance(nm, torch.Tensor):
            out["noise_mask"] = nm.to(device=tgt_dev)
    return out


def _cache_get(key):
    entry = _BRIDGE_COND_CACHE.get(key)
    if entry is None:
        return None
    _BRIDGE_COND_CACHE.move_to_end(key)
    return _clone_to_cpu(entry)


def _cache_put(key, value):
    _BRIDGE_COND_CACHE[key] = _clone_to_cpu(value)
    _BRIDGE_COND_CACHE.move_to_end(key)
    while len(_BRIDGE_COND_CACHE) > _BRIDGE_COND_CACHE_MAX:
        _BRIDGE_COND_CACHE.popitem(last=False)


def _soft_free_vram():
    try:
        import comfy.model_management as mm
        mm.soft_empty_cache()
    except Exception:
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


def _get_total_vram_gb() -> float:
    try:
        if torch.cuda.is_available():
            import comfy.model_management as mm
            dev = mm.get_torch_device()
            return float(torch.cuda.get_device_properties(dev).total_memory) / float(1024 ** 3)
    except Exception:
        pass
    return 0.0


def _release_cloned_patcher(patcher, original_patcher):
    """Unload and detach temporary cloned ModelPatcher from ComfyUI's current_loaded_models."""
    if patcher is None or patcher is original_patcher:
        return
    unloaded = False
    try:
        import comfy.model_management as mm
        loaded = getattr(mm, "current_loaded_models", None)
        if isinstance(loaded, list):
            for idx in range(len(loaded) - 1, -1, -1):
                lm = loaded[idx]
                if getattr(lm, "model", None) is patcher:
                    try:
                        lm.model_unload()
                    except Exception:
                        pass
                    loaded.pop(idx)
                    unloaded = True
    except Exception:
        pass
    try:
        opts = getattr(patcher, "model_options", None)
        if isinstance(opts, dict):
            opts.pop("context_handler", None)
            opts["transformer_options"] = {}
            for k in list(opts.keys()):
                if k != "transformer_options":
                    opts.pop(k, None)
    except Exception:
        pass
    try:
        for attr in ("wrappers", "callbacks"):
            d = getattr(patcher, attr, None)
            if isinstance(d, dict):
                d.clear()
    except Exception:
        pass
    if unloaded:
        _soft_free_vram()


def _has_existing_context_windows(model) -> bool:
    try:
        opts = getattr(model, "model_options", None)
        if isinstance(opts, dict) and opts.get("context_handler") is not None:
            return True
        wrappers = getattr(model, "wrappers", None)
        if isinstance(wrappers, dict):
            for wk, wmap in wrappers.items():
                if "outer_sample" in str(wk).lower() and isinstance(wmap, dict) and "h3_context_chain_ccw" in wmap:
                    return True
    except Exception:
        pass
    return False


def _strip_minimax_refs(cond_list):
    """Return a shallow copy of CONDITIONING with 'minimax_refs' removed for fast, low-VRAM Pass 2."""
    if not isinstance(cond_list, (list, tuple)):
        return cond_list
    out = []
    for item in cond_list:
        if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], dict):
            new_d = {k: v for k, v in item[1].items() if k != "minimax_refs"}
            out.append([item[0], new_d])
        else:
            out.append(item)
    return out


def _calc_pass2_ccw_window(model, total_frames: int, up_w: int, up_h: int):
    """Return (win_frames, ov_frames, vram_gb) for Pass 2 sequential chained-ccw on <=25GB GPUs,
    or (0, 0, vram_gb) when single-pass fits comfortably in dedicated VRAM."""
    vram_gb = _get_total_vram_gb()
    if _has_existing_context_windows(model):
        return 0, 0, vram_gb
    if vram_gb <= 0.0 or vram_gb > 25.0:
        return 0, 0, vram_gb
    mp = (float(up_w) * float(up_h)) / 1_000_000.0
    if vram_gb <= 18.0:
        if mp >= 1.80:
            win_frames, ov_frames = 73, 22
        elif mp >= 1.20:
            win_frames, ov_frames = 90, 22
        else:
            return 0, 0, vram_gb
    else:
        if mp >= 1.80:
            win_frames, ov_frames = 90, 22
        elif mp >= 1.20:
            win_frames, ov_frames = 107, 22
        else:
            return 0, 0, vram_gb
    if int(total_frames) <= win_frames:
        return 0, 0, vram_gb
    return win_frames, ov_frames, vram_gb


def _sanitize_audio_dict(audio_dict: dict) -> dict:
    if not isinstance(audio_dict, dict):
        return audio_dict
    wf = audio_dict.get("waveform")
    if isinstance(wf, torch.Tensor) and wf.numel() > 0:
        wf_clean = torch.nan_to_num(wf.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0).clamp(-1.0, 1.0).contiguous()
        return {"waveform": wf_clean, "sample_rate": int(audio_dict.get("sample_rate", 44100))}
    return audio_dict


def _calc_h3_frame_length(duration_sec: float, fps: float = 24.0) -> int:
    raw = max(5, int(round(float(duration_sec) * float(fps))))
    return raw + (5 - (raw % 17)) % 17


def _parse_aspect_ratio_pair(aspect_ratio: str):
    ratio_map = {
        "16:9 (Landscape Widescreen)": (16.0, 9.0),
        "16:9": (16.0, 9.0),
        "9:16 (Portrait Widescreen)": (9.0, 16.0),
        "9:16": (9.0, 16.0),
        "4:3 (Standard)": (4.0, 3.0),
        "4:3": (4.0, 3.0),
        "3:4 (Portrait Standard)": (3.0, 4.0),
        "3:4": (3.0, 4.0),
        "1:1 (Square)": (1.0, 1.0),
        "1:1": (1.0, 1.0),
        "21:9 (Cinema Ultrawide)": (21.0, 9.0),
        "21:9": (21.0, 9.0),
    }
    return ratio_map.get(aspect_ratio, (9.0, 16.0))


def _calc_resolution_for_ratio(target_ar: float, megapixels: float, multiple: int = 32, exact_half_candidate=None):
    """
    Pick (w, h) both multiples of `multiple` near `megapixels` that minimize aspect ratio distortion
    relative to `target_ar`. When `exact_half_candidate` (e.g. up_w/2, up_h/2 = 960x544 for 1920x1088)
    is a valid multiple of `multiple` and within a reasonable range of `megapixels`, prefer it so
    Pass 1 -> Pass 2 latent upscaling runs at an exact isotropic 2.000x scale with 0.00% stretch.
    """
    mp = max(0.05, float(megapixels))
    m = max(16, int(multiple))
    ar = max(0.1, float(target_ar))
    total_pixels = mp * 1_000_000.0

    candidates = []
    if exact_half_candidate is not None:
        hw, hh = exact_half_candidate
        if hw >= m and hh >= m and (hw % m == 0) and (hh % m == 0):
            px_ratio = (hw * hh) / total_pixels
            # Prefer exact isotropic 1/2 scale when within [0.75x .. 1.35x] of target megapixels
            if 0.75 <= px_ratio <= 1.35:
                ar_err = abs((float(hw) / float(hh)) / ar - 1.0)
                if ar_err <= 0.015:
                    return int(hw), int(hh)
            candidates.append((int(hw), int(hh)))

    ideal_h = math.sqrt(total_pixels / ar)
    h_center = max(m, int(round(ideal_h / m)) * m)
    for dh in range(-4, 5):
        h = max(m, h_center + dh * m)
        w_ideal = h * ar
        w_center = max(m, int(round(w_ideal / m)) * m)
        for dw in (-1, 0, 1):
            w = max(m, w_center + dw * m)
            candidates.append((int(w), int(h)))

    best_score = None
    best_pair = (max(m, int(round(math.sqrt(total_pixels * ar) / m)) * m), h_center)
    for w, h in candidates:
        ar_err = abs((float(w) / float(h)) / ar - 1.0)
        px_err = abs((float(w) * float(h)) / total_pixels - 1.0)
        # Strongly prioritize exact aspect ratio match (12x weight) to prevent background warping at seams
        score = ar_err * 12.0 + px_err * 0.45
        if best_score is None or score < best_score:
            best_score = score
            best_pair = (w, h)
    return best_pair


def _calc_resolution(aspect_ratio: str, megapixels: float, multiple: int = 32):
    rw, rh = _parse_aspect_ratio_pair(aspect_ratio)
    return _calc_resolution_for_ratio(rw / rh, megapixels, multiple=multiple)



def _load_single_ref_image(rel_path, width: int, height: int):
    if not rel_path or str(rel_path).strip() in ("", "none"):
        return None
    full_path = folder_paths.get_annotated_filepath(str(rel_path).strip())
    if not full_path or not os.path.exists(full_path):
        return None
    try:
        from PIL import Image
        with Image.open(full_path) as im:
            rgb = im.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            t = torch.from_numpy(arr).unsqueeze(0)
            return _resize_image_batch_to(t, width, height)
    except Exception:
        return None


def _get_resize_device():
    try:
        if torch.cuda.is_available():
            import comfy.model_management as mm
            return mm.get_torch_device()
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            return torch.device("cuda")
    except Exception:
        pass
    return torch.device("cpu")


def _resize_chunk(chunk: torch.Tensor, width: int, height: int, dev) -> torch.Tensor:
    with torch.no_grad():
        if chunk.shape[1] == height and chunk.shape[2] == width:
            out = chunk.to(device="cpu", dtype=torch.float32)
            return out
        use_gpu = (dev is not None and getattr(dev, "type", "cpu") != "cpu")
        if use_gpu:
            try:
                nchw = chunk.to(device=dev, dtype=torch.float32, non_blocking=False).permute(0, 3, 1, 2)
                resized = torch.nn.functional.interpolate(nchw, size=(height, width), mode="bicubic", align_corners=False)
                resized.clamp_(0.0, 1.0)
                return resized.permute(0, 2, 3, 1).to("cpu").contiguous()
            except RuntimeError:
                _soft_free_vram()
        nchw = chunk.to(device="cpu", dtype=torch.float32).permute(0, 3, 1, 2)
        resized = torch.nn.functional.interpolate(nchw, size=(height, width), mode="bicubic", align_corners=False)
        resized.clamp_(0.0, 1.0)
        return resized.permute(0, 2, 3, 1).contiguous()


def _resize_image_batch_to(images: torch.Tensor, width: int, height: int, chunk_size: int = 16) -> torch.Tensor:
    if images is None or not isinstance(images, torch.Tensor) or images.numel() == 0:
        return torch.zeros((1, height, width, 3), dtype=torch.float32)
    n = int(images.shape[0])
    if images.shape[1] == height and images.shape[2] == width and images.dtype == torch.float32 and images.device.type == "cpu":
        return images
    dev = _get_resize_device()
    if n <= chunk_size:
        return _resize_chunk(images, width, height, dev)
    out = torch.empty((n, height, width, 3), dtype=torch.float32)
    _write_resized_into_buffer(images, out, 0, width, height, chunk_size=chunk_size, dev=dev)
    return out


def _write_resized_into_buffer(
    src_frames: torch.Tensor,
    dst_buf: torch.Tensor,
    dst_start: int,
    width: int,
    height: int,
    chunk_size: int = 16,
    dev=None,
) -> int:
    if src_frames is None or not isinstance(src_frames, torch.Tensor) or src_frames.shape[0] == 0:
        return 0
    if dev is None:
        dev = _get_resize_device()
    n = int(src_frames.shape[0])
    same_size = (src_frames.shape[1] == height and src_frames.shape[2] == width)
    with torch.no_grad():
        for i in range(0, n, chunk_size):
            j = min(n, i + chunk_size)
            chunk = src_frames[i:j]
            if same_size:
                dst_buf[dst_start + i : dst_start + j].copy_(chunk.to(device="cpu", dtype=torch.float32))
            else:
                dst_buf[dst_start + i : dst_start + j].copy_(_resize_chunk(chunk, width, height, dev))
    return n


def _assemble_segments_with_overlap(
    segments,
    width: int,
    height: int,
    ov: int,
    chunk_size: int = 16,
) -> torch.Tensor:
    """
    Pre-allocate a single CPU output tensor and write/blend segments in chunks.
    Eliminates full-clip intermediate resized copies (va_out / vb_out / a_plus_cut)
    to keep peak RAM low and avoid OS swap stalls.
    """
    valid = [
        seg for seg in segments
        if isinstance(seg, torch.Tensor) and seg.ndim == 4 and seg.shape[0] > 0
    ]
    if not valid:
        return torch.zeros((1, height, width, 3), dtype=torch.float32)

    total = int(valid[0].shape[0])
    ov_list = []
    for seg in valid[1:]:
        n_seg = int(seg.shape[0])
        n_ov = max(0, min(int(ov), total, n_seg))
        ov_list.append(n_ov)
        total += n_seg - n_ov

    dev = _get_resize_device()
    dst = torch.empty((total, height, width, 3), dtype=torch.float32)
    cur_len = _write_resized_into_buffer(valid[0], dst, 0, width, height, chunk_size=chunk_size, dev=dev)

    with torch.no_grad():
        for seg, n_ov in zip(valid[1:], ov_list):
            n_seg = int(seg.shape[0])
            if n_ov > 0:
                ov_part = _resize_image_batch_to(seg[:n_ov], width, height, chunk_size=chunk_size)
                t = torch.linspace(
                    1.0 / (n_ov + 1),
                    n_ov / (n_ov + 1),
                    steps=n_ov,
                    dtype=torch.float32,
                )
                # Smoothstep (S-curve) blend minimizes background ghosting/warping at seams
                alphas = (t * t * (3.0 - 2.0 * t)).view(n_ov, 1, 1, 1)
                tail_view = dst[cur_len - n_ov : cur_len]
                tail_view.mul_(1.0 - alphas).add_(ov_part * alphas)
                del ov_part, alphas
            rem = n_seg - n_ov
            if rem > 0:
                _write_resized_into_buffer(seg[n_ov:], dst, cur_len, width, height, chunk_size=chunk_size, dev=dev)
                cur_len += rem

    return dst


def _adjust_interior_frame_count(frames: torch.Tensor, target_frames: int, protect_edges: int = 5) -> torch.Tensor:
    """
    Adjust frame count strictly within the interior [protect_edges : n - protect_edges]
    so boundary crossfade frames are never dropped or duplicated.
    """
    if frames is None or not isinstance(frames, torch.Tensor) or frames.ndim != 4:
        return frames
    cur_f = int(frames.shape[0])
    target = max(1, int(target_frames))
    if cur_f == target or cur_f <= 0:
        return frames

    edge = max(0, min(int(protect_edges), (cur_f - 1) // 2))
    reg_s = edge
    reg_e = max(reg_s + 1, cur_f - edge)

    if cur_f > target:
        excess = cur_f - target
        reg_len = reg_e - reg_s
        if reg_len > excess:
            drop_offsets = set(
                int(round((i + 0.5) * reg_len / float(excess)))
                for i in range(excess)
            )
            # Ensure exact count in case of rounding collision
            cur_off = 0
            while len(drop_offsets) < excess and cur_off < reg_len:
                drop_offsets.add(cur_off)
                cur_off += 1
            keep_idx = [
                idx_f for idx_f in range(cur_f)
                if not (reg_s <= idx_f < reg_e and (idx_f - reg_s) in drop_offsets)
            ]
            return frames[keep_idx[:target]].contiguous()
        # Fallback if interior is smaller than excess: trim around center
        mid = cur_f // 2
        half_rm = excess // 2
        rm_s = max(0, mid - half_rm)
        rm_e = min(cur_f, rm_s + excess)
        return torch.cat([frames[:rm_s], frames[rm_e:]], dim=0)[:target].contiguous()

    # cur_f < target: smoothly interpolate interior frames
    out = frames
    need = target - cur_f
    for k in range(need):
        n_now = int(out.shape[0])
        if n_now >= 2:
            e_now = max(1, min(int(protect_edges), n_now // 2))
            lo = e_now
            hi = max(lo, n_now - e_now)
            frac = (k + 0.5) / float(need)
            insert_at = max(1, min(n_now - 1, int(round(lo + frac * max(1, hi - lo)))))
            blended_f = 0.5 * (out[insert_at - 1 : insert_at] + out[insert_at : insert_at + 1])
            out = torch.cat([out[:insert_at], blended_f, out[insert_at:]], dim=0).contiguous()
        else:
            out = torch.cat([out, out[-1:]], dim=0).contiguous()
    return out


def _trim_audio_dict(audio: dict, start_sec: float, end_sec: float) -> dict:
    if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        return {"waveform": torch.zeros((1, 1, 44100), dtype=torch.float32), "sample_rate": 44100}
    wf = audio["waveform"]
    sr = int(audio["sample_rate"])
    if not isinstance(wf, torch.Tensor) or wf.numel() == 0 or sr <= 0:
        return {"waveform": torch.zeros((1, 1, sr if sr > 0 else 44100), dtype=torch.float32), "sample_rate": sr if sr > 0 else 44100}
    total_samples = wf.shape[-1]
    s_idx = max(0, min(total_samples - 1, int(round(start_sec * sr))))
    e_idx = max(s_idx + 1, min(total_samples, int(round(end_sec * sr))))
    return {"waveform": wf[..., s_idx:e_idx].contiguous(), "sample_rate": sr}


def _extend_with_overlap(base_frames: torch.Tensor, add_frames: torch.Tensor, ov: int) -> torch.Tensor:
    if base_frames is None or base_frames.shape[0] == 0:
        return add_frames.contiguous()
    if add_frames is None or add_frames.shape[0] == 0:
        return base_frames.contiguous()
    h, w = int(base_frames.shape[1]), int(base_frames.shape[2])
    return _assemble_segments_with_overlap([base_frames, add_frames], w, h, ov)


def _concat_audio_with_overlap(aud_first: dict, aud_second: dict, ov_sec: float) -> dict:
    if not isinstance(aud_first, dict) or not isinstance(aud_first.get("waveform"), torch.Tensor) or aud_first["waveform"].numel() == 0:
        return aud_second
    if not isinstance(aud_second, dict) or not isinstance(aud_second.get("waveform"), torch.Tensor) or aud_second["waveform"].numel() == 0:
        return aud_first
    sr = int(aud_first.get("sample_rate", 44100))
    wf1 = aud_first["waveform"].to(torch.float32)
    wf2 = aud_second["waveform"].to(torch.float32)
    if wf1.ndim == 2:
        wf1 = wf1.unsqueeze(0)
    if wf2.ndim == 2:
        wf2 = wf2.unsqueeze(0)
    ch = max(wf1.shape[1], wf2.shape[1])
    if wf1.shape[1] < ch:
        wf1 = torch.cat([wf1, torch.zeros((wf1.shape[0], ch - wf1.shape[1], wf1.shape[-1]), dtype=torch.float32)], dim=1)
    if wf2.shape[1] < ch:
        wf2 = torch.cat([wf2, torch.zeros((wf2.shape[0], ch - wf2.shape[1], wf2.shape[-1]), dtype=torch.float32)], dim=1)
    ov_samples = max(0, min(int(round(ov_sec * sr)), wf1.shape[-1], wf2.shape[-1]))
    if ov_samples <= 0:
        return {"waveform": torch.cat([wf1, wf2], dim=-1).contiguous(), "sample_rate": sr}
    fade = torch.linspace(0.0, 1.0, steps=ov_samples, device=wf1.device, dtype=wf1.dtype).view(1, 1, ov_samples)
    ov_mix = wf1[..., -ov_samples:] * (1.0 - fade) + wf2[..., :ov_samples] * fade
    out_wf = torch.cat([wf1[..., :-ov_samples], ov_mix, wf2[..., ov_samples:]], dim=-1).contiguous()
    return {"waveform": out_wf, "sample_rate": sr}


def _audio_duration_sec(audio: dict) -> float:
    if not isinstance(audio, dict):
        return 0.0
    wf = audio.get("waveform")
    sr = int(audio.get("sample_rate", 0) or 0)
    if not isinstance(wf, torch.Tensor) or wf.numel() == 0 or sr <= 0:
        return 0.0
    return float(wf.shape[-1]) / float(sr)


def _has_real_audio(audio: dict, min_sec: float = 0.05) -> bool:
    return _audio_duration_sec(audio) >= float(min_sec)


def _encode_driven_audio_latent(vae_audio, audio_dict: dict, template_a: torch.Tensor):
    """
    Encode source audio dict into an H3 audio latent aligned to `template_a` shape/device/dtype.
    Tries ComfyUI's registered VAEEncodeAudio / LTXVAudioVAEEncode first, then direct vae_audio.encode.
    """
    if vae_audio is None or not _has_real_audio(audio_dict, min_sec=0.02):
        return None

    clean_aud = _sanitize_audio_dict(audio_dict)
    z = None

    for cls_name, vae_key in (("VAEEncodeAudio", "vae"), ("LTXVAudioVAEEncode", "audio_vae")):
        try:
            res = _call_registered_node(cls_name, audio=clean_aud, **{vae_key: vae_audio})
            if res is not None and isinstance(res[0], dict) and isinstance(res[0].get("samples"), torch.Tensor):
                z = res[0]["samples"]
                break
        except Exception:
            z = None

    if z is None and hasattr(vae_audio, "encode"):
        try:
            wf = clean_aud["waveform"].to(torch.float32)
            sr = int(clean_aud.get("sample_rate", 44100))
            if wf.ndim == 2:
                wf = wf.unsqueeze(0)
            target_sr = int(getattr(vae_audio, "audio_sample_rate", sr) or sr)
            if sr > 0 and target_sr > 0 and sr != target_sr:
                try:
                    import torchaudio
                    wf = torchaudio.functional.resample(wf, sr, target_sr)
                except Exception:
                    new_len = max(1, int(round(wf.shape[-1] * float(target_sr) / float(sr))))
                    wf = torch.nn.functional.interpolate(wf, size=new_len, mode="linear", align_corners=False)
            try:
                z = vae_audio.encode(wf[:1].movedim(1, -1))
            except Exception:
                z = vae_audio.encode({"waveform": wf[:1], "sample_rate": target_sr})
        except Exception:
            z = None

    if not isinstance(z, torch.Tensor) or z.numel() == 0:
        return None

    if z.ndim == template_a.ndim - 1:
        z = z.unsqueeze(0)
    if z.ndim != template_a.ndim:
        return None
    if z.shape[0] != template_a.shape[0]:
        z = z[:1].expand(template_a.shape[0], *([-1] * (z.ndim - 1)))
    return z.to(device=template_a.device, dtype=template_a.dtype).contiguous()


def _apply_source_audio_driven_latent(
    latent_dict: dict,
    vae_audio,
    driven_audio_dict: dict,
    lock_start_ratio: float = 0.0,
    lock_end_ratio: float = 1.0,
    is_pass2: bool = False,
):
    """
    Inject source audio latent into the audio stream of an H3 NestedTensor((video, audio))
    and attach a full-shape broadcasted `noise_mask`:
      - Video stream mask is ALWAYS 1.0 (100% free video generation; zero stiffness)
      - Audio stream mask is 0.0 over [lock_start_ratio, lock_end_ratio] (source-audio locked)
        and 1.0 outside (H3 continues generating audio seamlessly if clip extends beyond source audio).
      - In Pass 2, audio mask is 0.0 everywhere to protect clean Pass 1 / source audio.
    """
    if not isinstance(latent_dict, dict) or "samples" not in latent_dict or vae_audio is None:
        return latent_dict, False, None

    samples = latent_dict["samples"]
    if not _is_nested_tensor(samples):
        return latent_dict, False, None

    members = list(samples.unbind())
    if len(members) < 2 or not isinstance(members[0], torch.Tensor) or not isinstance(members[1], torch.Tensor):
        return latent_dict, False, None

    v_lat = members[0]
    a_lat = members[1].clone()
    t_aud = int(a_lat.shape[-1])
    if t_aud <= 0:
        return latent_dict, False, None

    s_r = max(0.0, min(1.0, float(lock_start_ratio)))
    e_r = max(s_r, min(1.0, float(lock_end_ratio)))
    t_s = max(0, min(t_aud, int(round(t_aud * s_r))))
    t_e = max(t_s, min(t_aud, int(round(t_aud * e_r))))
    span = t_e - t_s
    if span <= 0:
        return latent_dict, False, None

    z_aud = _encode_driven_audio_latent(vae_audio, driven_audio_dict, a_lat)
    if z_aud is None:
        return latent_dict, False, None

    if tuple(z_aud.shape[:-1]) != tuple(a_lat.shape[:-1]):
        return latent_dict, False, None

    with torch.no_grad():
        z_t = int(z_aud.shape[-1])
        if z_t >= span:
            z_fit = z_aud[..., :span] if s_r <= 1e-4 else z_aud[..., -span:]
        else:
            pad_n = span - z_t
            pad_z = torch.zeros((*z_aud.shape[:-1], pad_n), dtype=z_aud.dtype, device=z_aud.device)
            z_fit = torch.cat([z_aud, pad_z], dim=-1) if s_r <= 1e-4 else torch.cat([pad_z, z_aud], dim=-1)

        a_lat[..., t_s:t_e] = z_fit

        # Preserve any existing video/audio noise_mask created by MiniMaxH3AddGuide!
        existing_nm = latent_dict.get("noise_mask")
        ex_v_mask = None
        ex_a_mask = None
        ex_extra_masks = []
        if existing_nm is not None:
            if _is_nested_tensor(existing_nm):
                ex_mems = list(existing_nm.unbind())
                if len(ex_mems) >= 1 and isinstance(ex_mems[0], torch.Tensor):
                    ex_v_mask = ex_mems[0]
                if len(ex_mems) >= 2 and isinstance(ex_mems[1], torch.Tensor):
                    ex_a_mask = ex_mems[1]
                if len(ex_mems) > 2:
                    ex_extra_masks = ex_mems[2:]
            elif isinstance(existing_nm, torch.Tensor):
                ex_v_mask = existing_nm

        def _broadcast_mask_to(mask_t, target_t, default_fill=1.0):
            if not isinstance(mask_t, torch.Tensor):
                return torch.full_like(target_t, float(default_fill))
            m = mask_t.detach().to(device=target_t.device, dtype=target_t.dtype)
            if tuple(m.shape) == tuple(target_t.shape):
                return m.clone()
            try:
                return torch.broadcast_to(m, target_t.shape).contiguous().clone()
            except Exception:
                return torch.full_like(target_t, float(default_fill))

        v_mask = _broadcast_mask_to(ex_v_mask, v_lat, default_fill=1.0)
        if is_pass2:
            a_mask = torch.zeros_like(a_lat)
        else:
            a_mask = _broadcast_mask_to(ex_a_mask, a_lat, default_fill=1.0)
            a_mask[..., t_s:t_e] = 0.0

        nt_cls = type(samples)
        a_lat_aligned = a_lat.to(device=v_lat.device)
        a_mask_aligned = a_mask.to(device=v_lat.device)

        new_members = [v_lat, a_lat_aligned]
        mask_members = [v_mask, a_mask_aligned]
        for idx_ex, extra in enumerate(members[2:]):
            ex_d = extra.to(device=v_lat.device) if isinstance(extra, torch.Tensor) else extra
            new_members.append(ex_d)
            if isinstance(ex_d, torch.Tensor):
                ex_m = ex_extra_masks[idx_ex] if idx_ex < len(ex_extra_masks) else None
                mask_members.append(_broadcast_mask_to(ex_m, ex_d, default_fill=1.0))

        out_latent = dict(latent_dict)
        out_latent["samples"] = nt_cls(tuple(new_members))
        out_latent["noise_mask"] = nt_cls(tuple(mask_members))
        return out_latent, True, a_lat_aligned.detach().to("cpu")


def _apply_deflicker(frames: torch.Tensor, strength: float = 0.35, optical_flow_model=None, in_place: bool = False) -> torch.Tensor:
    if frames is None or not isinstance(frames, torch.Tensor) or frames.shape[0] <= 1:
        return frames
    s = max(0.0, min(1.0, float(strength)))
    if s <= 0.0:
        return frames

    # Try registered VideoDeflicker node first if available
    deflicker_res = _call_registered_node(
        "VideoDeflicker",
        optical_flow=optical_flow_model,
        images=frames,
        strength=s,
        direction="bidirectional",
        threshold=0.5,
    )
    if deflicker_res and isinstance(deflicker_res[0], torch.Tensor) and deflicker_res[0].shape == frames.shape:
        return torch.clamp(deflicker_res[0].to(torch.float32), 0.0, 1.0)

    with torch.no_grad():
        if in_place and frames.device.type == "cpu" and frames.dtype == torch.float32 and frames.is_contiguous():
            out = frames
        else:
            out = frames.to(device="cpu", dtype=torch.float32).clone()
        n_f = int(out.shape[0])
        frame_means = torch.empty((n_f,), dtype=torch.float32)
        for i in range(n_f):
            f = out[i]
            frame_means[i] = (0.299 * f[..., 0].mean() + 0.587 * f[..., 1].mean() + 0.114 * f[..., 2].mean())
        padded = torch.cat([frame_means[:1], frame_means, frame_means[-1:]], dim=0)
        smooth_means = 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]
        gain = torch.clamp(smooth_means / torch.clamp(frame_means, min=1e-4), 0.75, 1.35)
        gain_blended = (1.0 - s) + s * gain
        w_cur = 1.0 - 0.175 * s
        w_prev = 0.175 * s
        prev_f = None
        for i in range(n_f):
            cur = out[i]
            cur.mul_(float(gain_blended[i].item()))
            if prev_f is not None:
                cur_orig = cur.clone()
                cur.mul_(w_cur).add_(prev_f, alpha=w_prev)
                prev_f = cur_orig
            else:
                prev_f = cur.clone()
            cur.clamp_(0.0, 1.0)
        return out


def _normalize_node_result(res):
    if res is None:
        return None
    if hasattr(res, "result"):
        inner = getattr(res, "result")
        if isinstance(inner, (tuple, list)):
            return list(inner)
        if inner is not None:
            return [inner]
    if hasattr(res, "args") and isinstance(getattr(res, "args"), (tuple, list)):
        return list(getattr(res, "args"))
    if isinstance(res, (tuple, list)):
        return list(res)
    try:
        return list(res)
    except TypeError:
        return [res]


def _call_registered_node(class_name: str, **kwargs):
    cls = nodes.NODE_CLASS_MAPPINGS.get(class_name)
    if cls is None:
        return None
    try:
        inst = cls()
    except Exception:
        inst = None
    fn_name = getattr(cls, "FUNCTION", None) or ("execute" if hasattr(cls, "execute") else None)
    target_obj = inst if (inst is not None and fn_name and hasattr(inst, fn_name)) else cls
    if not fn_name or not hasattr(target_obj, fn_name):
        return None
    fn = getattr(target_obj, fn_name)

    try:
        raw = fn(**kwargs)
        return _normalize_node_result(raw)
    except TypeError:
        pass

    # Fallback: match strictly against named parameters of the underlying function
    real_fn = getattr(fn, "__wrapped__", fn)
    try:
        sig = inspect.signature(real_fn)
    except Exception:
        sig = inspect.signature(fn)

    params = sig.parameters
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    allowed_kw_names = {
        pname
        for pname, p in params.items()
        if pname not in ("self", "cls", "args", "kwargs")
        and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }

    filtered = {}
    for k, v in kwargs.items():
        if k in ("self", "cls", "args", "kwargs"):
            continue
        if k in allowed_kw_names or accepts_varkw:
            filtered[k] = v

    for pname, param in params.items():
        if pname in ("self", "cls", "args", "kwargs") or pname in filtered:
            continue
        if param.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            continue
        if param.default is inspect.Parameter.empty:
            if pname == "optical_flow":
                filtered[pname] = kwargs.get("optical_flow")
            elif pname == "images":
                filtered[pname] = kwargs.get("images")
            elif pname == "strength":
                filtered[pname] = float(kwargs.get("strength", 0.35))
            elif pname == "direction":
                filtered[pname] = str(kwargs.get("direction", "bidirectional"))
            elif pname == "threshold":
                filtered[pname] = float(kwargs.get("threshold", 0.5))
            else:
                filtered[pname] = None

    try:
        raw = fn(**filtered)
        return _normalize_node_result(raw)
    except TypeError:
        if class_name == "MiniMaxH3ReferenceToVideo":
            return None
        raise


def _call_minimax_ref2v(base_kwargs: dict, ref_list: list):
    """
    Call MiniMaxH3ReferenceToVideo with an arbitrary number of reference images
    (not restricted to the 4 UI slots). Automatically adapts to both:
      1. ComfyUI V3 Autogrow (`ref_images={"ref_image_0": ..., "ref_image_4": ...}`)
      2. Flat keyword arguments (`ref_image_0=...`, `ref_image_1=...`, ...)
    """
    cls = nodes.NODE_CLASS_MAPPINGS.get("MiniMaxH3ReferenceToVideo")
    if cls is None:
        return None

    clean_refs = [img for img in (ref_list or []) if isinstance(img, torch.Tensor) and img.numel() > 0]
    ref_dict = {f"ref_image_{idx}": img for idx, img in enumerate(clean_refs)}

    # Inspect target signature to decide V3 Autogrow dict vs flat kwargs
    fn_name = getattr(cls, "FUNCTION", None) or ("execute" if hasattr(cls, "execute") else None)
    param_names = set()
    if fn_name and hasattr(cls, fn_name):
        fn_obj = getattr(cls, fn_name)
        real_fn = getattr(fn_obj, "__wrapped__", fn_obj)
        try:
            param_names = set(inspect.signature(real_fn).parameters.keys())
        except Exception:
            try:
                param_names = set(inspect.signature(fn_obj).parameters.keys())
            except Exception:
                param_names = set()

    if "ref_images" in param_names:
        kw_v3 = dict(base_kwargs)
        if ref_dict:
            kw_v3["ref_images"] = ref_dict
        res = _call_registered_node("MiniMaxH3ReferenceToVideo", **kw_v3)
        if res is not None:
            return res

    # Flat kwargs attempt with all refs (0..N-1)
    kw_flat = dict(base_kwargs)
    kw_flat.update(ref_dict)
    res = _call_registered_node("MiniMaxH3ReferenceToVideo", **kw_flat)
    if res is not None:
        return res

    # Fallback: cap to first 4 refs if an older node version rejects ref_image_4+
    if len(clean_refs) > 4:
        kw_flat4 = dict(base_kwargs)
        for idx in range(4):
            kw_flat4[f"ref_image_{idx}"] = clean_refs[idx]
        res = _call_registered_node("MiniMaxH3ReferenceToVideo", **kw_flat4)
        if res is not None:
            return res

    return _call_registered_node("MiniMaxH3ReferenceToVideo", **base_kwargs)


def _get_sampler_choices():
    defaults = [
        "res_multistep",
        "euler",
        "euler_ancestral",
        "heun",
        "dpmpp_2m",
        "dpmpp_2m_sde",
        "dpmpp_sde",
        "uni_pc",
    ]
    try:
        import comfy.samplers
        found = list(getattr(comfy.samplers.KSampler, "SAMPLERS", []))
        merged = []
        for item in defaults + found:
            if item not in merged:
                merged.append(item)
        return merged or defaults
    except Exception:
        return defaults


def _get_scheduler_choices():
    defaults = [
        "simple",
        "normal",
        "karras",
        "exponential",
        "sgm_uniform",
        "ddim_uniform",
        "beta",
    ]
    try:
        import comfy.samplers
        found = list(getattr(comfy.samplers.KSampler, "SCHEDULERS", []))
        merged = []
        for item in defaults + found:
            if item not in merged:
                merged.append(item)
        return merged or defaults
    except Exception:
        return defaults




def _send_h3_progress(node_id, stage_label: str, progress: float):
    if node_id is None:
        return
    try:
        from server import PromptServer
        srv = getattr(PromptServer, "instance", None)
        if srv is not None and hasattr(srv, "send_sync"):
            srv.send_sync(
                "cuih3b_progress",
                {
                    "node_id": str(node_id),
                    "stage": str(stage_label),
                    "progress": max(0.0, min(1.0, float(progress))),
                },
            )
    except Exception:
        pass


class ComfyUIH3Bridge:
    """
    All-in-One MiniMax-H3 Bridge Node:
    - Left: Timeline Slot UI (Video A, Bridge, Video B, trim handles, preview transport + volume/mute,
      audio waveform, prompt box + prompt_input slot, resizable sections with persistence)
    - Right: Sampler / Latent Upscale / Deflicker controls
    - Pipeline: MiniMaxH3ReferenceToVideo -> MiniMaxH3AddGuide -> Sample -> Optional Latent Upscale
      -> VAE Decode -> Deflicker -> Overlap Blend Combine
    """

    CATEGORY = "ComfyUI-H3-Bridge"
    RETURN_TYPES = ("IMAGE", "AUDIO", "IMAGE", "AUDIO", "FLOAT")
    RETURN_NAMES = (
        "cut_image",
        "cut_audio",
        "combined_image",
        "combined_audio",
        "fps",
    )
    FUNCTION = "run_all_in_one"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    @classmethod
    def INPUT_TYPES(cls):
        samplers = _get_sampler_choices()
        schedulers = _get_scheduler_choices()

        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae_video": ("VAE",),
                "vae_audio": ("VAE",),
                "overlap_offset": (["5", "22", "39", "56"], {"default": "22"}),
                "aspect_ratio": (
                    ["9:16 (Portrait Widescreen)", "16:9 (Landscape Widescreen)", "4:3 (Standard)", "3:4 (Portrait Standard)", "1:1 (Square)", "21:9 (Cinema Ultrawide)"],
                    {"default": "9:16 (Portrait Widescreen)"},
                ),
                "megapixels": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 999.0, "step": 0.1}),
                "sampler_name": (samplers, {"default": "res_multistep" if "res_multistep" in samplers else samplers[0]}),
                "scheduler": (schedulers, {"default": "simple" if "simple" in schedulers else schedulers[0]}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 100, "step": 1}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1}),
                "noise_seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "ref_image_size": (["match", "max"], {"default": "match"}),
                "enable_latent_upscale": ("BOOLEAN", {"default": True}),
                "latent_upscale_steps": ("INT", {"default": 2, "min": 1, "max": 50, "step": 1}),
                "upscale_width": ("INT", {"default": 1088, "min": 64, "max": 4096, "step": 32}),
                "upscale_height": ("INT", {"default": 1920, "min": 64, "max": 4096, "step": 32}),
                "enable_deflicker": ("BOOLEAN", {"default": True}),
                "deflicker_strength": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.1}),
                "prompt": ("STRING", {"default": "", "multiline": False}),
                "timeline_state": (
                    "STRING",
                    {
                        "default": '{"uiSize":[1160,600],"aTrim":[0,1],"bTrim":[0,1],"bridgeSec":5.0,"prompt":"","videoAName":"","videoBName":"","previewH":195,"waveH":76,"promptH":56,"samplerCollapsed":false}',
                        "multiline": False,
                    },
                ),
            },
            "optional": {
                "prompt_input": ("STRING", {"forceInput": True}),
                "latent_upscale_model": ("LATENT_UPSCALE_MODEL",),
                "optical_flow_model": ("*",),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    def _empty_image(self):
        return torch.zeros((1, 64, 64, 3), dtype=torch.float32)

    def _empty_audio(self, sample_rate=44100):
        return {
            "waveform": torch.zeros((1, 1, sample_rate), dtype=torch.float32),
            "sample_rate": sample_rate,
        }

    def _load_video_frames_and_audio(self, rel_path, trim_start_ratio, trim_end_ratio):
        full_path = folder_paths.get_annotated_filepath(rel_path) if rel_path and rel_path != "none" else None
        img_tensor = self._empty_image()
        audio_out = self._empty_audio()

        if not full_path or not os.path.exists(full_path):
            return img_tensor, audio_out

        try:
            import cv2

            cap = cv2.VideoCapture(full_path)
            try:
                if cap.isOpened():
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    if total_frames > 0:
                        s_idx = max(0, min(total_frames - 1, int(total_frames * trim_start_ratio)))
                        e_idx = max(s_idx + 1, min(total_frames, int(total_frames * trim_end_ratio)))
                        expected_n = max(1, e_idx - s_idx)
                        cap.set(cv2.CAP_PROP_POS_FRAMES, s_idx)
                        cur = s_idx
                        written = 0
                        buf_f32 = None
                        u8_chunk = []
                        chunk_limit = 64

                        def _flush_chunk():
                            nonlocal written, buf_f32
                            if not u8_chunk:
                                return
                            c_len = len(u8_chunk)
                            if buf_f32 is None:
                                h0, w0 = int(u8_chunk[0].shape[0]), int(u8_chunk[0].shape[1])
                                buf_f32 = torch.empty((expected_n, h0, w0, 3), dtype=torch.float32)
                            with torch.inference_mode():
                                sub = torch.from_numpy(np.stack(u8_chunk, axis=0)).to(dtype=torch.float32)
                                sub.mul_(1.0 / 255.0)
                                buf_f32[written : written + c_len].copy_(sub)
                                del sub
                            written += c_len
                            u8_chunk.clear()

                        while cur < e_idx:
                            ret, frame = cap.read()
                            if not ret or frame is None:
                                break
                            u8_chunk.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                            cur += 1
                            if len(u8_chunk) >= chunk_limit:
                                _flush_chunk()
                        _flush_chunk()

                        if buf_f32 is not None and written > 0:
                            img_tensor = buf_f32 if written == expected_n else buf_f32[:written].clone()
                            del buf_f32
            finally:
                cap.release()
        except Exception:
            pass

        try:
            import torchaudio

            waveform, sr = torchaudio.load(full_path)
            if waveform.numel() > 0 and sr > 0:
                total_samples = waveform.shape[-1]
                s_samp = max(0, min(total_samples - 1, int(total_samples * trim_start_ratio)))
                e_samp = max(s_samp + 1, min(total_samples, int(total_samples * trim_end_ratio)))
                trimmed_wave = waveform[:, s_samp:e_samp].unsqueeze(0).to(torch.float32)
                audio_out = {"waveform": trimmed_wave, "sample_rate": int(sr)}
        except Exception:
            pass

        return img_tensor, audio_out

    def _load_full_audio(self, rel_path):
        full_path = folder_paths.get_annotated_filepath(rel_path) if rel_path and rel_path != "none" else None
        if not full_path or not os.path.exists(full_path):
            return None
        try:
            import torchaudio
            waveform, sr = torchaudio.load(full_path)
            if waveform.numel() > 0 and sr > 0:
                return {"waveform": waveform.unsqueeze(0).to(torch.float32).contiguous(), "sample_rate": int(sr)}
        except Exception:
            pass
        return None

    def _decode_video_latent(self, vae_video, latent):
        res = _call_registered_node("VAEDecode", samples=latent, vae=vae_video)
        if res is not None:
            return res[0]
        if hasattr(vae_video, "decode"):
            samples = latent["samples"] if isinstance(latent, dict) and "samples" in latent else latent
            decoded = vae_video.decode(samples)
            if isinstance(decoded, torch.Tensor):
                if decoded.ndim == 5:
                    return decoded.squeeze(0).permute(1, 2, 3, 0).contiguous()
                return decoded
        return torch.zeros((1, 64, 64, 3), dtype=torch.float32)

    def _decode_audio_latent(self, vae_audio, audio_latent, fallback_sr=44100):
        res = _call_registered_node("VAEDecodeAudio", samples=audio_latent, vae=vae_audio)
        if res is not None:
            return _sanitize_audio_dict(res[0])
        if hasattr(vae_audio, "decode"):
            samples = audio_latent["samples"] if isinstance(audio_latent, dict) and "samples" in audio_latent else audio_latent
            decoded = vae_audio.decode(samples)
            if isinstance(decoded, torch.Tensor):
                if decoded.ndim == 2:
                    decoded = decoded.unsqueeze(0)
                return _sanitize_audio_dict({"waveform": decoded.contiguous(), "sample_rate": int(fallback_sr)})
        return {"waveform": torch.zeros((1, 1, int(fallback_sr)), dtype=torch.float32), "sample_rate": int(fallback_sr)}

    def _sample_latent(self, model, conditioning, latent_image, noise_seed, sampler_name, scheduler, steps, cfg, denoise=1.0):
        latent_aligned = _align_latent_dict_devices(latent_image)
        noise_res = _call_registered_node("RandomNoise", noise_seed=int(noise_seed))
        guider_res = _call_registered_node("BasicGuider", model=model, conditioning=conditioning)
        sampler_res = _call_registered_node("KSamplerSelect", sampler_name=str(sampler_name))
        sigmas_res = _call_registered_node(
            "BasicScheduler",
            model=model,
            scheduler=str(scheduler),
            steps=int(steps),
            denoise=float(denoise),
        )

        if noise_res and guider_res and sampler_res and sigmas_res:
            try:
                out_res = _call_registered_node(
                    "SamplerCustomAdvanced",
                    noise=noise_res[0],
                    guider=guider_res[0],
                    sampler=sampler_res[0],
                    sigmas=sigmas_res[0],
                    latent_image=latent_aligned,
                )
            except Exception as e:
                if isinstance(latent_aligned, dict) and "noise_mask" in latent_aligned:
                    print(f"[ComfyUI-H3-Bridge] SamplerCustomAdvanced with audio noise_mask fallback ({e}); retrying without noise_mask.")
                    lat_nomask = {k: v for k, v in latent_aligned.items() if k != "noise_mask"}
                    out_res = _call_registered_node(
                        "SamplerCustomAdvanced",
                        noise=noise_res[0],
                        guider=guider_res[0],
                        sampler=sampler_res[0],
                        sigmas=sigmas_res[0],
                        latent_image=lat_nomask,
                    )
                else:
                    raise
            if out_res is not None:
                return out_res[0], out_res[1] if (isinstance(out_res, (list, tuple)) and len(out_res) > 1) else out_res[0]

        ks_res = _call_registered_node(
            "KSampler",
            model=model,
            seed=int(noise_seed),
            steps=int(steps),
            cfg=float(cfg),
            sampler_name=str(sampler_name),
            scheduler=str(scheduler),
            positive=conditioning,
            negative=[],
            latent_image=latent_aligned,
            denoise=float(denoise),
        )
        if ks_res is not None:
            return ks_res[0], ks_res[0]

        return latent_aligned, latent_aligned

    def _sample_pass2_chained_ccw(
        self,
        model,
        conditioning,
        latent_image: dict,
        noise_seed: int,
        sampler_name: str,
        scheduler: str,
        steps: int,
        cfg: float,
        denoise: float,
        win_frames: int,
        ov_frames: int,
        unique_id=None,
    ):
        """Sequential Chained Context Windows (chained-ccw) for Bridge Pass 2 Latent Upscale.
        Matches ComfyUI-H3-Context-Chain: processes 1 window at a time with CPU-offloaded assembly
        and preserves existing MiniMaxH3AddGuide + Source Audio Driven noise_mask slices."""
        raw_samples = latent_image["samples"]
        is_av = _is_nested_tensor(raw_samples)
        if is_av:
            full_v, full_a = raw_samples.unbind()
        else:
            full_v, full_a = raw_samples, None

        if not isinstance(full_v, torch.Tensor) or full_v.ndim != 5:
            return self._sample_latent(model, conditioning, latent_image, noise_seed, sampler_name, scheduler, steps, cfg, denoise=denoise)

        total_lat = int(full_v.shape[2])
        total_aud = int(full_a.shape[-1]) if isinstance(full_a, torch.Tensor) else 0
        k_w = max(1, (int(win_frames) - 5) // 17)
        k_ov = max(0, (int(ov_frames) - 5) // 17)
        ctx_len_lat = 5 * k_w + 2
        ctx_ov_lat = max(0, min(5 * k_ov + 2, ctx_len_lat - 5))

        if total_lat <= ctx_len_lat:
            return self._sample_latent(model, conditioning, latent_image, noise_seed, sampler_name, scheduler, steps, cfg, denoise=denoise)

        delta = max(1, ctx_len_lat - ctx_ov_lat)
        windows = []
        for s_idx in range(0, total_lat, delta):
            e_idx = s_idx + ctx_len_lat
            if e_idx >= total_lat:
                final_s = max(0, s_idx - (e_idx - total_lat))
                windows.append((final_s, min(total_lat, final_s + ctx_len_lat)))
                break
            windows.append((s_idx, e_idx))

        num_windows = len(windows)
        print(
            f"[ComfyUI-H3-Bridge] Pass 2 Chained CCW: {num_windows} windows "
            f"(total={total_lat}lat, win={win_frames}f/{ctx_len_lat}lat, ov={ov_frames}f/{ctx_ov_lat}lat)"
        )

        in_nm = latent_image.get("noise_mask")
        in_v_mask = None
        if in_nm is not None:
            if _is_nested_tensor(in_nm):
                nm_mems = list(in_nm.unbind())
                in_v_mask = nm_mems[0] if len(nm_mems) >= 1 else None
            elif isinstance(in_nm, torch.Tensor):
                in_v_mask = in_nm

        out_v = full_v.detach().to("cpu", copy=True)
        out_a = full_a.detach().to("cpu", copy=True) if isinstance(full_a, torch.Tensor) else None
        try:
            import comfy.model_management as mm
            dev = mm.intermediate_device()
        except Exception:
            dev = full_v.device

        nt_cls = type(raw_samples) if is_av else None
        prev_e_lat = 0

        for wi, (s_lat, e_lat) in enumerate(windows):
            try:
                import comfy.model_management as mm
                mm.throw_exception_if_processing_interrupted()
            except ImportError:
                pass
            _send_h3_progress(unique_id, f"Upscaling CCW W{wi + 1}/{num_windows}...", 0.67 + 0.13 * (wi / float(max(1, num_windows))))

            s_frame = (s_lat // 5) * 17
            e_frame = max(0, (e_lat - 2) // 5) * 17 + 5
            if is_av and total_aud > 0:
                s_aud = min(total_aud, max(0, int(round(s_frame * 40.0 / 24.0))))
                e_aud = total_aud if e_lat >= total_lat else min(total_aud, max(s_aud + 1, int(round(e_frame * 40.0 / 24.0))))
            else:
                s_aud, e_aud = 0, 0

            win_v = full_v[:, :, s_lat:e_lat].detach().to(dev, copy=True)
            win_a = full_a[:, :, :, s_aud:e_aud].detach().to(dev, copy=True) if (is_av and isinstance(full_a, torch.Tensor)) else None

            ov_lat = max(0, prev_e_lat - s_lat) if wi > 0 else 0
            if wi > 0 and ov_lat > 0:
                win_v[:, :, :ov_lat] = out_v[:, :, s_lat:prev_e_lat].to(device=dev, dtype=win_v.dtype)

            win_nm = None
            if (wi > 0 and ov_lat > 0) or (in_v_mask is not None):
                if isinstance(in_v_mask, torch.Tensor) and in_v_mask.ndim >= 3 and in_v_mask.shape[2] >= e_lat:
                    v_m = in_v_mask[:, :, s_lat:e_lat].detach().to(device=dev, dtype=win_v.dtype, copy=True)
                    if tuple(v_m.shape) != tuple(win_v.shape):
                        v_m = torch.broadcast_to(v_m, win_v.shape).contiguous().clone()
                else:
                    v_m = torch.ones_like(win_v)
                if wi > 0 and ov_lat > 0:
                    v_m[:, :, :ov_lat] = 0.0
                if is_av and win_a is not None and nt_cls is not None:
                    a_m = torch.zeros_like(win_a)
                    win_nm = nt_cls((v_m, a_m))
                else:
                    win_nm = v_m

            win_lat = {"samples": nt_cls((win_v, win_a)) if (is_av and win_a is not None and nt_cls is not None) else win_v}
            if win_nm is not None:
                win_lat["noise_mask"] = win_nm

            res_lat, _ = self._sample_latent(
                model=model,
                conditioning=conditioning,
                latent_image=win_lat,
                noise_seed=int(noise_seed) + wi,
                sampler_name=sampler_name,
                scheduler=scheduler,
                steps=steps,
                cfg=cfg,
                denoise=denoise,
            )
            res_s = res_lat["samples"]
            res_v = res_s.unbind()[0] if _is_nested_tensor(res_s) else res_s
            res_v_cpu = res_v.detach().to("cpu")

            if wi == 0:
                v_len = min(e_lat - s_lat, int(res_v_cpu.shape[2]))
                if v_len > 0:
                    out_v[:, :, s_lat : s_lat + v_len] = res_v_cpu[:, :, :v_len]
            else:
                v_new = min(e_lat - prev_e_lat, max(0, int(res_v_cpu.shape[2]) - ov_lat))
                if v_new > 0:
                    out_v[:, :, prev_e_lat : prev_e_lat + v_new] = res_v_cpu[:, :, ov_lat : ov_lat + v_new]

            prev_e_lat = e_lat
            del res_lat, res_s, res_v, res_v_cpu, win_lat, win_v, win_a, win_nm
            try:
                import comfy.model_management as mm
                d_gpu = mm.get_torch_device()
                if getattr(d_gpu, "type", "") == "cuda" and mm.get_free_memory(d_gpu) < int(2.5 * (1024 ** 3)):
                    mm.soft_empty_cache()
            except Exception:
                pass

        out_samples = nt_cls((out_v, out_a)) if (is_av and out_a is not None and nt_cls is not None) else out_v
        out_dict = dict(latent_image)
        out_dict["samples"] = out_samples
        out_dict.pop("noise_mask", None)
        return out_dict, out_dict

    def run_all_in_one(
        self,
        model,
        clip,
        vae_video,
        vae_audio,
        overlap_offset,
        aspect_ratio,
        megapixels,
        sampler_name,
        scheduler,
        steps,
        cfg,
        noise_seed,
        ref_image_size,
        enable_latent_upscale,
        latent_upscale_steps,
        upscale_width,
        upscale_height,
        enable_deflicker,
        deflicker_strength,
        fps,
        prompt,
        timeline_state,
        prompt_input=None,
        seed_mode="fixed",
        latent_upscale_model=None,
        optical_flow_model=None,
        ref_image_0=None,
        ref_image_1=None,
        ref_image_2=None,
        ref_image_3=None,
        unique_id=None,
    ):
        _send_h3_progress(unique_id, "Conditioning...", 0.15)
        try:
            state = json.loads(timeline_state) if timeline_state else {}
        except Exception:
            state = {}

        video_a = str(state.get("videoAName") or "").strip()
        video_b = str(state.get("videoBName") or "").strip()

        if prompt_input is not None and str(prompt_input) != "":
            resolved_prompt = str(prompt_input)
        elif prompt is not None and str(prompt) != "":
            resolved_prompt = str(prompt)
        else:
            resolved_prompt = str(state.get("prompt", ""))

        a_trim = state.get("aTrim", [0.0, 1.0])
        b_trim = state.get("bTrim", [0.0, 1.0])
        a_start = max(0.0, min(1.0, float(a_trim[0])))
        a_end = max(a_start + 0.01, min(1.0, float(a_trim[1])))
        b_start = max(0.0, min(1.0, float(b_trim[0])))
        b_end = max(b_start + 0.01, min(1.0, float(b_trim[1])))

        bridge_mode = str(state.get("bridgeMode") or "ab").strip()
        if bridge_mode not in ("ab", "head_b", "a_extend", "a_loop", "a_retake"):
            bridge_mode = "ab"

        source_audio_driven = bool(state.get("sourceAudioDriven", True))

        has_a = bool(video_a and video_a != "none")
        has_b = bool(video_b and video_b != "none")
        if bridge_mode == "ab" and (not has_a or not has_b):
            msg = "Warning: Both Video A and Video B are required for Video A-Video B mode."
            _send_h3_progress(unique_id, msg, 0.0)
            raise ValueError(msg)
        if bridge_mode == "head_b" and not has_b:
            msg = "Warning: Video B is required for Head-Video B mode."
            _send_h3_progress(unique_id, msg, 0.0)
            raise ValueError(msg)
        if bridge_mode in ("a_extend", "a_loop", "a_retake") and not has_a:
            msg = "Warning: Video A is required for Video A Extend / Loop / Retake mode."
            _send_h3_progress(unique_id, msg, 0.0)
            raise ValueError(msg)


        raw_bridge = state.get("duration", state.get("bridgeSec", state.get("gapSec", 5.0)))
        bridge_sec = max(0.1, float(raw_bridge))

        safe_fps = float(max(1.0, float(fps)))
        length = _calc_h3_frame_length(bridge_sec, safe_fps)
        width, height = _calc_resolution(aspect_ratio, megapixels, multiple=32)

        retake_pre_images, retake_pre_audio = self._empty_image(), self._empty_audio()
        retake_post_images, retake_post_audio = self._empty_image(), self._empty_audio()

        retake_orig_total_frames = None
        retake_orig_total_sec = None
        retake_pre_sec = 0.0
        retake_post_sec = 0.0
        full_src_audio_for_driven = None

        if bridge_mode == "head_b":
            video_a_images, video_a_audio = self._empty_image(), self._empty_audio()
            video_b_images, video_b_audio = self._load_video_frames_and_audio(video_b, b_start, b_end)
            if source_audio_driven and b_start > 0.005:
                full_src_audio_for_driven = self._load_full_audio(video_b)
        elif bridge_mode in ("a_extend", "a_loop"):
            video_a_images, video_a_audio = self._load_video_frames_and_audio(video_a, a_start, a_end)
            video_b_images, video_b_audio = self._empty_image(), self._empty_audio()
            if bridge_mode == "a_extend" and source_audio_driven and a_end < 0.995:
                full_src_audio_for_driven = self._load_full_audio(video_a)
        elif bridge_mode == "a_retake":
            # Video A Retake (strictly interior trim range: leading + retake + trailing):
            # - Before trim [0.0, a_start] = leading segment (pre-retake, must be non-empty)
            # - Trimmed range [a_start, a_end] = retake segment (generated bridge)
            # - After trim [a_end, 1.0] = trailing segment (post-retake, must be non-empty)
            full_a_imgs, full_a_aud = self._load_video_frames_and_audio(video_a, 0.0, 1.0)
            n_a = int(full_a_imgs.shape[0]) if isinstance(full_a_imgs, torch.Tensor) else 0
            sr_a = max(1, int(full_a_aud.get("sample_rate", 44100))) if isinstance(full_a_aud, dict) else 44100
            tot_s = full_a_aud["waveform"].shape[-1] if isinstance(full_a_aud, dict) and isinstance(full_a_aud.get("waveform"), torch.Tensor) else 0
            aud_dur_a = float(tot_s) / float(sr_a) if tot_s > 0 else 0.0
            vid_dur_a = float(n_a) / safe_fps if n_a > 0 else 0.0
            state_dur_a = float(state.get("videoADuration") or 0.0)
            orig_a_sec = aud_dur_a if aud_dur_a > 0.05 else (vid_dur_a if vid_dur_a > 0.05 else (state_dur_a if state_dur_a > 0.05 else bridge_sec))

            s_f = max(0, min(n_a, int(round(n_a * a_start))))
            e_f = max(s_f, min(n_a, int(round(n_a * a_end))))
            if a_start <= 0.005 or a_end >= 0.995 or s_f <= 0 or e_f >= n_a:
                warn_msg = "Warning: Retake mode requires an interior range (both before and after trim must remain)."
                print(f"[ComfyUI-H3-Bridge] {warn_msg}")
                _send_h3_progress(unique_id, warn_msg, 0.0)
                raise ValueError(warn_msg)

            if n_a > 0:
                retake_orig_total_frames = n_a
                retake_orig_total_sec = orig_a_sec
            retake_seg_frames = max(1, e_f - s_f) if n_a > 0 else max(1, int(round(bridge_sec * safe_fps)))

            try:
                _ov_est = max(1, int(str(overlap_offset).strip()))
            except Exception:
                _ov_est = 22
            _has_pre = (s_f > 0)
            _has_post = (e_f < n_a)
            _ov_overlap_frames = ((_ov_est if _has_pre else 0) + (_ov_est if _has_post else 0))

            desired_cut_frames = max(5, retake_seg_frames + _ov_overlap_frames)
            length = desired_cut_frames + (5 - (desired_cut_frames % 17)) % 17

            if n_a > 0 and s_f > 0:
                video_a_images = full_a_imgs[:s_f].contiguous()
                retake_pre_sec = a_start * orig_a_sec
                video_a_audio = _trim_audio_dict(full_a_aud, 0.0, retake_pre_sec)
            else:
                video_a_images = torch.zeros((0, height, width, 3), dtype=torch.float32)
                retake_pre_sec = 0.0
                video_a_audio = {"waveform": torch.zeros((1, 1, 0), dtype=torch.float32), "sample_rate": sr_a}

            if n_a > 0 and e_f < n_a:
                video_b_images = full_a_imgs[e_f:].contiguous()
                retake_post_sec = max(0.0, orig_a_sec - (a_end * orig_a_sec))
                video_b_audio = _trim_audio_dict(full_a_aud, a_end * orig_a_sec, orig_a_sec)
            else:
                video_b_images = torch.zeros((0, height, width, 3), dtype=torch.float32)
                retake_post_sec = 0.0
                video_b_audio = {"waveform": torch.zeros((1, 1, 0), dtype=torch.float32), "sample_rate": sr_a}
        else:
            video_a_images, video_a_audio = self._load_video_frames_and_audio(video_a, a_start, a_end)
            video_b_images, video_b_audio = self._load_video_frames_and_audio(video_b, b_start, b_end)

        # Match Pass 1 (width, height) and Pass 2 (up_w, up_h) strictly to source video's real aspect ratio
        # when orientation matches, preventing anisotropic stretching (e.g. 1920x1088 -> 960x544 exact 1/2
        # instead of distorted 928x544 -> 1920x1088 non-uniform 2.069x x 2.000x scaling).
        src_ref_tensor = None
        if bridge_mode != "head_b" and isinstance(video_a_images, torch.Tensor) and video_a_images.ndim == 4 and video_a_images.shape[0] > 0 and video_a_images.shape[1] > 64 and video_a_images.shape[2] > 64:
            src_ref_tensor = video_a_images
        elif isinstance(video_b_images, torch.Tensor) and video_b_images.ndim == 4 and video_b_images.shape[0] > 0 and video_b_images.shape[1] > 64 and video_b_images.shape[2] > 64:
            src_ref_tensor = video_b_images

        will_upscale = bool(enable_latent_upscale and latent_upscale_model is not None)
        rw_sel, rh_sel = _parse_aspect_ratio_pair(aspect_ratio)
        sel_ar = rw_sel / rh_sel

        up_w = max(64, int(upscale_width))
        up_h = max(64, int(upscale_height))
        if (sel_ar > 1.01 and up_w < up_h) or (sel_ar < 0.99 and up_w > up_h):
            up_w, up_h = up_h, up_w

        target_ar = sel_ar
        src_w = src_h = None
        if src_ref_tensor is not None:
            src_h, src_w = int(src_ref_tensor.shape[1]), int(src_ref_tensor.shape[2])
            src_ar = float(src_w) / float(max(1, src_h))
            same_orient = (
                (src_ar > 1.05 and sel_ar > 1.05)
                or (src_ar < 0.95 and sel_ar < 0.95)
                or (0.95 <= src_ar <= 1.05 and 0.95 <= sel_ar <= 1.05)
            )
            if same_orient or bridge_mode == "a_retake":
                target_ar = src_ar
                if (src_w > src_h and up_w < up_h) or (src_h > src_w and up_w > up_h):
                    up_w, up_h = up_h, up_w

        exact_half = None
        if will_upscale and (up_w % 64 == 0) and (up_h % 64 == 0):
            exact_half = (up_w // 2, up_h // 2)
        elif src_w is not None and src_h is not None and (src_w % 64 == 0) and (src_h % 64 == 0):
            exact_half = (src_w // 2, src_h // 2)

        width, height = _calc_resolution_for_ratio(target_ar, megapixels, multiple=32, exact_half_candidate=exact_half)
        if src_w is not None and src_h is not None:
            p1_err = ((float(width) / float(height)) / (float(src_w) / float(src_h)) - 1.0) * 100.0
            p2_err = ((float(up_w) / float(up_h)) / (float(src_w) / float(src_h)) - 1.0) * 100.0
            print(
                f"[ComfyUI-H3-Bridge] Resolution align: source={src_w}x{src_h} -> "
                f"Pass1={width}x{height} (AR err {p1_err:+.2f}%)"
                + (f" -> Pass2={up_w}x{up_h} (AR err {p2_err:+.2f}%, scale {up_w/width:.3f}x/{up_h/height:.3f}x)" if will_upscale else "")
            )

        try:
            parsed_offset = int(str(overlap_offset).strip())
        except Exception:
            parsed_offset = 22

        offset = max(1, min(parsed_offset, max(1, length // 2)))

        n_va_src = int(video_a_images.shape[0]) if isinstance(video_a_images, torch.Tensor) else 0
        n_vb_src = int(video_b_images.shape[0]) if isinstance(video_b_images, torch.Tensor) else 0
        a_tail_start = max(0, n_va_src - offset)
        b_head_end = min(n_vb_src, offset)

        offset_sec = float(offset) / safe_fps
        a_total_sec = (
            float(video_a_audio["waveform"].shape[-1]) / max(1, int(video_a_audio.get("sample_rate", 44100)))
            if isinstance(video_a_audio, dict) and isinstance(video_a_audio.get("waveform"), torch.Tensor)
            else float(n_va_src) / safe_fps
        )

        # Slice ONLY the needed offset guide frames BEFORE resizing to (width, height)
        if bridge_mode == "a_extend":
            raw_gs = video_a_images[a_tail_start:n_va_src] if n_va_src > 0 else video_a_images
            guide_start_frames = _resize_image_batch_to(raw_gs, width, height)
            if guide_start_frames.shape[0] < offset and n_va_src > 0:
                pad_n = offset - guide_start_frames.shape[0]
                guide_start_frames = torch.cat([guide_start_frames[:1].repeat(pad_n, 1, 1, 1), guide_start_frames], dim=0).contiguous()
            guide_end_frames = None
            guide_start_audio = _trim_audio_dict(video_a_audio, max(0.0, a_total_sec - offset_sec), a_total_sec)
            guide_end_audio = None
        elif bridge_mode == "a_loop":
            raw_gs = video_a_images[a_tail_start:n_va_src] if n_va_src > 0 else video_a_images
            guide_start_frames = _resize_image_batch_to(raw_gs, width, height)
            if guide_start_frames.shape[0] < offset and n_va_src > 0:
                pad_n = offset - guide_start_frames.shape[0]
                guide_start_frames = torch.cat([guide_start_frames[:1].repeat(pad_n, 1, 1, 1), guide_start_frames], dim=0).contiguous()
            raw_ge = video_a_images[0 : min(n_va_src, offset)] if n_va_src > 0 else video_a_images
            guide_end_frames = _resize_image_batch_to(raw_ge, width, height)
            if guide_end_frames.shape[0] < offset and n_va_src > 0:
                pad_n = offset - guide_end_frames.shape[0]
                guide_end_frames = torch.cat([guide_end_frames, guide_end_frames[-1:].repeat(pad_n, 1, 1, 1)], dim=0).contiguous()
            guide_start_audio = _trim_audio_dict(video_a_audio, max(0.0, a_total_sec - offset_sec), a_total_sec)
            guide_end_audio = _trim_audio_dict(video_a_audio, 0.0, offset_sec)
        elif bridge_mode == "a_retake":
            n_full = int(full_a_imgs.shape[0]) if "full_a_imgs" in locals() and isinstance(full_a_imgs, torch.Tensor) else 0
            if n_va_src > 0:
                guide_start_frames = _resize_image_batch_to(video_a_images[max(0, n_va_src - offset) : n_va_src], width, height)
            elif n_full > 0:
                anchor_s = max(0, min(n_full - 1, int(round(n_full * a_start))))
                g_s = max(0, anchor_s - offset)
                g_e = max(g_s + 1, min(n_full, anchor_s + 1))
                guide_start_frames = _resize_image_batch_to(full_a_imgs[g_s:g_e], width, height)
            elif n_vb_src > 0:
                guide_start_frames = _resize_image_batch_to(video_b_images[:1], width, height)
            else:
                guide_start_frames = torch.zeros((1, height, width, 3), dtype=torch.float32)
            if guide_start_frames.shape[0] < offset and guide_start_frames.shape[0] > 0:
                pad_n = offset - guide_start_frames.shape[0]
                guide_start_frames = torch.cat([guide_start_frames[:1].repeat(pad_n, 1, 1, 1), guide_start_frames], dim=0).contiguous()

            if n_vb_src > 0:
                guide_end_frames = _resize_image_batch_to(video_b_images[0 : min(n_vb_src, offset)], width, height)
            elif n_full > 0:
                anchor_e = max(0, min(n_full - 1, int(round(n_full * a_end))))
                g_s = max(0, min(n_full - 1, anchor_e))
                g_e = max(g_s + 1, min(n_full, g_s + offset))
                guide_end_frames = _resize_image_batch_to(full_a_imgs[g_s:g_e], width, height)
            elif n_va_src > 0:
                guide_end_frames = _resize_image_batch_to(video_a_images[-1:], width, height)
            else:
                guide_end_frames = torch.zeros((1, height, width, 3), dtype=torch.float32)
            if guide_end_frames.shape[0] < offset and guide_end_frames.shape[0] > 0:
                pad_n = offset - guide_end_frames.shape[0]
                guide_end_frames = torch.cat([guide_end_frames, guide_end_frames[-1:].repeat(pad_n, 1, 1, 1)], dim=0).contiguous()

            # Preserve full_a_aud for Source Audio Driven before freeing full_a_imgs
            if source_audio_driven and "full_a_aud" in locals() and _has_real_audio(full_a_aud):
                full_src_audio_for_driven = full_a_aud
            if "full_a_imgs" in locals():
                del full_a_imgs
            if "full_a_aud" in locals():
                del full_a_aud

            b_total_sec = (
                float(video_b_audio["waveform"].shape[-1]) / max(1, int(video_b_audio.get("sample_rate", 44100)))
                if isinstance(video_b_audio, dict) and isinstance(video_b_audio.get("waveform"), torch.Tensor)
                else float(n_vb_src) / safe_fps
            )
            guide_start_audio = _trim_audio_dict(video_a_audio, max(0.0, a_total_sec - offset_sec), a_total_sec)
            guide_end_audio = _trim_audio_dict(video_b_audio, 0.0, min(b_total_sec, offset_sec))
        else:
            raw_gs = video_a_images[a_tail_start:n_va_src] if n_va_src > 0 else video_a_images
            guide_start_frames = _resize_image_batch_to(raw_gs, width, height)
            if guide_start_frames.shape[0] < offset and guide_start_frames.shape[0] > 0:
                pad_n = offset - guide_start_frames.shape[0]
                guide_start_frames = torch.cat([guide_start_frames[:1].repeat(pad_n, 1, 1, 1), guide_start_frames], dim=0).contiguous()
            raw_ge = video_b_images[0 : max(1, b_head_end)] if n_vb_src > 0 else video_b_images
            guide_end_frames = _resize_image_batch_to(raw_ge, width, height)
            if guide_end_frames.shape[0] < offset and guide_end_frames.shape[0] > 0:
                pad_n = offset - guide_end_frames.shape[0]
                guide_end_frames = torch.cat([guide_end_frames, guide_end_frames[-1:].repeat(pad_n, 1, 1, 1)], dim=0).contiguous()
            guide_start_audio = _trim_audio_dict(video_a_audio, max(0.0, a_total_sec - offset_sec), a_total_sec)
            guide_end_audio = _trim_audio_dict(video_b_audio, 0.0, offset_sec)

        # Prepare Source Audio Driven plan for a_extend / a_retake / head_b when source audio exists in the generated span
        driven_audio_slice = None
        driven_lock_start = 0.0
        driven_lock_end = 0.0
        driven_full_covered = False
        driven_covered_sec = 0.0
        driven_missing_head_sec = 0.0
        driven_win_start_sec = 0.0
        driven_orig_sec = 0.0
        gen_dur_sec = float(length) / safe_fps

        if source_audio_driven and _has_real_audio(full_src_audio_for_driven):
            driven_orig_sec = _audio_duration_sec(full_src_audio_for_driven)
            if bridge_mode == "a_retake":
                driven_win_start_sec = max(0.0, retake_pre_sec - offset_sec)
                avail_win = max(0.0, driven_orig_sec - driven_win_start_sec)
                if avail_win > 0.05:
                    driven_covered_sec = min(gen_dur_sec, avail_win)
                    driven_audio_slice = _trim_audio_dict(
                        full_src_audio_for_driven,
                        driven_win_start_sec,
                        min(driven_orig_sec, driven_win_start_sec + driven_covered_sec),
                    )
                    driven_lock_start = 0.0
                    driven_lock_end = min(1.0, driven_covered_sec / max(1e-4, gen_dur_sec))
                    driven_full_covered = True
            elif bridge_mode == "a_extend":
                cut_pt_sec = a_end * driven_orig_sec
                avail_after = max(0.0, driven_orig_sec - cut_pt_sec)
                if avail_after > 0.05:
                    driven_win_start_sec = max(0.0, cut_pt_sec - offset_sec)
                    avail_win = max(0.0, driven_orig_sec - driven_win_start_sec)
                    driven_covered_sec = min(gen_dur_sec, avail_win)
                    driven_audio_slice = _trim_audio_dict(
                        full_src_audio_for_driven,
                        driven_win_start_sec,
                        min(driven_orig_sec, driven_win_start_sec + driven_covered_sec),
                    )
                    driven_lock_start = 0.0
                    driven_lock_end = min(1.0, driven_covered_sec / max(1e-4, gen_dur_sec))
                    driven_full_covered = (avail_win >= gen_dur_sec - 0.02)
            elif bridge_mode == "head_b":
                cut_pt_sec = b_start * driven_orig_sec
                avail_before = max(0.0, cut_pt_sec)
                if avail_before > 0.05:
                    win_end_sec = min(driven_orig_sec, cut_pt_sec + offset_sec)
                    raw_win_start = win_end_sec - gen_dur_sec
                    if raw_win_start >= 0.0:
                        driven_win_start_sec = raw_win_start
                        driven_covered_sec = gen_dur_sec
                        driven_audio_slice = _trim_audio_dict(full_src_audio_for_driven, raw_win_start, win_end_sec)
                        driven_lock_start = 0.0
                        driven_lock_end = 1.0
                        driven_full_covered = True
                    else:
                        driven_missing_head_sec = -raw_win_start
                        driven_win_start_sec = 0.0
                        driven_covered_sec = max(0.0, win_end_sec)
                        if driven_covered_sec > 0.05:
                            driven_audio_slice = _trim_audio_dict(full_src_audio_for_driven, 0.0, win_end_sec)
                            driven_lock_start = max(0.0, min(0.95, driven_missing_head_sec / max(1e-4, gen_dur_sec)))
                            driven_lock_end = 1.0
                            driven_full_covered = False

        use_source_audio_driven = driven_audio_slice is not None
        if use_source_audio_driven:
            print(
                f"[ComfyUI-H3-Bridge] Source Audio Driven active ({bridge_mode}): "
                f"lock=[{driven_lock_start:.2f}..{driven_lock_end:.2f}], "
                f"covered={driven_covered_sec:.2f}s/{gen_dur_sec:.2f}s, full={driven_full_covered}"
            )

        state_refs = state.get("refImages") if isinstance(state.get("refImages"), list) else []

        can_use_cond_cache = (
            ref_image_0 is None
            and ref_image_1 is None
            and ref_image_2 is None
            and ref_image_3 is None
        )
        cond_cache_key = None
        if can_use_cond_cache:
            va_fp = _file_fingerprint(video_a) if bridge_mode != "head_b" else ("", 0, 0)
            vb_fp = _file_fingerprint(video_b) if bridge_mode in ("ab", "head_b") else ("", 0, 0)
            refs_fp = tuple(_file_fingerprint(state_refs[idx] if len(state_refs) > idx else "") for idx in range(4))
            cond_cache_key = (
                id(clip),
                id(vae_video),
                id(vae_audio),
                str(resolved_prompt or ""),
                bridge_mode,
                int(width),
                int(height),
                int(length),
                int(offset),
                round(float(safe_fps), 3),
                str(ref_image_size),
                va_fp,
                (round(float(a_start), 4), round(float(a_end), 4)) if bridge_mode != "head_b" else (0.0, 1.0),
                vb_fp,
                (round(float(b_start), 4), round(float(b_end), 4)) if bridge_mode in ("ab", "head_b") else (0.0, 1.0),
                refs_fp,
                bool(use_source_audio_driven),
                round(float(driven_lock_start), 3) if use_source_audio_driven else 0.0,
                round(float(driven_lock_end), 3) if use_source_audio_driven else 0.0,
            )

        cached_p1 = _cache_get(("p1_v2", cond_cache_key)) if cond_cache_key is not None else None

        def _resolve_refs_for_size(target_w: int, target_h: int, log_auto: bool = False):
            user_slots = [
                ref_image_0 if ref_image_0 is not None else _load_single_ref_image(state_refs[0] if len(state_refs) > 0 else "", target_w, target_h),
                ref_image_1 if ref_image_1 is not None else _load_single_ref_image(state_refs[1] if len(state_refs) > 1 else "", target_w, target_h),
                ref_image_2 if ref_image_2 is not None else _load_single_ref_image(state_refs[2] if len(state_refs) > 2 else "", target_w, target_h),
                ref_image_3 if ref_image_3 is not None else _load_single_ref_image(state_refs[3] if len(state_refs) > 3 else "", target_w, target_h),
            ]
            return [img for img in user_slots if img is not None]

        resolved_refs = None
        up_ref_cond_pre = None
        if cached_p1 is not None:
            cond, latent, up_ref_cond_pre = cached_p1
            print("[ComfyUI-H3-Bridge] Pass 1 & Pass 2 conditioning cache hit (skipped CLIP + guide encode).")
        else:
            ref2v_base = {
                "clip": clip,
                "vae": vae_video,
                "audio_vae": vae_audio,
                "prompt": str(resolved_prompt or ""),
                "width": int(width),
                "height": int(height),
                "length": int(length),
                "ref_image_size": str(ref_image_size),
            }
            resolved_refs = _resolve_refs_for_size(width, height, log_auto=True)
            resized_p1_refs = [_resize_image_batch_to(img, width, height) for img in resolved_refs]

            ref_out = _call_minimax_ref2v(ref2v_base, resized_p1_refs)
            del resized_p1_refs
            if ref_out is not None:
                cond, latent = ref_out[0], ref_out[1]
            else:
                cond = clip.encode_from_widgets(str(resolved_prompt or ""), append_zero=True) if hasattr(clip, "encode_from_widgets") else []
                latent = {
                    "samples": torch.zeros((1, 16, max(1, (length - 1) // 4 + 1), height // 8, width // 8), dtype=torch.float32)
                }

            # Reuse pre-guide conditioning with minimax_refs stripped for Pass 2 (matches Context-Chain strip_refs_pass2=True)
            if will_upscale:
                up_ref_cond_pre = _clone_to_cpu(_strip_minimax_refs(cond))

            if bridge_mode != "head_b":
                guide_start_out = _call_registered_node(
                    "MiniMaxH3AddGuide",
                    positive=cond,
                    latent=latent,
                    vae=vae_video,
                    audio_vae=vae_audio,
                    image=guide_start_frames,
                    audio=guide_start_audio,
                    frame_idx=0,
                )
                if guide_start_out is not None:
                    cond = guide_start_out[0]
                    if isinstance(guide_start_out, (list, tuple)) and len(guide_start_out) > 1 and isinstance(guide_start_out[1], dict):
                        latent = guide_start_out[1]

            if bridge_mode != "a_extend":
                guide_end_out = _call_registered_node(
                    "MiniMaxH3AddGuide",
                    positive=cond,
                    latent=latent,
                    vae=vae_video,
                    audio_vae=vae_audio,
                    image=guide_end_frames,
                    audio=guide_end_audio,
                    frame_idx=-int(offset),
                )
                if guide_end_out is not None:
                    cond = guide_end_out[0]
                    if isinstance(guide_end_out, (list, tuple)) and len(guide_end_out) > 1 and isinstance(guide_end_out[1], dict):
                        latent = guide_end_out[1]

            if use_source_audio_driven:
                latent, _aud_applied, _ = _apply_source_audio_driven_latent(
                    latent_dict=latent,
                    vae_audio=vae_audio,
                    driven_audio_dict=driven_audio_slice,
                    lock_start_ratio=driven_lock_start,
                    lock_end_ratio=driven_lock_end,
                    is_pass2=False,
                )
                if not _aud_applied:
                    print("[ComfyUI-H3-Bridge] Source Audio Driven: Pass 1 latent injection skipped (incompatible latent/audio VAE).")

            if cond_cache_key is not None:
                _cache_put(("p1_v2", cond_cache_key), (cond, latent, up_ref_cond_pre))

        # Free Pass 1 intermediate video tensors before sampling to reduce peak RAM/VRAM
        del guide_start_frames, guide_end_frames, resolved_refs
        gc.collect()

        _send_h3_progress(unique_id, "Sampling...", 0.40)
        sampled_latent, denoised_latent = self._sample_latent(
            model=model,
            conditioning=cond,
            latent_image=latent,
            noise_seed=noise_seed,
            sampler_name=sampler_name,
            scheduler=scheduler,
            steps=steps,
            cfg=cfg,
            denoise=1.0,
        )
        final_latent = sampled_latent
        pass1_audio_latent = None

        out_width, out_height = int(width), int(height)
        did_upscale = False

        if enable_latent_upscale:
            _send_h3_progress(unique_id, "Upscaling...", 0.65)
            if latent_upscale_model is None:
                print("[ComfyUI-H3-Bridge] enable_latent_upscale=True but latent_upscale_model is None; skipping upscale.")
            else:
                sep_res = _call_registered_node("LTXVSeparateAVLatent", av_latent=denoised_latent)
                if sep_res is not None:
                    v_lat, a_lat = sep_res[0], sep_res[1]
                    # Preserve clean Pass 1 audio latent for final audio decoding
                    pass1_audio_latent = _clone_to_cpu(a_lat)
                    up_res = _call_registered_node(
                        "MiniMaxH3LatentUpscaleWithModel",
                        model=latent_upscale_model,
                        samples=v_lat,
                        width=up_w,
                        height=up_h,
                    )
                    if up_res is not None:
                        v_lat_up = up_res[0]
                        if isinstance(v_lat_up, dict) and isinstance(v_lat_up.get("samples"), torch.Tensor) and isinstance(a_lat, dict) and isinstance(a_lat.get("samples"), torch.Tensor):
                            if a_lat["samples"].device != v_lat_up["samples"].device:
                                a_lat = dict(a_lat)
                                a_lat["samples"] = a_lat["samples"].to(device=v_lat_up["samples"].device)
                        concat_res = _call_registered_node(
                            "LTXVConcatAVLatent",
                            video_latent=v_lat_up,
                            audio_latent=a_lat,
                        )
                        if concat_res is not None:
                            up_latent = concat_res[0]
                            up_cond = _clone_to_cpu(up_ref_cond_pre) if up_ref_cond_pre is not None else cond

                            # Free Pass 1 latents/cond early before Pass 2 guide encode & sampling
                            del sampled_latent, denoised_latent, cond, latent, v_lat, a_lat, v_lat_up, up_res, concat_res, sep_res
                            final_latent = None
                            _soft_free_vram()

                            # Lightweight 5-frame boundary guide in Pass 2 (matches the 5f S-curve combine seam;
                            # cuts high-res guide VAE encoding & 3D attention tokens by 4.4x-11x vs full offset)
                            p2_guide_len = max(1, min(int(offset), 5))
                            p2_guide_sec = float(p2_guide_len) / safe_fps
                            g_start_up_frames = None
                            g_end_up_frames = None
                            n_va = int(video_a_images.shape[0]) if isinstance(video_a_images, torch.Tensor) else 0
                            n_vb = int(video_b_images.shape[0]) if isinstance(video_b_images, torch.Tensor) else 0

                            if bridge_mode != "head_b":
                                raw_start = video_a_images[max(0, n_va - p2_guide_len) : n_va] if n_va > 0 else video_a_images
                                g_start_up_frames = _resize_image_batch_to(raw_start, up_w, up_h)
                                if g_start_up_frames.shape[0] < p2_guide_len and g_start_up_frames.shape[0] > 0:
                                    pad_n = p2_guide_len - g_start_up_frames.shape[0]
                                    g_start_up_frames = torch.cat([g_start_up_frames[:1].repeat(pad_n, 1, 1, 1), g_start_up_frames], dim=0).contiguous()

                            if bridge_mode == "a_loop":
                                raw_end = video_a_images[0 : max(1, min(n_va, p2_guide_len))] if n_va > 0 else video_a_images
                                g_end_up_frames = _resize_image_batch_to(raw_end, up_w, up_h)
                                if g_end_up_frames.shape[0] < p2_guide_len and n_va > 0:
                                    pad_n = p2_guide_len - g_end_up_frames.shape[0]
                                    g_end_up_frames = torch.cat([g_end_up_frames, g_end_up_frames[-1:].repeat(pad_n, 1, 1, 1)], dim=0).contiguous()
                            elif bridge_mode != "a_extend":
                                raw_end = video_b_images[0 : max(1, min(n_vb, p2_guide_len))] if n_vb > 0 else video_b_images
                                g_end_up_frames = _resize_image_batch_to(raw_end, up_w, up_h)
                                if g_end_up_frames.shape[0] < p2_guide_len and g_end_up_frames.shape[0] > 0:
                                    pad_n = p2_guide_len - g_end_up_frames.shape[0]
                                    g_end_up_frames = torch.cat([g_end_up_frames, g_end_up_frames[-1:].repeat(pad_n, 1, 1, 1)], dim=0).contiguous()

                            p2_start_aud = _trim_audio_dict(video_a_audio, max(0.0, a_total_sec - p2_guide_sec), a_total_sec) if bridge_mode != "head_b" else None
                            p2_end_aud = (
                                _trim_audio_dict(video_a_audio, 0.0, p2_guide_sec)
                                if bridge_mode == "a_loop"
                                else (_trim_audio_dict(video_b_audio, 0.0, p2_guide_sec) if bridge_mode != "a_extend" else None)
                            )

                            if bridge_mode != "head_b":
                                up_g_start = _call_registered_node(
                                    "MiniMaxH3AddGuide",
                                    positive=up_cond,
                                    latent=up_latent,
                                    vae=vae_video,
                                    audio_vae=vae_audio,
                                    image=g_start_up_frames,
                                    audio=p2_start_aud,
                                    frame_idx=0,
                                )
                                if up_g_start is not None:
                                    up_cond = up_g_start[0]
                                    if isinstance(up_g_start, (list, tuple)) and len(up_g_start) > 1 and isinstance(up_g_start[1], dict):
                                        up_latent = up_g_start[1]

                            if bridge_mode != "a_extend":
                                up_g_end = _call_registered_node(
                                    "MiniMaxH3AddGuide",
                                    positive=up_cond,
                                    latent=up_latent,
                                    vae=vae_video,
                                    audio_vae=vae_audio,
                                    image=g_end_up_frames,
                                    audio=p2_end_aud,
                                    frame_idx=-int(p2_guide_len),
                                )
                                if up_g_end is not None:
                                    up_cond = up_g_end[0]
                                    if isinstance(up_g_end, (list, tuple)) and len(up_g_end) > 1 and isinstance(up_g_end[1], dict):
                                        up_latent = up_g_end[1]

                            if use_source_audio_driven:
                                up_latent, _, _ = _apply_source_audio_driven_latent(
                                    latent_dict=up_latent,
                                    vae_audio=vae_audio,
                                    driven_audio_dict=driven_audio_slice,
                                    lock_start_ratio=driven_lock_start,
                                    lock_end_ratio=driven_lock_end,
                                    is_pass2=True,
                                )

                            del g_start_up_frames, g_end_up_frames, p2_start_aud, p2_end_aud
                            gc.collect()
                            _soft_free_vram()

                            p2_win_f, p2_ov_f, p2_vram_gb = _calc_pass2_ccw_window(model, int(length), up_w, up_h)
                            if p2_win_f > 0:
                                print(
                                    f"[ComfyUI-H3-Bridge] Pass 2 fast refine (refs=stripped, guide={p2_guide_len}f, "
                                    f"CCW={p2_win_f}/{p2_ov_f}f on {p2_vram_gb:.1f}GB)"
                                )
                                up_sampled, _ = self._sample_pass2_chained_ccw(
                                    model=model,
                                    conditioning=up_cond,
                                    latent_image=up_latent,
                                    noise_seed=int(noise_seed) + 1,
                                    sampler_name=sampler_name,
                                    scheduler=scheduler,
                                    steps=int(latent_upscale_steps),
                                    cfg=cfg,
                                    denoise=0.3,
                                    win_frames=p2_win_f,
                                    ov_frames=p2_ov_f,
                                    unique_id=unique_id,
                                )
                            else:
                                print(
                                    f"[ComfyUI-H3-Bridge] Pass 2 fast refine (refs=stripped, guide={p2_guide_len}f, single-pass)"
                                )
                                up_sampled, _ = self._sample_latent(
                                    model=model,
                                    conditioning=up_cond,
                                    latent_image=up_latent,
                                    noise_seed=int(noise_seed) + 1,
                                    sampler_name=sampler_name,
                                    scheduler=scheduler,
                                    steps=int(latent_upscale_steps),
                                    cfg=cfg,
                                    denoise=0.3,
                                )
                            final_latent = up_sampled
                            del up_latent, up_cond, up_ref_cond_pre
                            _soft_free_vram()
                            out_width, out_height = up_w, up_h
                            did_upscale = True
                            print(f"[ComfyUI-H3-Bridge] Latent upscale completed -> {out_width}x{out_height}")

        _send_h3_progress(unique_id, "VAE decoding...", 0.82)
        sep_final = _call_registered_node("LTXVSeparateAVLatent", av_latent=final_latent)
        skip_audio_vae_decode = bool(use_source_audio_driven and driven_full_covered and driven_audio_slice is not None)
        if sep_final is not None:
            cut_img = self._decode_video_latent(vae_video, sep_final[0])
            if skip_audio_vae_decode:
                cut_aud = _sanitize_audio_dict(driven_audio_slice)
                print("[ComfyUI-H3-Bridge] Source Audio Driven: bypassed VAEDecodeAudio (lossless raw source audio).")
            else:
                aud_lat_to_decode = pass1_audio_latent if pass1_audio_latent is not None else sep_final[1]
                cut_aud = self._decode_audio_latent(vae_audio, aud_lat_to_decode)
        else:
            cut_img = self._decode_video_latent(vae_video, final_latent)
            if skip_audio_vae_decode:
                cut_aud = _sanitize_audio_dict(driven_audio_slice)
                print("[ComfyUI-H3-Bridge] Source Audio Driven: bypassed VAEDecodeAudio (lossless raw source audio).")
            else:
                aud_lat_to_decode = pass1_audio_latent if pass1_audio_latent is not None else final_latent
                cut_aud = self._decode_audio_latent(vae_audio, aud_lat_to_decode)
        del final_latent, sep_final, pass1_audio_latent

        cut_img_out = _resize_image_batch_to(cut_img, out_width, out_height)
        del cut_img
        gc.collect()

        if enable_deflicker:
            _send_h3_progress(unique_id, "Deflickering...", 0.91)
            cut_img_out = _apply_deflicker(
                cut_img_out,
                strength=float(deflicker_strength),
                optical_flow_model=optical_flow_model,
                in_place=True,
            )

        if not did_upscale:
            print(f"[ComfyUI-H3-Bridge] Rendered at base resolution -> {out_width}x{out_height}")

        _send_h3_progress(unique_id, "Combining timeline...", 0.94)
        # Separate generation guide length (`offset`) from combine crossfade width (`blend_frames`)
        # Trimming the redundant outer guide frames from the generated clip keeps the original Video A/B
        # background 100% sharp and limits crossfading to a tight S-curve seam (~0.2s).
        blend_frames = max(1, min(int(offset), 5))
        trim_guide = max(0, int(offset) - blend_frames)
        blend_sec = float(blend_frames) / safe_fps
        trim_guide_sec = float(trim_guide) / safe_fps
        ov_sec = float(offset) / safe_fps

        def _trim_audio_edges(aud_dict, head_sec: float, tail_sec: float):
            if not isinstance(aud_dict, dict) or not isinstance(aud_dict.get("waveform"), torch.Tensor) or aud_dict["waveform"].numel() == 0:
                return aud_dict
            sr_c = max(1, int(aud_dict.get("sample_rate", 44100)))
            dur_c = float(aud_dict["waveform"].shape[-1]) / float(sr_c)
            s_t = max(0.0, head_sec)
            e_t = max(s_t + 0.01, dur_c - max(0.0, tail_sec))
            if s_t <= 1e-4 and e_t >= dur_c - 1e-4:
                return aud_dict
            return _trim_audio_dict(aud_dict, s_t, min(dur_c, e_t))

        va_src_for_combine = None if (bridge_mode == "a_retake" and a_start <= 0.002) else video_a_images
        vb_src_for_combine = None if (bridge_mode == "a_retake" and a_end >= 0.998) else video_b_images
        pre_keep = int(va_src_for_combine.shape[0]) if isinstance(va_src_for_combine, torch.Tensor) else 0
        post_keep = int(vb_src_for_combine.shape[0]) if isinstance(vb_src_for_combine, torch.Tensor) else 0
        n_cut_raw = int(cut_img_out.shape[0]) if isinstance(cut_img_out, torch.Tensor) else 0

        if bridge_mode == "head_b":
            cut_for_combine = cut_img_out[: max(blend_frames + 1, n_cut_raw - trim_guide)] if trim_guide > 0 and n_cut_raw > trim_guide + blend_frames else cut_img_out
            aud_for_combine = _trim_audio_edges(cut_aud, 0.0, trim_guide_sec) if trim_guide > 0 else cut_aud
            combined_img = _assemble_segments_with_overlap([cut_for_combine, vb_src_for_combine], out_width, out_height, blend_frames)
            if use_source_audio_driven and _has_real_audio(full_src_audio_for_driven):
                b_end_sec = b_end * driven_orig_sec
                if driven_full_covered:
                    combined_aud = _sanitize_audio_dict(_trim_audio_dict(full_src_audio_for_driven, driven_win_start_sec, b_end_sec))
                else:
                    xf = min(0.04, driven_missing_head_sec * 0.5, driven_covered_sec * 0.5)
                    gen_head = _trim_audio_dict(cut_aud, 0.0, driven_missing_head_sec + xf)
                    src_body = _sanitize_audio_dict(_trim_audio_dict(full_src_audio_for_driven, 0.0, b_end_sec))
                    combined_aud = _concat_audio_with_overlap(gen_head, src_body, xf)
            else:
                combined_aud = _concat_audio_with_overlap(aud_for_combine, video_b_audio, blend_sec)
        elif bridge_mode == "a_extend":
            cut_for_combine = cut_img_out[trim_guide:] if trim_guide > 0 and n_cut_raw > trim_guide + blend_frames else cut_img_out
            aud_for_combine = _trim_audio_edges(cut_aud, trim_guide_sec, 0.0) if trim_guide > 0 else cut_aud
            combined_img = _assemble_segments_with_overlap([va_src_for_combine, cut_for_combine], out_width, out_height, blend_frames)
            if use_source_audio_driven and _has_real_audio(full_src_audio_for_driven):
                a_start_sec = a_start * driven_orig_sec
                ext_after_sec = float(max(0, n_cut_raw - offset)) / safe_fps
                target_end_sec = a_end * driven_orig_sec + ext_after_sec
                if target_end_sec <= driven_orig_sec + 0.02:
                    combined_aud = _sanitize_audio_dict(_trim_audio_dict(full_src_audio_for_driven, a_start_sec, min(driven_orig_sec, target_end_sec)))
                else:
                    xf = min(0.04, driven_covered_sec * 0.5, max(0.0, gen_dur_sec - driven_covered_sec) * 0.5)
                    src_body = _sanitize_audio_dict(_trim_audio_dict(full_src_audio_for_driven, a_start_sec, driven_orig_sec))
                    gen_tail = _trim_audio_dict(cut_aud, max(0.0, driven_covered_sec - xf), gen_dur_sec)
                    combined_aud = _concat_audio_with_overlap(src_body, gen_tail, xf)
            else:
                combined_aud = _concat_audio_with_overlap(video_a_audio, aud_for_combine, blend_sec)
        elif bridge_mode == "a_loop":
            # Trim leading redundant guide (`trim_guide`) and full trailing loop overlap (`offset`)
            end_idx = max(trim_guide + 1, n_cut_raw - offset) if n_cut_raw > offset + trim_guide else max(1, n_cut_raw - offset)
            start_idx = trim_guide if (trim_guide > 0 and end_idx > trim_guide + blend_frames) else 0
            cut_loop_img = cut_img_out[start_idx:end_idx]
            cut_loop_aud = _trim_audio_edges(cut_aud, trim_guide_sec if start_idx > 0 else 0.0, ov_sec)
            combined_img = _assemble_segments_with_overlap([va_src_for_combine, cut_loop_img], out_width, out_height, blend_frames)
            combined_aud = _concat_audio_with_overlap(video_a_audio, cut_loop_aud, blend_sec)
        else:
            # Both `ab` and `a_retake` have start & end guides
            if trim_guide > 0 and n_cut_raw > 2 * trim_guide + 2 * blend_frames:
                cut_for_combine = cut_img_out[trim_guide : n_cut_raw - trim_guide]
                aud_for_combine = _trim_audio_edges(cut_aud, trim_guide_sec, trim_guide_sec)
                eff_blend = blend_frames
                eff_blend_sec = blend_sec
            else:
                cut_for_combine = cut_img_out
                aud_for_combine = cut_aud
                eff_blend = offset
                eff_blend_sec = ov_sec

            if bridge_mode == "a_retake" and isinstance(retake_orig_total_frames, int) and retake_orig_total_frames > 0:
                # Align frame count strictly within the retake interior BEFORE combining,
                # so the boundary seams (eff_blend frames on each side) stay completely untouched.
                retake_target_inner = max(1, retake_orig_total_frames - pre_keep - post_keep)
                eff_ov_pre = min(eff_blend, pre_keep) if pre_keep > 0 else 0
                eff_ov_post = min(eff_blend, post_keep) if post_keep > 0 else 0
                target_cut_len = retake_target_inner + eff_ov_pre + eff_ov_post
                if int(cut_for_combine.shape[0]) != target_cut_len:
                    cut_for_combine = _adjust_interior_frame_count(
                        cut_for_combine,
                        target_cut_len,
                        protect_edges=eff_blend,
                    )

            combined_img = _assemble_segments_with_overlap(
                [va_src_for_combine, cut_for_combine, vb_src_for_combine],
                out_width,
                out_height,
                eff_blend,
            )
            if bridge_mode == "a_retake" and use_source_audio_driven and _has_real_audio(full_src_audio_for_driven):
                combined_aud = _sanitize_audio_dict(full_src_audio_for_driven)
            else:
                aud_a_cut = _concat_audio_with_overlap(video_a_audio, aud_for_combine, eff_blend_sec)
                combined_aud = _concat_audio_with_overlap(aud_a_cut, video_b_audio, eff_blend_sec)

        # Release source video tensors immediately after preallocated assembly
        del video_a_images, video_b_images, va_src_for_combine, vb_src_for_combine
        gc.collect()

        if bridge_mode == "a_retake" and isinstance(retake_orig_total_frames, int) and retake_orig_total_frames > 0:
            cur_f = int(combined_img.shape[0]) if isinstance(combined_img, torch.Tensor) else 0
            if cur_f > retake_orig_total_frames:
                # Trim excess strictly before the trailing segment tail so the final ~17 frames keep natural motion
                safe_tail_protect = min(max(0, cur_f - 1), max(post_keep, offset + 17))
                region_start = max(0, min(cur_f - 2, max(0, pre_keep - offset))) if pre_keep > 0 else 0
                region_end = max(region_start + 1, min(cur_f - safe_tail_protect, cur_f - max(0, post_keep - offset)))
                if region_end <= region_start:
                    region_start = 0
                    region_end = max(1, cur_f - safe_tail_protect)
                excess = cur_f - retake_orig_total_frames
                region_len = region_end - region_start
                if excess > 0 and region_len > excess:
                    drop_offsets = set(
                        int(round(i * region_len / float(excess)))
                        for i in range(excess)
                    )
                    keep_indices = [
                        idx_f for idx_f in range(cur_f)
                        if not (region_start <= idx_f < region_end and (idx_f - region_start) in drop_offsets)
                    ]
                    if len(keep_indices) >= retake_orig_total_frames:
                        combined_img = combined_img[keep_indices[:retake_orig_total_frames]].contiguous()
                    else:
                        combined_img = combined_img[keep_indices].contiguous()
                if int(combined_img.shape[0]) > retake_orig_total_frames:
                    # Drop from interior before the protected tail instead of chopping the very end
                    cut_point = max(1, int(combined_img.shape[0]) - safe_tail_protect)
                    over = int(combined_img.shape[0]) - retake_orig_total_frames
                    rm_from = max(0, cut_point - over)
                    rm_to = min(int(combined_img.shape[0]), rm_from + over)
                    if rm_to > rm_from:
                        combined_img = torch.cat([combined_img[:rm_from], combined_img[rm_to:]], dim=0).contiguous()
                    if int(combined_img.shape[0]) > retake_orig_total_frames:
                        combined_img = combined_img[:retake_orig_total_frames].contiguous()

            if 0 < int(combined_img.shape[0]) < retake_orig_total_frames:
                # Smoothly blend adjacent frames to fill missing frames instead of repeating a static frame (prevents stop-motion)
                while int(combined_img.shape[0]) < retake_orig_total_frames:
                    n_cur = int(combined_img.shape[0])
                    if n_cur >= 2:
                        insert_at = max(1, min(n_cur - 1, int(round(n_cur * 0.65))))
                        blended_f = 0.5 * (combined_img[insert_at - 1 : insert_at] + combined_img[insert_at : insert_at + 1])
                        combined_img = torch.cat([combined_img[:insert_at], blended_f, combined_img[insert_at:]], dim=0).contiguous()
                    else:
                        combined_img = torch.cat([combined_img, combined_img[-1:]], dim=0).contiguous()

            if isinstance(combined_aud, dict) and isinstance(combined_aud.get("waveform"), torch.Tensor) and retake_orig_total_sec and retake_orig_total_sec > 0:
                sr_out = int(combined_aud.get("sample_rate", 44100))
                target_samples = max(1, int(round(retake_orig_total_sec * sr_out)))
                wf_out = combined_aud["waveform"]
                if wf_out.shape[-1] > target_samples:
                    combined_aud = {"waveform": wf_out[..., :target_samples].contiguous(), "sample_rate": sr_out}
                elif wf_out.shape[-1] < target_samples:
                    pad_s = target_samples - wf_out.shape[-1]
                    combined_aud = {
                        "waveform": torch.cat([wf_out, torch.zeros((*wf_out.shape[:-1], pad_s), dtype=wf_out.dtype, device=wf_out.device)], dim=-1).contiguous(),
                        "sample_rate": sr_out,
                    }

        _send_h3_progress(unique_id, "Completed", 1.0)
        return (cut_img_out, cut_aud, combined_img, combined_aud, float(safe_fps))
