import base64
import io
import inspect
import json
import math
import os
import numpy as np
import torch
import folder_paths
import nodes


def _calc_h3_frame_length(duration_sec: float, fps: float = 24.0) -> int:
    raw = max(5, int(round(float(duration_sec) * float(fps))))
    return raw + (5 - (raw % 17)) % 17


def _calc_resolution(aspect_ratio: str, megapixels: float, multiple: int = 32):
    mp = max(0.05, float(megapixels))
    m = max(16, int(multiple))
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
    rw, rh = ratio_map.get(aspect_ratio, (9.0, 16.0))
    total_pixels = mp * 1_000_000.0
    h = max(m, int(round(math.sqrt(total_pixels * rh / rw) / m)) * m)
    w = max(m, int(round(total_pixels / max(1, h) / m)) * m)
    return w, h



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


def _resize_image_batch_to(images: torch.Tensor, width: int, height: int) -> torch.Tensor:
    if images is None or not isinstance(images, torch.Tensor) or images.numel() == 0:
        return torch.zeros((1, height, width, 3), dtype=torch.float32)
    if images.shape[1] == height and images.shape[2] == width:
        return images
    nchw = images.permute(0, 3, 1, 2).to(torch.float32)
    resized = torch.nn.functional.interpolate(nchw, size=(height, width), mode="bicubic", align_corners=False)
    return torch.clamp(resized.permute(0, 2, 3, 1), 0.0, 1.0)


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
    n_ov = max(0, min(int(ov), base_frames.shape[0], add_frames.shape[0]))
    if n_ov <= 0:
        return torch.cat([base_frames, add_frames], dim=0).contiguous()
    alphas = torch.linspace(
        1.0 / (n_ov + 1),
        n_ov / (n_ov + 1),
        steps=n_ov,
        device=base_frames.device,
        dtype=base_frames.dtype,
    ).view(n_ov, 1, 1, 1)
    blended_ov = base_frames[-n_ov:] * (1.0 - alphas) + add_frames[:n_ov] * alphas
    return torch.cat([base_frames[:-n_ov], blended_ov, add_frames[n_ov:]], dim=0).contiguous()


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


def _apply_deflicker(frames: torch.Tensor, strength: float = 0.35, optical_flow_model=None) -> torch.Tensor:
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

    out = frames.to(torch.float32).clone()
    luma = 0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]
    frame_means = luma.mean(dim=(1, 2), keepdim=True)
    padded = torch.cat([frame_means[:1], frame_means, frame_means[-1:]], dim=0)
    smooth_means = 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]
    gain = torch.clamp(smooth_means / torch.clamp(frame_means, min=1e-4), 0.75, 1.35).unsqueeze(-1)
    gain_blended = (1.0 - s) * 1.0 + s * gain
    out = out * gain_blended

    prev_blend = torch.empty_like(out)
    prev_blend[0] = out[0]
    prev_blend[1:] = 0.5 * (out[1:] + out[:-1])
    out = (1.0 - 0.35 * s) * out + (0.35 * s) * prev_blend
    return torch.clamp(out, 0.0, 1.0)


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
        if k in allowed_kw_names or (accepts_varkw and k not in ("ref_image_0", "ref_image_1", "ref_image_2", "ref_image_3")):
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
            if cap.isOpened():
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                frames = []
                if total_frames > 0:
                    s_idx = max(0, min(total_frames - 1, int(total_frames * trim_start_ratio)))
                    e_idx = max(s_idx + 1, min(total_frames, int(total_frames * trim_end_ratio)))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, s_idx)
                    cur = s_idx
                    while cur < e_idx:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                        frames.append(rgb)
                        cur += 1
                cap.release()
                if frames:
                    img_tensor = torch.from_numpy(np.stack(frames, axis=0))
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
            return res[0]
        if hasattr(vae_audio, "decode"):
            samples = audio_latent["samples"] if isinstance(audio_latent, dict) and "samples" in audio_latent else audio_latent
            decoded = vae_audio.decode(samples)
            if isinstance(decoded, torch.Tensor):
                if decoded.ndim == 2:
                    decoded = decoded.unsqueeze(0)
                return {"waveform": decoded.contiguous(), "sample_rate": int(fallback_sr)}
        return {"waveform": torch.zeros((1, 1, int(fallback_sr)), dtype=torch.float32), "sample_rate": int(fallback_sr)}

    def _sample_latent(self, model, conditioning, latent_image, noise_seed, sampler_name, scheduler, steps, cfg, denoise=1.0):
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
            out_res = _call_registered_node(
                "SamplerCustomAdvanced",
                noise=noise_res[0],
                guider=guider_res[0],
                sampler=sampler_res[0],
                sigmas=sigmas_res[0],
                latent_image=latent_image,
            )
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
            latent_image=latent_image,
            denoise=float(denoise),
        )
        if ks_res is not None:
            return ks_res[0], ks_res[0]

        return latent_image, latent_image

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

        if bridge_mode == "head_b":
            video_a_images, video_a_audio = self._empty_image(), self._empty_audio()
            video_b_images, video_b_audio = self._load_video_frames_and_audio(video_b, b_start, b_end)
        elif bridge_mode == "a_extend":
            video_a_images, video_a_audio = self._load_video_frames_and_audio(video_a, a_start, a_end)
            video_b_images, video_b_audio = self._empty_image(), self._empty_audio()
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
            _ov_eff = min(_ov_est, max(1, retake_seg_frames // 2))
            _has_pre = (s_f > 0)
            _has_post = (e_f < n_a)
            _ov_overlap_frames = ((_ov_eff if _has_pre else 0) + (_ov_eff if _has_post else 0))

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

        va_norm = _resize_image_batch_to(video_a_images, width, height)
        vb_norm = _resize_image_batch_to(video_b_images, width, height)

        try:
            parsed_offset = int(str(overlap_offset).strip())
        except Exception:
            parsed_offset = 22

        offset = max(1, min(parsed_offset, max(1, length // 2)))

        a_tail_start = max(0, va_norm.shape[0] - offset)
        a_head_end = min(va_norm.shape[0], offset)
        b_head_end = min(vb_norm.shape[0], offset)

        offset_sec = float(offset) / safe_fps
        a_total_sec = (
            float(video_a_audio["waveform"].shape[-1]) / max(1, int(video_a_audio.get("sample_rate", 44100)))
            if isinstance(video_a_audio, dict) and isinstance(video_a_audio.get("waveform"), torch.Tensor)
            else float(va_norm.shape[0]) / safe_fps
        )

        if bridge_mode == "a_extend":
            # Video A Extend: continue after the end of trimmed Video A (start guide only, no end guide)
            guide_start_frames = va_norm[a_tail_start : va_norm.shape[0]].contiguous()
            if guide_start_frames.shape[0] < offset and va_norm.shape[0] > 0:
                pad_n = offset - guide_start_frames.shape[0]
                guide_start_frames = torch.cat([guide_start_frames[:1].repeat(pad_n, 1, 1, 1), guide_start_frames], dim=0).contiguous()
            if guide_start_frames.shape[0] == 0:
                guide_start_frames = va_norm[:1].contiguous()
            guide_end_frames = None
            guide_start_audio = _trim_audio_dict(video_a_audio, max(0.0, a_total_sec - offset_sec), a_total_sec)
            guide_end_audio = None
        elif bridge_mode == "a_loop":
            # Video A Loop: connect end of Video A -> generated bridge -> start of Video A
            # - Start guide (frame_idx=0): trailing offset frames & audio of Video A
            # - End guide (frame_idx=-offset): leading offset frames & audio of Video A
            guide_start_frames = va_norm[a_tail_start : va_norm.shape[0]].contiguous()
            if guide_start_frames.shape[0] < offset and va_norm.shape[0] > 0:
                pad_n = offset - guide_start_frames.shape[0]
                guide_start_frames = torch.cat([guide_start_frames[:1].repeat(pad_n, 1, 1, 1), guide_start_frames], dim=0).contiguous()
            guide_end_frames = va_norm[0 : min(va_norm.shape[0], offset)].contiguous()
            if guide_end_frames.shape[0] < offset and va_norm.shape[0] > 0:
                pad_n = offset - guide_end_frames.shape[0]
                guide_end_frames = torch.cat([guide_end_frames, guide_end_frames[-1:].repeat(pad_n, 1, 1, 1)], dim=0).contiguous()
            guide_start_audio = _trim_audio_dict(video_a_audio, max(0.0, a_total_sec - offset_sec), a_total_sec)
            guide_end_audio = _trim_audio_dict(video_a_audio, 0.0, offset_sec)
        elif bridge_mode == "a_retake":
            full_a_norm = _resize_image_batch_to(full_a_imgs, width, height) if "full_a_imgs" in locals() and isinstance(full_a_imgs, torch.Tensor) and full_a_imgs.shape[0] > 0 else torch.zeros((0, height, width, 3), dtype=torch.float32)
            n_full = int(full_a_norm.shape[0])

            # Start guide (frame_idx=0): end of leading segment [0.0, a_start], or fallback to source video frames around s_f
            if va_norm.shape[0] > 0:
                pre_start = max(0, va_norm.shape[0] - offset)
                guide_start_frames = va_norm[pre_start : va_norm.shape[0]].contiguous()
            elif n_full > 0:
                anchor_s = max(0, min(n_full - 1, int(round(n_full * a_start))))
                g_s = max(0, anchor_s - offset)
                g_e = max(g_s + 1, min(n_full, anchor_s + 1))
                guide_start_frames = full_a_norm[g_s:g_e].contiguous()
            elif vb_norm.shape[0] > 0:
                guide_start_frames = vb_norm[:1].contiguous()
            else:
                guide_start_frames = torch.zeros((1, height, width, 3), dtype=torch.float32)

            # End guide (frame_idx=-offset): start of trailing segment [a_end, 1.0], or fallback to source video frames around e_f
            if vb_norm.shape[0] > 0:
                guide_end_frames = vb_norm[0 : min(vb_norm.shape[0], offset)].contiguous()
            elif n_full > 0:
                anchor_e = max(0, min(n_full - 1, int(round(n_full * a_end))))
                g_s = max(0, min(n_full - 1, anchor_e))
                g_e = max(g_s + 1, min(n_full, g_s + offset))
                guide_end_frames = full_a_norm[g_s:g_e].contiguous()
            elif va_norm.shape[0] > 0:
                guide_end_frames = va_norm[-1:].contiguous()
            else:
                guide_end_frames = torch.zeros((1, height, width, 3), dtype=torch.float32)
            b_total_sec = (
                float(video_b_audio["waveform"].shape[-1]) / max(1, int(video_b_audio.get("sample_rate", 44100)))
                if isinstance(video_b_audio, dict) and isinstance(video_b_audio.get("waveform"), torch.Tensor)
                else float(vb_norm.shape[0]) / safe_fps
            )
            guide_start_audio = _trim_audio_dict(video_a_audio, max(0.0, a_total_sec - offset_sec), a_total_sec)
            guide_end_audio = _trim_audio_dict(video_b_audio, 0.0, min(b_total_sec, offset_sec))
        else:
            guide_start_frames = va_norm[a_tail_start : va_norm.shape[0]].contiguous()
            if guide_start_frames.shape[0] == 0:
                guide_start_frames = va_norm[:1].contiguous()
            guide_end_frames = vb_norm[0 : max(1, b_head_end)].contiguous()
            guide_start_audio = _trim_audio_dict(video_a_audio, max(0.0, a_total_sec - offset_sec), a_total_sec)
            guide_end_audio = _trim_audio_dict(video_b_audio, 0.0, offset_sec)

        ref2v_kwargs = {
            "clip": clip,
            "vae": vae_video,
            "audio_vae": vae_audio,
            "prompt": str(resolved_prompt or ""),
            "width": int(width),
            "height": int(height),
            "length": int(length),
            "ref_image_size": str(ref_image_size),
        }
        state_refs = state.get("refImages") if isinstance(state.get("refImages"), list) else []
        r0 = ref_image_0 if ref_image_0 is not None else _load_single_ref_image(state_refs[0] if len(state_refs) > 0 else "", width, height)
        r1 = ref_image_1 if ref_image_1 is not None else _load_single_ref_image(state_refs[1] if len(state_refs) > 1 else "", width, height)
        r2 = ref_image_2 if ref_image_2 is not None else _load_single_ref_image(state_refs[2] if len(state_refs) > 2 else "", width, height)
        r3 = ref_image_3 if ref_image_3 is not None else _load_single_ref_image(state_refs[3] if len(state_refs) > 3 else "", width, height)
        if r0 is not None:
            ref2v_kwargs["ref_image_0"] = _resize_image_batch_to(r0, width, height)
        if r1 is not None:
            ref2v_kwargs["ref_image_1"] = _resize_image_batch_to(r1, width, height)
        if r2 is not None:
            ref2v_kwargs["ref_image_2"] = _resize_image_batch_to(r2, width, height)
        if r3 is not None:
            ref2v_kwargs["ref_image_3"] = _resize_image_batch_to(r3, width, height)

        ref_out = _call_registered_node("MiniMaxH3ReferenceToVideo", **ref2v_kwargs)
        if ref_out is not None:
            cond, latent = ref_out[0], ref_out[1]
        else:
            cond = clip.encode_from_widgets(str(resolved_prompt or ""), append_zero=True) if hasattr(clip, "encode_from_widgets") else []
            latent = {
                "samples": torch.zeros((1, 16, max(1, (length - 1) // 4 + 1), height // 8, width // 8), dtype=torch.float32)
            }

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
                    up_w = max(64, int(upscale_width))
                    up_h = max(64, int(upscale_height))
                    if (width > height and up_w < up_h) or (height > width and up_w > up_h):
                        up_w, up_h = up_h, up_w
                    up_res = _call_registered_node(
                        "MiniMaxH3LatentUpscaleWithModel",
                        model=latent_upscale_model,
                        samples=v_lat,
                        width=up_w,
                        height=up_h,
                    )
                    if up_res is not None:
                        v_lat_up = up_res[0]
                        concat_res = _call_registered_node(
                            "LTXVConcatAVLatent",
                            video_latent=v_lat_up,
                            audio_latent=a_lat,
                        )
                        if concat_res is not None:
                            up_latent = concat_res[0]
                            up_ref_kwargs = {
                                "clip": clip,
                                "vae": vae_video,
                                "audio_vae": vae_audio,
                                "prompt": str(resolved_prompt or ""),
                                "width": up_w,
                                "height": up_h,
                                "length": int(length),
                                "ref_image_size": str(ref_image_size),
                            }
                            if ref_image_0 is not None:
                                up_ref_kwargs["ref_image_0"] = _resize_image_batch_to(ref_image_0, up_w, up_h)
                            if ref_image_1 is not None:
                                up_ref_kwargs["ref_image_1"] = _resize_image_batch_to(ref_image_1, up_w, up_h)
                            if ref_image_2 is not None:
                                up_ref_kwargs["ref_image_2"] = _resize_image_batch_to(ref_image_2, up_w, up_h)
                            if ref_image_3 is not None:
                                up_ref_kwargs["ref_image_3"] = _resize_image_batch_to(ref_image_3, up_w, up_h)

                            up_ref_out = _call_registered_node("MiniMaxH3ReferenceToVideo", **up_ref_kwargs)
                            up_cond = up_ref_out[0] if up_ref_out is not None else cond

                            va_up = _resize_image_batch_to(video_a_images, up_w, up_h)
                            vb_up = _resize_image_batch_to(video_b_images, up_w, up_h)
                            if bridge_mode == "a_extend":
                                g_start_up_frames = va_up[max(0, va_up.shape[0] - offset) : va_up.shape[0]].contiguous()
                                if g_start_up_frames.shape[0] < offset and va_up.shape[0] > 0:
                                    pad_n = offset - g_start_up_frames.shape[0]
                                    g_start_up_frames = torch.cat([g_start_up_frames[:1].repeat(pad_n, 1, 1, 1), g_start_up_frames], dim=0).contiguous()
                                if g_start_up_frames.shape[0] == 0:
                                    g_start_up_frames = va_up[:1].contiguous()
                                g_end_up_frames = None
                            elif bridge_mode == "a_loop":
                                g_start_up_frames = va_up[max(0, va_up.shape[0] - offset) : va_up.shape[0]].contiguous()
                                if g_start_up_frames.shape[0] == 0:
                                    g_start_up_frames = va_up[:1].contiguous()
                                g_end_up_frames = va_up[0 : max(1, min(va_up.shape[0], offset))].contiguous()
                            else:
                                g_start_up_frames = va_up[max(0, va_up.shape[0] - offset) : va_up.shape[0]].contiguous()
                                if g_start_up_frames.shape[0] == 0:
                                    g_start_up_frames = va_up[:1].contiguous()
                                g_end_up_frames = vb_up[0 : max(1, min(vb_up.shape[0], offset))].contiguous()

                            if bridge_mode != "head_b":
                                up_g_start = _call_registered_node(
                                    "MiniMaxH3AddGuide",
                                    positive=up_cond,
                                    latent=up_latent,
                                    vae=vae_video,
                                    audio_vae=vae_audio,
                                    image=g_start_up_frames,
                                    audio=guide_start_audio,
                                    frame_idx=0,
                                )
                                if up_g_start is not None:
                                    up_cond = up_g_start[0]

                            if bridge_mode != "a_extend":
                                up_g_end = _call_registered_node(
                                    "MiniMaxH3AddGuide",
                                    positive=up_cond,
                                    latent=up_latent,
                                    vae=vae_video,
                                    audio_vae=vae_audio,
                                    image=g_end_up_frames,
                                    audio=guide_end_audio,
                                    frame_idx=-int(offset),
                                )
                                if up_g_end is not None:
                                    up_cond = up_g_end[0]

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
                            out_width, out_height = up_w, up_h
                            did_upscale = True
                            print(f"[ComfyUI-H3-Bridge] Latent upscale completed -> {out_width}x{out_height}")

        _send_h3_progress(unique_id, "VAE decoding...", 0.82)
        sep_final = _call_registered_node("LTXVSeparateAVLatent", av_latent=final_latent)
        if sep_final is not None:
            cut_img = self._decode_video_latent(vae_video, sep_final[0])
            cut_aud = self._decode_audio_latent(vae_audio, sep_final[1])
        else:
            cut_img = self._decode_video_latent(vae_video, final_latent)
            cut_aud = self._decode_audio_latent(vae_audio, final_latent)

        cut_img_out = _resize_image_batch_to(cut_img, out_width, out_height)

        if enable_deflicker:
            _send_h3_progress(unique_id, "Deflickering...", 0.91)
            cut_img_out = _apply_deflicker(
                cut_img_out,
                strength=float(deflicker_strength),
                optical_flow_model=optical_flow_model,
            )

        if isinstance(cut_img_out, torch.Tensor) and cut_img_out.numel() > 0:
            mid_idx = cut_img_out.shape[0] // 2

        if bridge_mode == "a_retake" and a_start <= 0.002:
            va_out = torch.zeros((0, out_height, out_width, 3), dtype=torch.float32)
        else:
            va_out = _resize_image_batch_to(video_a_images, out_width, out_height)

        if bridge_mode == "a_retake" and a_end >= 0.998:
            vb_out = torch.zeros((0, out_height, out_width, 3), dtype=torch.float32)
        else:
            vb_out = _resize_image_batch_to(video_b_images, out_width, out_height)

        if not did_upscale:
            print(f"[ComfyUI-H3-Bridge] Rendered at base resolution -> {out_width}x{out_height}")

        _send_h3_progress(unique_id, "Combining timeline...", 0.94)
        ov_sec = float(offset) / safe_fps
        if bridge_mode == "head_b":
            combined_img = _extend_with_overlap(cut_img_out, vb_out, offset)
            combined_aud = _concat_audio_with_overlap(cut_aud, video_b_audio, ov_sec)
        elif bridge_mode == "a_extend":
            combined_img = _extend_with_overlap(va_out, cut_img_out, offset)
            combined_aud = _concat_audio_with_overlap(video_a_audio, cut_aud, ov_sec)
        elif bridge_mode == "a_loop":
            # Trim trailing overlap frames/audio from generated bridge so loop end doesn't duplicate Video A start
            n_cut = cut_img_out.shape[0] if isinstance(cut_img_out, torch.Tensor) else 0
            keep_cut = max(1, n_cut - offset) if n_cut > offset else n_cut
            cut_loop_img = cut_img_out[:keep_cut].contiguous()
            cut_loop_aud = cut_aud
            if isinstance(cut_aud, dict) and isinstance(cut_aud.get("waveform"), torch.Tensor) and cut_aud["waveform"].numel() > 0:
                sr_c = int(cut_aud.get("sample_rate", 44100))
                wf_c = cut_aud["waveform"]
                cut_dur_sec = float(wf_c.shape[-1]) / max(1, sr_c)
                if cut_dur_sec > ov_sec:
                    cut_loop_aud = _trim_audio_dict(cut_aud, 0.0, max(0.01, cut_dur_sec - ov_sec))
            combined_img = _extend_with_overlap(va_out, cut_loop_img, offset)
            combined_aud = _concat_audio_with_overlap(video_a_audio, cut_loop_aud, ov_sec)
        else:
            a_plus_cut = _extend_with_overlap(va_out, cut_img_out, offset)
            combined_img = _extend_with_overlap(a_plus_cut, vb_out, offset)
            aud_a_cut = _concat_audio_with_overlap(video_a_audio, cut_aud, ov_sec)
            combined_aud = _concat_audio_with_overlap(aud_a_cut, video_b_audio, ov_sec)

        if bridge_mode == "a_retake" and isinstance(retake_orig_total_frames, int) and retake_orig_total_frames > 0:
            cur_f = int(combined_img.shape[0]) if isinstance(combined_img, torch.Tensor) else 0
            if cur_f > retake_orig_total_frames:
                # Trim excess strictly before the trailing segment tail so the final ~17 frames keep natural motion
                pre_keep = int(va_out.shape[0]) if isinstance(va_out, torch.Tensor) else 0
                post_keep = int(vb_out.shape[0]) if isinstance(vb_out, torch.Tensor) else 0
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
