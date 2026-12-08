#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import math
import os
import re
import time
from pathlib import Path

os.environ.setdefault("DIFFSYNTH_ATTENTION_IMPLEMENTATION", "torch")
os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from torch import Tensor

from semwm import CausalKVCache, IncrementalTemporalDecoder, dmd_sample_chunk, dmd_sigmas

WIDTH, HEIGHT = 1280, 736
LATENT_W, LATENT_H = 80, 46
CHUNK_LATENTS, FRAMES_PER_CHUNK, FPS = 5, 17, 24
AUDIO_T = 85

FP_KEYS = {"none", "W", "S", "A", "D", "J", "L", "I", "K", "WxA", "WxD", "WxJ", "WxL"}
FP_ALIASES = {"W+A": "WxA", "W+D": "WxD", "W+J": "WxJ", "W+L": "WxL", "idle": "none", "Idle": "none"}

TP_KEYS = {
    "none", "W", "S", "A", "D", "W+A", "W+D", "S+A", "S+D",
    "J", "L", "I", "K", "I+J", "I+L", "K+J", "K+L",
    "W|J", "W|L", "S|J", "S|L", "A|J", "A|L", "D|J", "D|L",
    "W+A|J", "W+A|L", "W+D|J", "W+D|L", "S+A|J", "S+A|L", "S+D|J", "S+D|L",
}
TP_ALIASES = {"idle": "none", "Idle": "none"}

_LORA_RE = re.compile(
    r"(?:diffusion_model\.)?((?:blocks|token_refiner\.blocks)\.\d+\.attn\.(?:qkv_proj|out_proj))\.lora_([AB])(?:\.default)?\.weight\Z"
)


def parse_actions(spec: str, mode: str) -> list[str]:
    valid = FP_KEYS if mode == "fp" else TP_KEYS
    aliases = FP_ALIASES if mode == "fp" else TP_ALIASES
    keys: list[str] = []
    for item in spec.split(","):
        tok = item.strip()
        if not tok:
            continue
        key, count_s = tok.rsplit(":", 1) if ":" in tok else (tok, "1")
        key = aliases.get(key.strip(), key.strip())
        count = int(count_s.strip())
        if count < 1 or key not in valid:
            raise ValueError(f"invalid action '{tok}'; supported keys: {sorted(valid)}")
        keys.extend([key] * count)
    if not keys:
        raise ValueError("empty action schedule")
    return keys


def load_action_bank(path: Path, mode: str) -> dict[str, Tensor]:
    raw = load_file(str(path), device="cpu")
    if mode == "fp":
        v = raw["V"].float()
        return {k[2:]: (t.float() @ v).contiguous() for k, t in raw.items() if k.startswith("Q.")}
    return {(k if k == "none" else k.replace("p", "+").replace("x", "|")): t.contiguous() for k, t in raw.items()}


def load_lora_dict(path: Path) -> dict[str, Tensor]:
    out = {}
    for name, val in load_file(str(path), device="cpu").items():
        m = _LORA_RE.fullmatch(name)
        if m is None:
            raise ValueError(f"unexpected LoRA tensor key: {name}")
        out[f"{m[1]}.lora_{m[2]}.default.weight"] = val
    if len(out) != 208:
        raise ValueError(f"expected 208 LoRA tensors, got {len(out)}")
    return out


def resolve_fl2va(base_model: Path) -> Path:
    root = base_model.expanduser().resolve()
    fl2va = root / "FL2VA" if (root / "FL2VA").is_dir() else root
    if not (fl2va / "video_vae" / "source" / "model.safetensors").is_file():
        raise FileNotFoundError(f"MiniMax-H3 FL2VA weights not found under {fl2va}")
    return fl2va


def prepare_image(path: Path) -> Image.Image:
    with Image.open(path) as src:
        img = src.convert("RGB")
    scale = max(WIDTH / img.width, HEIGHT / img.height)
    img = img.resize((math.ceil(img.width * scale), math.ceil(img.height * scale)), Image.Resampling.LANCZOS)
    left, top = (img.width - WIDTH) // 2, (img.height - HEIGHT) // 2
    return img.crop((left, top, left + WIDTH, top + HEIGHT))


def _qwen_encode(pipe, prefix_ids: Tensor, pixels: Tensor, grid: Tensor, row: Tensor) -> Tensor:
    n = int(prefix_ids.numel())
    ids = torch.cat((prefix_ids, torch.full((len(row),), 87, dtype=prefix_ids.dtype))).unsqueeze(0).to(pipe.device)

    def hook(module, args, output):
        return torch.cat((output[:, :n], row.to(output.device, output.dtype).unsqueeze(0)), dim=1)

    h = pipe.text_encoder.model.get_input_embeddings().register_forward_hook(hook)
    try:
        out = pipe.text_encoder(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            pixel_values=pixels.to(pipe.device, pipe.torch_dtype),
            image_grid_thw=grid.to(pipe.device, torch.long),
        )
    finally:
        h.remove()
    return out.to(pipe.device, pipe.torch_dtype)


@torch.no_grad()
def encode_conditions(fl2va: Path, image: Image.Image, bank: dict[str, Tensor], keys: list[str], mode: str, device: str) -> dict[str, Tensor]:
    from diffsynth.pipelines import minimax_h3_audio_video as av

    pipe = av.MiniMaxH3Pipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[
            av.ModelConfig(path=[str(p) for p in sorted((fl2va / "text_encoder").glob("model*.safetensors"))], skip_download=True),
            av.ModelConfig(path=str(fl2va / "video_vae" / "source" / "model.safetensors"), skip_download=True),
        ],
        processor_config=av.ModelConfig(path=str(fl2va / "processor"), skip_download=True),
        vram_limit=None,
    )
    pipe.text_encoder.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    pipe.video_vae.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)

    kf = av.MiniMaxH3Unit_KeyframeEncoder()
    cond: dict[str, Tensor] = {}
    if mode == "tp":
        pipe.scheduler.set_timesteps(1000, training=True)
        pipe.imgvid_cond_noise_aug = 0.999
        vid = av.MiniMaxH3Unit_InputVideoEmbedder().process(pipe, [image] * 124)["video_latents"]
        cond["anchor"] = kf.process(pipe, [image], [0], vid, "cpu", 2, HEIGHT, WIDTH)["keyframe_cond_anchor"].cpu().contiguous()
        cond["warmup"] = vid[:, :, :CHUNK_LATENTS].cpu().contiguous()
        del vid
    else:
        dummy = torch.zeros((1, 24, CHUNK_LATENTS, LATENT_H, LATENT_W), device=device, dtype=torch.bfloat16)
        cond["anchor"] = kf.process(pipe, [image], [0], dummy, "cpu", 2, HEIGHT, WIDTH)["keyframe_cond_anchor"].cpu().contiguous()
        del dummy

    pixels, grid, counts = av.image_token_counts(pipe.processor, [image])
    prefix_ids, head_tags = av.presentation_fl2va(pipe.tokenizer, "", counts)
    n = int(prefix_ids.numel())
    cond["head_tags"] = head_tags.cpu().long().contiguous()

    distinct = sorted(set(keys) | ({"none"} if mode == "tp" else set()))
    if mode == "tp":
        pipe.text_encoder.model.language_model.rotary_emb.float()
        cond["head"] = _qwen_encode(pipe, prefix_ids, pixels, grid, bank[distinct[0]])[:n].cpu().contiguous()
        pipe.text_encoder.model.language_model.rotary_emb.bfloat16()

    for k in distinct:
        hidden = _qwen_encode(pipe, prefix_ids, pixels, grid, bank[k])
        if "head" not in cond:
            cond["head"] = hidden[:n].cpu().contiguous()
        cond[f"suffix_{k}"] = hidden[n:].cpu().contiguous()

    del pipe, kf
    gc.collect()
    torch.cuda.empty_cache()
    return cond


@torch.no_grad()
def run_rollout(fl2va: Path, lora_path: Path, cond: dict[str, Tensor], keys: list[str], mode: str, seed: int, shift: float, steps: int, device: str) -> Tensor:
    from diffsynth.diffusion.training_module import DiffusionTrainingModule
    from diffsynth.models import minimax_h3_dit as dit_mod
    from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline, MiniMaxH3Unit_PackedSequenceBuilder, ModelConfig

    pipe = MiniMaxH3Pipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[ModelConfig(path=[str(p) for p in sorted((fl2va / "transformer").glob("model*.safetensors"))], skip_download=True)],
        processor_config=None,
        vram_limit=None,
    )
    DiffusionTrainingModule().switch_pipe_to_training_mode(
        pipe,
        trainable_models=None,
        lora_base_model="dit",
        lora_target_modules="qkv_proj,out_proj",
        lora_rank=32,
        lora_checkpoint=load_lora_dict(lora_path),
        task="sft:train",
    )
    pipe.dit.eval().requires_grad_(False)
    pipe.scheduler_audio.set_timesteps(1000, training=True)

    head = cond["head"].to(device, torch.bfloat16)
    anchor = cond["anchor"].to(device, torch.bfloat16)
    needed = set(keys) | ({"none"} if mode == "tp" else set())
    suffix = {k: cond[f"suffix_{k}"].to(device, torch.bfloat16) for k in needed}

    kv = CausalKVCache(pipe.dit, dit_mod, MiniMaxH3Unit_PackedSequenceBuilder(), head_len=len(head), window=3, sink=1, device=device)
    audio_seed = 43 if mode == "tp" else seed + 1
    audio = torch.randn((2, 32, AUDIO_T), dtype=torch.bfloat16, generator=torch.Generator("cpu").manual_seed(audio_seed)).to(device)
    kv.start(head, cond["head_tags"].to(device), anchor, audio, t_audio=0.0)

    blocks: list[Tensor] = []
    offset = 0
    if mode == "tp":
        warmup = cond["warmup"].clone()
        blocks.append(warmup)
        kv.seg(0, suffix["none"])
        kv.commit(0, warmup.to(device, torch.bfloat16))
        offset = 1

    sigmas = dmd_sigmas(shift, steps=steps)
    for idx, k in enumerate(keys):
        chunk = idx + offset
        t0 = time.monotonic()
        kv.seg(chunk, suffix[k])
        noise = torch.randn((1, 24, CHUNK_LATENTS, LATENT_H, LATENT_W), dtype=torch.bfloat16, generator=torch.Generator("cpu").manual_seed(seed + 2 * chunk)).to(device)
        x0 = dmd_sample_chunk(kv, chunk, noise, sigmas, torch.Generator("cpu").manual_seed(seed + 100000 + chunk))
        kv.commit(chunk, x0)
        torch.cuda.synchronize()
        blocks.append(x0.cpu())
        print(f"  chunk {idx + 1:02d}/{len(keys):02d} | {k:<6s} | {time.monotonic() - t0:.2f}s", flush=True)

    latents = torch.cat(blocks, dim=2)
    del kv, pipe, head, anchor, suffix, audio, blocks
    gc.collect()
    torch.cuda.empty_cache()
    return latents


@torch.no_grad()
def decode_video(fl2va: Path, latents: Tensor, output: Path, num_chunks: int, mode: str, device: str) -> None:
    from diffsynth.models.minimax_h3_video_vae import _VIDEO_LATENTS_MEAN, _VIDEO_LATENTS_STD
    from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline, ModelConfig

    pipe = MiniMaxH3Pipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[ModelConfig(path=str(fl2va / "video_vae" / "source" / "model.safetensors"), skip_download=True)],
        processor_config=None,
    )
    vae = pipe.video_vae.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    vae.tile_size = 256
    vae.tile_overlap_min = 64

    mean = torch.tensor(_VIDEO_LATENTS_MEAN, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
    std = torch.tensor(_VIDEO_LATENTS_STD, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
    z = latents.to(device)
    decoder = IncrementalTemporalDecoder(vae)
    frames = []

    for s in range(0, z.shape[2], CHUNK_LATENTS):
        raw = (z[:, :, s : s + CHUNK_LATENTS].float() * std + mean).to(torch.bfloat16)
        for part in decoder.push(raw):
            frames.extend(pipe.vae_output_to_video(vae.processor.revert_tensor(part.float()), min_value=0, max_value=1))
    for part in decoder.finish():
        frames.extend(pipe.vae_output_to_video(vae.processor.revert_tensor(part.float()), min_value=0, max_value=1))

    if mode == "tp":
        frames = frames[FRAMES_PER_CHUNK:]
    assert len(frames) == num_chunks * FRAMES_PER_CHUNK

    output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(output),
        fps=FPS,
        codec="libx264",
        quality=None,
        ffmpeg_log_level="error",
        output_params=["-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium", "-movflags", "+faststart"],
    )
    try:
        for img in frames:
            writer.append_data(np.asarray(img.convert("RGB")))
    finally:
        writer.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="SemWM 4-step streaming inference")
    ap.add_argument("--mode", choices=("fp", "tp"), required=True)
    ap.add_argument("--base-model", type=Path, required=True, help="Path to MiniMaxAI/MiniMax-H3 or its FL2VA directory")
    ap.add_argument("--lora", type=Path, required=True, help="Path to semwm_{fp,tp}_lora.safetensors")
    ap.add_argument("--action-bank", type=Path, required=True, help="Path to semwm_{fp,tp}_action_bank.safetensors")
    ap.add_argument("--image", type=Path, required=True, help="Initial image I0")
    ap.add_argument("--actions", type=str, required=True, help='Chunk schedule, e.g. "A:4,W+L:5,I:4,D:4,W:5"')
    ap.add_argument("--output", type=Path, required=True, help="Output MP4 path")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--video-shift", type=float, default=3.0)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    torch.cuda.set_device(args.device)

    fl2va = resolve_fl2va(args.base_model)
    keys = parse_actions(args.actions, args.mode)
    bank = load_action_bank(args.action_bank, args.mode)
    image = prepare_image(args.image)

    n_frames = len(keys) * FRAMES_PER_CHUNK
    print(f"[SemWM-{args.mode.upper()}] {len(keys)} chunks ({n_frames} frames, {n_frames / FPS:.1f}s @ {FPS} FPS)", flush=True)
    cond = encode_conditions(fl2va, image, bank, keys, args.mode, args.device)
    latents = run_rollout(fl2va, args.lora, cond, keys, args.mode, args.seed, args.video_shift, args.steps, args.device)
    decode_video(fl2va, latents, args.output, len(keys), args.mode, args.device)
    print(f"[SemWM-{args.mode.upper()}] Saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
