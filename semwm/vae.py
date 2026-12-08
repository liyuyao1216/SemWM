from __future__ import annotations

import torch
from torch import Tensor


class IncrementalTemporalDecoder:
    def __init__(self, vae) -> None:
        self._vae = vae
        self._latents: Tensor | None = None
        self._overlap: Tensor | None = None
        self._next_chunk = 0
        self._emitted_frames = 0

    def _decode_window(self, z: Tensor) -> Tensor:
        start = self._next_chunk * 5
        clip = self._vae.tiled_decode(z[:, :, start : start + 7]).to(z.device)
        primary = clip[:, :, 3:20]
        overlap = clip[:, :, 23:28]
        if self._overlap is not None:
            primary = self._vae.blend(self._overlap, primary, 5, dim=-3)
        self._overlap = overlap.clone()
        self._next_chunk += 1
        return primary.clone()

    @torch.no_grad()
    def push(self, part: Tensor) -> list[Tensor]:
        owned = part.detach().clone()
        self._latents = owned if self._latents is None else torch.cat([self._latents, owned], dim=2)
        out = []
        while self._next_chunk * 5 + 7 <= self._latents.shape[2]:
            primary = self._decode_window(self._latents)
            out.append(primary)
            self._emitted_frames += primary.shape[2]
        return out

    @torch.no_grad()
    def finish(self) -> list[Tensor]:
        assert self._latents is not None and self._latents.shape[2] >= 5
        z = self._latents
        pseudo_total = z.shape[2] + 3
        pad_tokens = (5 - pseudo_total % 5) % 5
        num_chunks = (pseudo_total + pad_tokens) // 5 - 1
        if pad_tokens:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)
        _, _, output_frames = self._vae._decode_temporal_output_frame_plan(z, num_chunks, pad_tokens)

        pending = []
        while self._next_chunk < num_chunks:
            pending.append(self._decode_window(z))
        if self._overlap is not None:
            pending.append(self._overlap)

        remaining = output_frames - self._emitted_frames
        out = []
        for part in pending:
            keep = min(part.shape[2], remaining)
            if keep:
                out.append(part[:, :, :keep].clone())
                remaining -= keep
        self._overlap = None
        self._latents = None
        return out
