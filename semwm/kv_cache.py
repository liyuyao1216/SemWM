from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

CHUNK_LATENTS = 5
ANCHOR_T = 0.999
NATIVE_HORIZON = 37


def dmd_sigmas(shift: float = 3.0, steps: int = 4) -> list[float]:
    out = []
    for i in range(steps):
        u = 1.0 - i / float(steps)
        out.append(float((shift * u) / (1.0 + (shift - 1.0) * u)))
    return out


def _window_start(chunk: int, window: int) -> int:
    return max(0, chunk - window + 1)


def _sink_indices(chunk: int, window: int, sink: int) -> list[int]:
    return list(range(min(sink, _window_start(chunk, window))))


def visible_history(chunk: int, window: int = 3, sink: int = 1) -> list[int]:
    return _sink_indices(chunk, window, sink) + list(range(_window_start(chunk, window), chunk))


def _local_chunk(m: int, chunk: int, window: int, sink: int) -> int:
    sinks = _sink_indices(chunk, window, sink)
    if m in sinks:
        return sinks.index(m)
    return len(sinks) + m - _window_start(chunk, window)


def _seg_mask(nq_per_lat: int, seg_len: int, n_before: int, n_after: int) -> Tensor:
    total_seg = CHUNK_LATENTS * seg_len
    mask = torch.ones(CHUNK_LATENTS * nq_per_lat, n_before + total_seg + n_after, dtype=torch.bool)
    mask[:, n_before : n_before + total_seg] = False
    for j in range(CHUNK_LATENTS):
        q0, k0 = j * nq_per_lat, n_before + j * seg_len
        mask[q0 : q0 + nq_per_lat, k0 : k0 + seg_len] = True
    return mask


def _attend(dit_mod, q: Tensor, k: Tensor, v: Tensor, qf: Tensor, kf: Tensor, mask: Tensor | None, scale: float | None) -> Tensor:
    qr = dit_mod._apply_rope(q, qf).transpose(0, 1).unsqueeze(0)
    kr = dit_mod._apply_rope(k, kf).transpose(0, 1).unsqueeze(0)
    vr = v.transpose(0, 1).unsqueeze(0)
    out = F.scaled_dot_product_attention(qr, kr, vr, attn_mask=None if mask is None else mask[None, None], scale=scale)
    return out.squeeze(0).transpose(0, 1)


class _WindowPositions:
    def __init__(self, builder, head_len: int, window: int, sink: int, audio_t: int, latent_h: int, latent_w: int) -> None:
        self.head_len = head_len
        self.window = window
        self.sink = sink
        self.audio_t = audio_t
        self.grid = builder._video_t_grid(max(NATIVE_HORIZON, CHUNK_LATENTS * (window + sink)), 0.0)
        self.origin = head_len + float(builder._video_t_grid(NATIVE_HORIZON, 0.0)[-1]) + 1.0
        frame, w_grid = builder._frame_grid(latent_h, latent_w, math.sqrt(latent_h * latent_w))
        self.frame = frame
        self.frame_rows = int(frame.shape[0])
        self.audio_w = builder._audio_w_axis(w_grid, audio_t, 2 * audio_t)

    def head(self) -> Tensor:
        p = torch.zeros(self.head_len, 3, dtype=torch.float64)
        p[:, 0] = torch.arange(self.head_len, dtype=torch.float64)
        return p

    def seg(self, chunk: int, seg_len: int) -> Tensor:
        base = CHUNK_LATENTS * _local_chunk(chunk, chunk, self.window, self.sink)
        p = torch.zeros(CHUNK_LATENTS * seg_len, 3, dtype=torch.float64)
        for j in range(CHUNK_LATENTS):
            p[j * seg_len : (j + 1) * seg_len, 0] = self.head_len + float(self.grid[base + j])
        return p

    def anchor(self) -> Tensor:
        p = torch.empty(self.frame_rows, 3, dtype=torch.float64)
        p[:, 0] = self.origin
        p[:, 1:] = self.frame
        return p

    def audio(self) -> Tensor:
        p = torch.zeros(2 * self.audio_t, 3, dtype=torch.float64)
        p[:, 0] = (self.origin + torch.arange(self.audio_t, dtype=torch.float64)).repeat(2)
        p[:, 2] = self.audio_w
        return p

    def video_in(self, m: int, chunk: int) -> Tensor:
        local = _local_chunk(m, chunk, self.window, self.sink)
        p = torch.empty(CHUNK_LATENTS, self.frame_rows, 3, dtype=torch.float64)
        for j in range(CHUNK_LATENTS):
            p[j, :, 0] = self.origin + float(self.grid[CHUNK_LATENTS * local + j])
        p[:, :, 1:] = self.frame[None]
        return p.reshape(-1, 3)


class CausalKVCache:
    def __init__(
        self,
        dit,
        dit_mod,
        builder,
        *,
        head_len: int,
        window: int = 3,
        sink: int = 1,
        audio_t: int = 85,
        latent_h: int = 46,
        latent_w: int = 80,
        device: str = "cuda:0",
    ) -> None:
        self.dit = dit
        self.nd = dit_mod
        self.device = device
        self.window = window
        self.sink = sink
        self.latent_h = latent_h
        self.latent_w = latent_w
        self.pos = _WindowPositions(builder, head_len, window, sink, audio_t, latent_h, latent_w)
        self.rope = dit_mod.MiniMaxH3Rope(int(dit.rope.inv_freq_len))
        self.frame_rows = self.pos.frame_rows
        self.reset()

    def reset(self) -> None:
        self.prefix: dict | None = None
        self.segs: dict[int, dict[float, dict]] = {}
        self.sentences: dict[int, Tensor] = {}
        self.clean: dict[int, dict[str, list[Tensor | None]]] = {}

    def _freqs(self, pos: Tensor) -> Tensor:
        return self.rope(pos[None].to(self.device)).to(self.device)

    def _refine(self, segments: Sequence[Tensor]) -> Tensor:
        x = torch.cat(list(segments)).to(self.device)
        bounds = [0]
        for s in segments:
            bounds.append(bounds[-1] + int(s.shape[0]))
        cu = torch.tensor(bounds, dtype=torch.int32, device=self.device)
        return self.dit.token_refiner(self.dit.condition_proj(x), cu_seqlens=cu, max_seqlen=int(x.shape[0]))

    def _run_blocks(self, hidden: Tensor, times: Tensor, tags: Tensor, attend_fn):
        uniq, inv = torch.unique(times.to(self.device), sorted=True, return_inverse=True)
        dtype = next(self.dit.parameters()).dtype
        t_emb = self.dit.time_embedder(uniq, dtype=dtype)
        cidx = inv * self.nd.MINIMAX_H3_ADALN_MODALITY_NUM + tags.to(self.device).clamp(min=0)

        for layer, block in enumerate(self.dit.blocks):
            mod = block.adaln_proj(t_emb)
            h = self.nd._modulate_scale_shift(block.norm1(hidden), mod[0], mod[1], cidx)
            attn = block.attn
            qkv = attn.qkv_proj(h).view(h.shape[0], attn.num_heads, 3, attn.head_dim)
            q, k, v = attn.q_norm(qkv[:, :, 0, :]), attn.k_norm(qkv[:, :, 1, :]), qkv[:, :, 2, :]
            out = attend_fn(layer, q, k, v, attn.softmax_scale)
            proj = attn.out_proj(out.reshape(out.shape[0], attn.num_heads * attn.head_dim))
            hidden = self.nd._modulate_gate(hidden, mod[2], proj, cidx)
            h2 = self.nd._modulate_scale_shift(block.norm2(hidden), mod[3], mod[4], cidx)
            hidden = self.nd._modulate_gate(hidden, mod[5], block.mlp(h2), cidx)
        return hidden, t_emb

    @torch.no_grad()
    def start(self, head: Tensor, head_tags: Tensor, anchor: Tensor, audio_latents: Tensor, t_audio: float = 0.0) -> None:
        self.reset()
        dtype = next(self.dit.parameters()).dtype
        text = self._refine([head]).to(dtype)
        vid_anchor = self.dit.video_patch_proj(anchor.to(self.device, dtype))
        aud = self.dit.audio_patch_proj(self.nd.pack_audio(audio_latents.to(self.device, dtype)))
        hidden = torch.cat([text, vid_anchor, aud])

        hl, fr, a2 = self.pos.head_len, self.frame_rows, 2 * self.pos.audio_t
        times = torch.cat([torch.ones(hl), torch.full((fr,), ANCHOR_T), torch.full((a2,), float(t_audio))])
        tags = torch.cat([head_tags.long().cpu(), torch.zeros(fr, dtype=torch.long), torch.full((a2,), 2, dtype=torch.long)])
        ppos = torch.cat([self.pos.head(), self.pos.anchor(), self.pos.audio()])
        freqs = self._freqs(ppos)
        n_cond = hl + fr
        ks, vs = [], []

        def attend_fn(layer, q, k, v, scale):
            ks.append(k.contiguous())
            vs.append(v.contiguous())
            c_out = _attend(self.nd, q[:n_cond], k[:n_cond], v[:n_cond], freqs[:n_cond], freqs[:n_cond], None, scale)
            a_out = _attend(self.nd, q[n_cond:], k, v, freqs[n_cond:], freqs, None, scale)
            return torch.cat([c_out, a_out])

        self._run_blocks(hidden, times, tags, attend_fn)
        self.prefix = {"k": ks, "v": vs, "pos": ppos}

    def _compute_seg(self, chunk: int, sentence: Tensor, t: float) -> dict:
        assert self.prefix is not None
        dtype = next(self.dit.parameters()).dtype
        seg_len = int(sentence.shape[0])
        hidden = self._refine([sentence] * CHUNK_LATENTS).to(dtype)
        times = torch.full((CHUNK_LATENTS * seg_len,), float(t))
        tags = torch.ones(CHUNK_LATENTS * seg_len, dtype=torch.long)
        spos = self.pos.seg(chunk, seg_len)
        qf = self._freqs(spos)
        kf = self._freqs(torch.cat([self.prefix["pos"], spos]))
        mask = _seg_mask(seg_len, seg_len, len(self.prefix["pos"]), 0).to(self.device)
        ks, vs = [], []

        def attend_fn(layer, q, k, v, scale):
            ks.append(k.contiguous())
            vs.append(v.contiguous())
            return _attend(
                self.nd, q, torch.cat([self.prefix["k"][layer], k]), torch.cat([self.prefix["v"][layer], v]), qf, kf, mask, scale
            )

        self._run_blocks(hidden, times, tags, attend_fn)
        return {"k": ks, "v": vs, "pos": spos, "length": seg_len}

    @torch.no_grad()
    def seg(self, chunk: int, sentence: Tensor) -> None:
        self.sentences = {chunk: sentence}
        self.segs = {chunk: {1.0: self._compute_seg(chunk, sentence, 1.0)}}

    def _get_seg(self, chunk: int, t: float) -> dict:
        per = self.segs[chunk]
        if t not in per:
            for old_t in [k for k in per if k != 1.0]:
                del per[old_t]
            per[t] = self._compute_seg(chunk, self.sentences[chunk], t)
        return per[t]

    def _video_pass(self, chunk: int, x: Tensor, t_model: float, store: bool) -> Tensor | None:
        assert self.prefix is not None
        hist = visible_history(chunk, self.window, self.sink)
        dtype = next(self.dit.parameters()).dtype
        hidden = self.dit.video_patch_proj(self.nd.patchify_video(x.to(self.device, dtype)))
        n_rows = hidden.shape[0]
        times = torch.full((n_rows,), float(t_model))
        tags = torch.zeros(n_rows, dtype=torch.long)

        sg = self._get_seg(chunk, 1.0 if store else float(t_model))
        qpos = self.pos.video_in(chunk, chunk)
        kpos = torch.cat([self.prefix["pos"], sg["pos"]] + [self.pos.video_in(m, chunk) for m in hist] + [qpos])
        qf, kf = self._freqs(qpos), self._freqs(kpos)
        mask = _seg_mask(self.frame_rows, sg["length"], len(self.prefix["pos"]), n_rows * (len(hist) + 1)).to(self.device)
        ks, vs = [], []

        def attend_fn(layer, q, k, v, scale):
            if store:
                ks.append(k.contiguous())
                vs.append(v.contiguous())
            keys = torch.cat([self.prefix["k"][layer], sg["k"][layer]] + [self.clean[m]["k"][layer] for m in hist] + [k])
            vals = torch.cat([self.prefix["v"][layer], sg["v"][layer]] + [self.clean[m]["v"][layer] for m in hist] + [v])
            if store:
                for m in hist:
                    if self.sink <= m <= chunk - self.window + 1:
                        self.clean[m]["k"][layer] = None
                        self.clean[m]["v"][layer] = None
            return _attend(self.nd, q, keys, vals, qf, kf, mask, scale)

        hidden, t_emb = self._run_blocks(hidden, times, tags, attend_fn)
        if store:
            self.clean[chunk] = {"k": ks, "v": vs}
            for m in [m for m in list(self.clean) if self.sink <= m <= chunk - self.window + 1]:
                del self.clean[m]
            return None

        fl = self.dit.final_layer
        shift, scale = fl.adaln_proj(t_emb)
        zeros = torch.zeros(hidden.shape[0], dtype=torch.long, device=self.device)
        rows = fl.video_out(self.nd._modulate_scale_shift(fl.norm(hidden), shift, scale, zeros))
        return -self.nd.unpatchify_video(rows, x.shape[2], self.latent_h, self.latent_w)

    @torch.no_grad()
    def velocity(self, chunk: int, cur: Tensor, t_model: float) -> Tensor:
        out = self._video_pass(chunk, cur, t_model, store=False)
        assert out is not None
        return out

    @torch.no_grad()
    def commit(self, chunk: int, x0: Tensor) -> None:
        self._video_pass(chunk, x0, 1.0, store=True)


@torch.no_grad()
def dmd_sample_chunk(kv: CausalKVCache, chunk: int, noise: Tensor, sigmas: Sequence[float], generator: torch.Generator) -> Tensor:
    cur = noise.clone()
    x0 = cur.float()
    for i, s in enumerate(sigmas):
        v = kv.velocity(chunk, cur, 1.0 - float(s))
        x0 = cur.float() - float(s) * v.float()
        if i + 1 < len(sigmas):
            eps = torch.randn(cur.shape, generator=generator).to(cur.device, torch.float32)
            cur = ((1.0 - sigmas[i + 1]) * x0 + sigmas[i + 1] * eps).to(noise.dtype)
    return x0.to(noise.dtype)
