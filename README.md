<div align="center">

# SemWM: Data-Efficient Streaming World Models with Semantic Action Priors

<p>
  <a href="https://arxiv.org/abs/2612.10366"><img src="https://img.shields.io/badge/arXiv-2612.10366-b31b1b.svg" alt="arXiv"></a>
  <a href="https://liyuyao1216.github.io/SemWM/"><img src="https://img.shields.io/badge/Project-Page-2B6CB0.svg" alt="Project Page"></a>
  <a href="https://huggingface.co/liyuyao1216/SemWM"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-C87A3B.svg" alt="Hugging Face"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-22c55e.svg" alt="License"></a>
</p>

**Yuyao Li<sup>1,\*,‡</sup> · Ziyang Zhang<sup>2,\*,‡</sup> · Yubin Jing<sup>3,\*</sup> · Haofan Wang<sup>4</sup> · Yichen Gong<sup>4,†</sup>**  
<sup>1</sup>Tsinghua University &nbsp; <sup>2</sup>Peking University &nbsp; <sup>3</sup>Georgia Institute of Technology &nbsp; <sup>4</sup>Lovart AI  
<sub><sup>‡</sup>Equal contribution. &nbsp; <sup>\*</sup>Work done during an internship at Lovart AI. &nbsp; <sup>†</sup>Corresponding author.</sub>

**📄 [arXiv](https://arxiv.org/abs/2612.10366) &nbsp;|&nbsp; 🌐 [Project Page](https://liyuyao1216.github.io/SemWM/) &nbsp;|&nbsp; 🤗 [Hugging Face Models](https://huggingface.co/liyuyao1216/SemWM)**

<p align="center">
  <img src="docs/assets/teaser.png" width="98%" alt="SemWM Teaser">
</p>

</div>

---

## Overview

<p align="center">
  <img src="docs/assets/overview.png" width="96%" alt="SemWM Method Overview">
</p>

**SemWM** adapts the frozen [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) video diffusion model into four-step interactive streaming world models for first-person navigation (**SemWM-FP**) and third-person character and camera control (**SemWM-TP**). Interactive video demos and benchmark evaluations are available on the [Project Page](https://liyuyao1216.github.io/SemWM/).

---

## Models

Pretrained SemWM weights are hosted at [`liyuyao1216/SemWM`](https://huggingface.co/liyuyao1216/SemWM); download the frozen base model separately from [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3).

| Model | Perspective | Resolution | Download |
|---|---|---|---|
| **SemWM-FP** | First-Person Navigation | 720p (`1280×736`) | [🤗 Hugging Face](https://huggingface.co/liyuyao1216/SemWM/tree/main/SemWM-FP) |
| **SemWM-TP** | Third-Person Character & Camera Control | 720p (`1280×736`) | [🤗 Hugging Face](https://huggingface.co/liyuyao1216/SemWM/tree/main/SemWM-TP) |

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/liyuyao1216/SemWM.git
cd SemWM

# Ensure PyTorch >= 2.6 (torch, torchvision, torchaudio) matching your CUDA version is installed
pip install -r requirements.txt
pip install git+https://github.com/modelscope/DiffSynth-Studio.git@59e064d
```

### 2. Download Weights

```bash
huggingface-cli download MiniMaxAI/MiniMax-H3 "FL2VA/*" --local-dir ./weights/MiniMax-H3
huggingface-cli download liyuyao1216/SemWM --local-dir ./weights/SemWM
```

### 3. Inference

**First-Person (`SemWM-FP`)**:

```bash
python infer.py \
  --mode fp \
  --base-model ./weights/MiniMax-H3/FL2VA \
  --lora ./weights/SemWM/SemWM-FP/semwm_fp_lora.safetensors \
  --action-bank ./weights/SemWM/SemWM-FP/semwm_fp_action_bank.safetensors \
  --image examples/fp_scene.jpg \
  --actions "A:4,W+L:5,I:4,D:4,W:5" \
  --seed 42 \
  --output outputs/fp_demo.mp4
```

**Third-Person (`SemWM-TP`)**:

```bash
python infer.py \
  --mode tp \
  --base-model ./weights/MiniMax-H3/FL2VA \
  --lora ./weights/SemWM/SemWM-TP/semwm_tp_lora.safetensors \
  --action-bank ./weights/SemWM/SemWM-TP/semwm_tp_action_bank.safetensors \
  --image examples/tp_scene.jpg \
  --actions "W:5,W|J:5,I+L:4,W:4,none:4" \
  --seed 101 \
  --output outputs/tp_demo.mp4
```

`--actions` specifies comma-separated `<KEY>:<CHUNKS>` segments (`WASD` for movement, `IJKL` for camera view, `+` / `|` for composite controls, and `none` for idle).

---

## License & Acknowledgements

- **Code**: Released under the [Apache License 2.0](./LICENSE).
- **Base Model**: SemWM builds on [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3). We do not redistribute the base weights; users must download them from the official repository under the **MiniMax H3 Community License Agreement**.
- **Acknowledgements**: We thank the authors of [MiniMax-H3](https://github.com/MiniMax-AI/MiniMax-H3) and [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) for their open-source models and infrastructure.

---

## Citation

```bibtex
@article{li2026semwm,
  title   = {SemWM: Data-Efficient Streaming World Models with Semantic Action Priors},
  author  = {Li, Yuyao and Zhang, Ziyang and Jing, Yubin and Wang, Haofan and Gong, Yichen},
  journal = {arXiv preprint arXiv:2612.10366},
  year    = {2026}
}
```
