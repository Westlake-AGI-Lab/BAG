<div align="center">

# BAG: Budget-Aware Gating for Diffusion Caching

**One gate · any budget · exact NFE**

[![arXiv](https://img.shields.io/badge/arXiv-2608.09231-b31b1b.svg)](https://arxiv.org/abs/2608.09231)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)

[Tong Zhao](https://tongzhao1030.github.io/)<sup>1,2,3</sup>, [Mingkun Lei](https://mingkunlei.github.io/en/)<sup>2</sup>, [Yucheng Han](https://tingxueronghua.github.io/)<sup>3</sup>, [Chi Zhang](https://icoz69.github.io/)<sup>2,📧</sup>

<sup>1</sup>Zhejiang University&emsp;<sup>2</sup>AGI Lab, Westlake University&emsp;<sup>3</sup>StepFun

📧 Corresponding author

</div>

![teaser](assets/teaser.jpg)

<div align="center">
<i>Qwen-Image-2512 accelerated by a single BAG gate — the number on each image is its speedup (2.5× → 5.0×).</i>
</div>

## 📰 News

- **2026-12** 🚀 We released the full code and pretrained gates for FLUX.1-dev, Wan2.1, and Qwen-Image-2512.
- **2026-08** 🖼️ Added Qwen-Image-2512 results.
- **2026-08** 📄 Paper released on [arXiv](https://arxiv.org/abs/2608.09231).

## 🔍 What is BAG?

Diffusion caching skips denoising steps by reusing cached features — but online heuristics ignore the compute budget, and static schedules ignore the trajectory dynamics. **BAG** distills offline-searched schedules into a gate of **under 1K parameters** that reads the remaining budget and the realized trajectory at every step, then decides compute-or-reuse on the fly:

- 🎯 **Budget-exact** — realized NFE equals the requested budget
- 🔁 **One gate, any budget** — a single checkpoint covers all evaluated budgets, resolutions, and step counts
- 📊 **Strong results** — outperforms strong static and online caching baselines at matched compute, on FLUX.1-dev, Wan2.1, and Qwen-Image-2512

![overview](assets/overview.jpg)

## 🎞️ One checkpoint across the budget range

Columns run from NFE 24 down to 10 on FLUX.1-dev; leftmost is the same-seed 50-step output. Per case, **top: naive step reduction, bottom: BAG** at the same NFE — step reduction settles on a different image as steps shrink, while the single gate stays close to the full-compute output across the whole range.

![sweep-pow](assets/sweep_pow.jpg)
![sweep-boat](assets/sweep_boat.jpg)

## 🛠️ Installation

```bash
pip install -r requirements.txt
# Optional (for Wan2.1 backbone):
git clone https://github.com/Wan-Video/Wan2.1 && pip install -e Wan2.1
```

**Model weights:** [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) loads directly from Hugging Face Hub (or pass `--set model_path=...`). For [Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) and [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) (requires the official [Wan2.1](https://github.com/Wan-Video/Wan2.1) repo), download locally to match the default configs:

```bash
hf download Qwen/Qwen-Image-2512 --local-dir models/Qwen-Image-2512
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir models/Wan2.1-T2V-1.3B
```

> On ≥64G GPUs (A100/H100), Qwen-Image stays resident on GPU; on 48G GPUs it automatically offloads the text encoder around prompt encoding (`--set cpu_offload=true|false`).

## 🚀 Quickstart

Pretrained gates ship in `checkpoints/` (`bag_flux.pt`, `bag_wan.pt`, `bag_qwen.pt`):

```bash
# FLUX.1-dev (budget 13 / 50 steps, ~3.8×)
python inference/generate.py --config configs/flux/inference.yaml \
    --prompt "a corgi wearing a red bowtie" --budget 13

# Wan2.1-T2V-1.3B (budget 19 / 50 steps, ~2.6×)
python inference/generate.py --config configs/wan/inference.yaml \
    --prompt "a cat walking on grass" --budget 19

# Qwen-Image-2512 (budget 15 / 50 steps, ~3.3×)
python inference/generate.py --config configs/qwen/inference.yaml \
    --prompt "a corgi wearing a red bowtie" --budget 15

# Transfer the same gate to other step counts (no retraining)
python inference/generate.py --config configs/flux/inference.yaml \
    --prompt "a corgi wearing a red bowtie" --budget 12 --set steps=25
```

## 🔬 Full Pipeline

All configs live in `configs/{flux,wan,qwen}/{search,train,inference}.yaml` and support CLI overrides via `--set key.sub=value`.

```bash
# 1. Offline schedule search (multi-GPU, resumable)
GPUS="0 1 2 3 4 5 6 7" scripts/search_flux.sh
GPUS="0 1 2 3"         scripts/search_wan.sh
GPUS="0 1 2 3 4 5 6 7" scripts/search_qwen.sh

# 2. Gate distillation (~1 min on a single GPU; pass --set checkpoint=... to avoid overwriting checkpoints/)
python train/train_gate.py --config configs/flux/train.yaml

# 3. Batch inference + evaluation (generate references on the same GPU model)
GPUS="0 1 2 3 4 5 6 7" B=50 scripts/generate_flux.sh
GPUS="0 1 2 3 4 5 6 7" B=13 scripts/generate_flux.sh
python inference/evaluate.py --config configs/flux/inference.yaml \
    --results outputs/flux_drawbench/b13 --references outputs/flux_drawbench/b50
```

Quick smoke test (1 GPU):

```bash
GPUS="0" scripts/search_flux.sh --set max_prompts=1 --set 'budgets=[7,9]' \
    --set search.sa.iters=15 --set search.refine.cap=60
```

## 📁 Structure

```text
src/          6-dim state & budget-exact controller, gate MLP, metrics, backbone patches
search/       Stage 1 — offline matched-NFE schedule search
train/        Stage 2 — gate distillation (train_gate.py)
inference/    Stage 3 — budget-exact generation & evaluation (generate.py, evaluate.py)
configs/      YAML configs per backbone and stage (flux / wan / qwen)
scripts/      Multi-GPU shard launchers
data/         Calibration and evaluation prompt lists
checkpoints/  Pretrained gates (bag_flux.pt, bag_wan.pt, bag_qwen.pt)
```

## ✅ TODO

- [x] Inference code + trained gates (FLUX.1-dev / Wan2.1 / Qwen-Image-2512)
- [x] Offline search + gate training code (the full pipeline)

## 📖 Citation

```bibtex
@article{zhao2026bag,
  title={BAG: Budget-Aware Gating for Diffusion Caching},
  author={Zhao, Tong and Lei, Mingkun and Han, Yucheng and Zhang, Chi},
  journal={arXiv preprint arXiv:2608.09231},
  year={2026}
}
```

## 📄 License

Apache 2.0 (see [LICENSE](LICENSE)). FLUX.1-dev, Qwen-Image, and Wan2.1 weights are governed by their respective licenses.
