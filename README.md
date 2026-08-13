<div align="center">

# BAG: Budget-Aware Gating for Diffusion Caching

**One gate · any budget · exact NFE**

[![arXiv](https://img.shields.io/badge/arXiv-2608.09231-b31b1b.svg)](https://arxiv.org/abs/2608.09231)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)

[Tong Zhao](https://tongzhao1030.github.io/)<sup>1,2</sup>, [Mingkun Lei](https://mingkunlei.github.io/en/)<sup>2</sup>, [Yucheng Han](https://tingxueronghua.github.io/)<sup>3</sup>, [Chi Zhang](https://icoz69.github.io/)<sup>2,📧</sup>

<sup>1</sup>Zhejiang University&emsp;<sup>2</sup>AGI Lab, Westlake University&emsp;<sup>3</sup>StepFun

📧 Corresponding author

</div>

![teaser](assets/teaser.jpg)

<div align="center">
<i>Qwen-Image-2512 accelerated by a single BAG gate — the number on each image is its speedup (2.5× → 5.0×).</i>
</div>

## 📰 News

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

## ✅ TODO

- [ ] Inference code + trained gates (FLUX.1-dev / Wan2.1 / Qwen-Image-2512)
- [ ] Offline search + gate training code (the full pipeline)

## 📖 Citation

```bibtex
@article{zhao2026bag,
  title={BAG: Budget-Aware Gating for Diffusion Caching},
  author={Zhao, Tong and Lei, Mingkun and Han, Yucheng and Zhang, Chi},
  journal={arXiv preprint arXiv:2608.09231},
  year={2026}
}
```
