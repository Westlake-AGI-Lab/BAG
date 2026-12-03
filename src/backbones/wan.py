"""Wan2.1-T2V backbone (native `wan` package) with the BAG forward patch.

Wan runs classifier-free guidance as two consecutive forwards per sampler step
(conditional first, then unconditional). The two branches share one decision —
made by the CacheController on the conditional branch from its post-patch-
embedding token tensor — and keep separate residual buffers. On a reused step
only the transformer blocks are skipped; head/unpatchify always run, and the
UniPC scheduler is untouched.

Also hosts the SeaCache probe used by the search's `sea` start: it runs SeaCache
at a list of thresholds once per prompt and returns the realized schedules
(plus their videos, which the driver scores as the per-prompt SeaCache
reference).
"""
import math
import os
import time

import torch
from wan.modules.model import sinusoidal_embedding_1d  # this module only loads when backbone=wan

from ..third_party.seacache import apply_sea_with_scheduler, rel_l1


def _embed(self, x, t, context, seq_len):
    """Shared prelude of the Wan DiT forward: patchify + time/text embeddings."""
    device = self.patch_embedding.weight.device
    if self.freqs.device != device:
        self.freqs = self.freqs.to(device)
    x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
    grid_sizes = torch.stack([torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
    x = [u.flatten(2).transpose(1, 2) for u in x]
    seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
    x = torch.cat([torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1)
                   for u in x])
    with torch.amp.autocast("cuda", dtype=torch.float32):
        e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t).float())
        e0 = self.time_projection(e).unflatten(1, (6, self.dim))
    context = self.text_embedding(torch.stack([
        torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))]) for u in context]))
    kwargs = dict(e=e0, seq_lens=seq_lens, grid_sizes=grid_sizes, freqs=self.freqs,
                  context=context, context_lens=None)
    return x, e, grid_sizes, kwargs


def _bag_wan_forward(self, x, t, context, seq_len, clip_fea=None, y=None):
    ctl = self._bag
    x, e, grid_sizes, kwargs = _embed(self, x, t, context, seq_len)
    step = self.cnt // 2
    even = self.cnt % 2 == 0
    if self.cnt == 0:
        torch.cuda.synchronize()
        self._bag_t0 = time.time()
    if even:  # the conditional branch decides; both branches share the decision
        should = ctl.decide(x, step, have_cache=self.previous_residual_even is not None)
    else:
        should = ctl.realized[step]
    if should:
        ori = x.clone()
        for block in self.blocks:
            x = block(x, **kwargs)
        if even:
            self.previous_residual_even = x - ori
        else:
            self.previous_residual_odd = x - ori
    else:
        x += self.previous_residual_even if even else self.previous_residual_odd
    x = self.head(x, e)
    x = self.unpatchify(x, grid_sizes)
    self.cnt += 1
    if self.cnt >= self.num_steps:
        self.cnt = 0
        torch.cuda.synchronize()
        ctl.denoise_s = time.time() - self._bag_t0
    return [u.float() for u in x]


# --------------------------------------------------------------- SeaCache probe
def _sea_forward(self, x, t, context, seq_len, clip_fea=None, y=None):
    """SeaCache (Wiener-filtered modulated-input criterion) on Wan — probe only."""
    x, e, grid_sizes, kwargs = _embed(self, x, t, context, seq_len)
    e_ = (self.blocks[0].modulation + kwargs["e"]).chunk(6, dim=1)
    mi = self.blocks[0].norm1(x).float() * (1 + e_[1]) + e_[0]
    even = self.cnt % 2 == 0
    prev = self.previous_e0_even if even else self.previous_e0_odd
    if self.cnt < self.ret_steps or self.cnt >= self.cutoff_steps:
        should, acc = True, 0.0
    else:
        mi2 = mi.reshape(mi.shape[0], grid_sizes[0, 0], grid_sizes[0, 1], grid_sizes[0, 2],
                         mi.shape[-1])
        mi2 = apply_sea_with_scheduler(mi2, self.scheduler, self.cnt // 2, dims=(-2, -3, -4),
                                       mode="flow", power_exp=3.0, norm_mode="mean")
        mi = mi2.reshape(mi2.shape[0], -1, mi2.shape[-1])
        acc = (self.acc_even if even else self.acc_odd) + rel_l1(mi, prev)
        should = acc >= self.seacache_thresh
        if should:
            acc = 0.0
    if even:
        self.previous_e0_even, self.acc_even = mi.clone(), acc
    else:
        self.previous_e0_odd, self.acc_odd = mi.clone(), acc
    if should:
        ori = x.clone()
        for block in self.blocks:
            x = block(x, **kwargs)
        if even:
            self.previous_residual_even = x - ori
            self.ncomp_even += 1
        else:
            self.previous_residual_odd = x - ori
            self.ncomp_odd += 1
    else:
        x = x + (self.previous_residual_even if even else self.previous_residual_odd)
    x = self.head(x, e)
    x = self.unpatchify(x, grid_sizes)
    self.cnt += 1
    if self.cnt >= self.num_steps:
        self.cnt = 0
    return [u.float() for u in x]


class WanBackbone:
    output_ext = "pt"  # references/results as fp16 tensors; mp4 saved alongside for viewing

    def __init__(self, cfg, device="cuda"):
        import wan
        from wan.configs import WAN_CONFIGS, SIZE_CONFIGS
        self.cfg = cfg
        self.device = device
        self.size = SIZE_CONFIGS[cfg.get("size", "832*480")]
        self.frames = int(cfg.get("num_frames", 65))
        self.shift = float(cfg.get("sample_shift", 5.0))
        self.guidance = float(cfg.get("guidance", 5.0))
        dev_id = torch.device(device).index or 0
        self.pipe = wan.WanT2V(config=WAN_CONFIGS[cfg.get("model_variant", "t2v-1.3B")],
                               checkpoint_dir=cfg["model_path"], device_id=dev_id, rank=0,
                               t5_fsdp=False, dit_fsdp=False, use_usp=False, t5_cpu=False)
        M = self.pipe.model.__class__
        M.forward = _bag_wan_forward
        m = self.pipe.model
        m._bag, m.cnt, m.num_steps = None, 0, int(cfg["steps"]) * 2
        m.previous_residual_even = m.previous_residual_odd = None
        self.pipe.model.to(device)

    def encode(self, prompt):
        self.pipe.text_encoder.model.to(self.device)
        ctx = self.pipe.text_encoder([prompt], torch.device(self.device))
        ctxn = self.pipe.text_encoder([self.pipe.sample_neg_prompt], torch.device(self.device))
        self.pipe.text_encoder.model.cpu()
        torch.cuda.empty_cache()
        return {"ctx": ctx, "ctxn": ctxn}

    def _denoise(self, cond, seed, steps):
        from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
        pipe = self.pipe
        ts = (pipe.vae.model.z_dim, (self.frames - 1) // pipe.vae_stride[0] + 1,
              self.size[1] // pipe.vae_stride[1], self.size[0] // pipe.vae_stride[2])
        seq_len = math.ceil((ts[2] * ts[3]) / (pipe.patch_size[1] * pipe.patch_size[2]) * ts[1])
        g = torch.Generator(device=self.device)
        g.manual_seed(seed)
        noise = torch.randn(*ts, dtype=torch.float32, device=self.device, generator=g)
        pipe.model.cnt = 0
        pipe.model.num_steps = steps * 2
        with torch.amp.autocast("cuda", dtype=pipe.param_dtype), torch.no_grad():
            sch = FlowUniPCMultistepScheduler(num_train_timesteps=pipe.num_train_timesteps,
                                              shift=1, use_dynamic_shifting=False)
            sch.set_timesteps(steps, device=self.device, shift=self.shift)
            pipe.model.scheduler = sch
            latents = [noise]
            for t in sch.timesteps:
                timestep = torch.stack([t])
                nc = pipe.model(latents, t=timestep, context=cond["ctx"], seq_len=seq_len)[0]
                nu = pipe.model(latents, t=timestep, context=cond["ctxn"], seq_len=seq_len)[0]
                noise_pred = nu + self.guidance * (nc - nu)
                latents = [sch.step(noise_pred.unsqueeze(0), t, latents[0].unsqueeze(0),
                                    return_dict=False, generator=g)[0].squeeze(0)]
            video = pipe.vae.decode(latents)[0]  # (C, F, H, W) in [-1, 1]
        return video.cpu()

    def rollout(self, cond, controller, seed, steps=None):
        m = self.pipe.model
        m._bag = controller
        m.previous_residual_even = m.previous_residual_odd = None
        return self._denoise(cond, seed, steps or controller.T)

    def seacache_probe(self, cond, seed, thresholds, steps=None):
        """Run SeaCache at each threshold; returns [{thresh, steps, steps_equiv, video}]."""
        steps = steps or int(self.cfg["steps"])
        cls = self.pipe.model.__class__
        computed = []

        def spy(model_self, x, t, context, seq_len, clip_fea=None, y=None):
            before = model_self.ncomp_even
            r = _sea_forward(model_self, x, t, context, seq_len, clip_fea, y)
            if model_self.cnt % 2 == 1 and model_self.ncomp_even > before:
                computed.append((model_self.cnt - 1) // 2)
            return r

        out = []
        try:
            cls.forward = spy
            for th in thresholds:
                computed.clear()
                m = self.pipe.model
                m.seacache_thresh = th
                m.ret_steps, m.cutoff_steps = 1 * 2, steps * 2 - 2
                m.previous_e0_even = m.previous_e0_odd = None
                m.previous_residual_even = m.previous_residual_odd = None
                m.acc_even = m.acc_odd = 0.0
                m.ncomp_even = m.ncomp_odd = 0
                video = self._denoise(cond, seed, steps)
                out.append({"thresh": th, "steps": sorted(computed),
                            "steps_equiv": (m.ncomp_even + m.ncomp_odd) / 2.0,
                            "video": video})
        finally:
            cls.forward = _bag_wan_forward
        return out

    def save_output(self, out, path):
        save_tensor = bool(self.cfg.get("save_tensor", True))
        save_preview = bool(self.cfg.get("save_preview", True))
        if save_tensor and not path.endswith(".mp4"):
            torch.save(out.half(), path)
        if save_preview:
            try:  # mp4 preview alongside the tensor
                from wan.utils.utils import cache_video
                cache_video(tensor=out[None], save_file=os.path.splitext(path)[0] + ".mp4",
                            fps=16, nrow=1, normalize=True, value_range=(-1, 1))
            except Exception:
                pass

    def load_output(self, path):
        return torch.load(path, map_location="cpu", weights_only=True).float()
