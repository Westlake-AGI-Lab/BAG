"""Qwen-Image backbone (diffusers QwenImagePipeline) with the BAG forward patch.

Architecture-wise a FLUX-style MMDiT (packed 64-channel latents through `img_in`,
60 joint blocks, whole-block-stack residual cache); guidance-wise Wan-style true
CFG: each sampler step runs two sequential forwards (conditional first, then
unconditional). The two branches share one decision — made by the
CacheController on the conditional branch from the packed latent tokens before
`img_in` — and keep separate residual buffers.

On >=64G GPUs the whole pipeline (20B transformer, 7B text encoder, VAE) stays
resident on GPU; on smaller cards (e.g. 48G) `text_encoder` and `transformer`
swap automatically around `encode()` (override via `cpu_offload: true/false`).
"""
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from diffusers import QwenImagePipeline
from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformer2DModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.utils import USE_PEFT_BACKEND, scale_lora_layers, unscale_lora_layers

from ..third_party.seacache import apply_sea_with_scheduler, rel_l1


def _bag_qwen_forward(self, hidden_states, encoder_hidden_states=None,
                      encoder_hidden_states_mask=None, timestep=None,
                      img_shapes: Optional[List[Tuple[int, int, int]]] = None,
                      txt_seq_lens: Optional[List[int]] = None, guidance=None,
                      attention_kwargs: Optional[Dict[str, Any]] = None,
                      controlnet_block_samples=None,
                      return_dict: bool = True) -> Union[torch.Tensor, Transformer2DModelOutput]:
    ctl = self._bag
    if USE_PEFT_BACKEND:
        scale_lora_layers(self, 1.0)
    x_in = hidden_states
    he = self.img_in(hidden_states)
    timestep = timestep.to(he.dtype)
    ehs = self.txt_norm(encoder_hidden_states)
    ehs = self.txt_in(ehs)
    if guidance is not None:
        guidance = guidance.to(he.dtype) * 1000
    temb = (self.time_text_embed(timestep, he) if guidance is None
            else self.time_text_embed(timestep, guidance, he))
    rotary = self.pos_embed(img_shapes, txt_seq_lens, device=he.device)

    if self._bag_cfg_pair:  # true CFG: cond decides, uncond follows
        step = self._bag_cnt // 2
        even = self._bag_cnt % 2 == 0
    else:
        step, even = self._bag_cnt, True
    if self._bag_cnt == 0:
        torch.cuda.synchronize()
        self._bag_t0 = time.time()

    if even:
        compute = ctl.decide(x_in[0], step, have_cache=self._bag_res_even is not None)
    else:
        compute = ctl.realized[step]

    if compute:
        hs = he
        for block in self.transformer_blocks:
            ehs, hs = block(hidden_states=hs, encoder_hidden_states=ehs,
                            encoder_hidden_states_mask=encoder_hidden_states_mask,
                            temb=temb, image_rotary_emb=rotary,
                            joint_attention_kwargs=attention_kwargs)
        if even:
            self._bag_res_even = hs - he
        else:
            self._bag_res_odd = hs - he
    else:
        hs = he + (self._bag_res_even if even else self._bag_res_odd)

    out = self.proj_out(self.norm_out(hs, temb))
    if USE_PEFT_BACKEND:
        unscale_lora_layers(self, 1.0)
    self._bag_cnt += 1
    if self._bag_cnt >= ctl.T * (2 if self._bag_cfg_pair else 1):
        self._bag_cnt = 0
        torch.cuda.synchronize()
        ctl.denoise_s = time.time() - self._bag_t0
    return (out,) if not return_dict else Transformer2DModelOutput(sample=out)


# --------------------------------------------------------------- SeaCache probe
def _sea_qwen_forward(self, hidden_states, encoder_hidden_states=None,
                      encoder_hidden_states_mask=None, timestep=None,
                      img_shapes=None, txt_seq_lens=None, guidance=None,
                      attention_kwargs=None, controlnet_block_samples=None,
                      return_dict=True):
    """SeaCache (Wiener-filtered modulated-input criterion) on Qwen — probe only.

    Structure follows the Wan probe (per-branch accumulators, forced first/last
    steps); the filter uses the image-domain settings (2D spatial dims,
    power_exp 2.0). The signal is block 0's modulated image stream, the same
    observable the FLUX and Wan criteria read."""
    he = self.img_in(hidden_states)
    timestep = timestep.to(he.dtype)
    ehs = self.txt_norm(encoder_hidden_states)
    ehs = self.txt_in(ehs)
    if guidance is not None:
        guidance = guidance.to(he.dtype) * 1000
    temb = (self.time_text_embed(timestep, he) if guidance is None
            else self.time_text_embed(timestep, guidance, he))
    rotary = self.pos_embed(img_shapes, txt_seq_lens, device=he.device)

    blk = self.transformer_blocks[0]
    img_mod1 = blk.img_mod(temb).chunk(2, dim=-1)[0]
    shift, scale, _ = img_mod1.chunk(3, dim=-1)
    mi = (blk.img_norm1(he) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)).float()

    even = self._sea_cnt % 2 == 0
    prev = self._sea_prev_even if even else self._sea_prev_odd
    if self._sea_cnt < self._sea_ret or self._sea_cnt >= self._sea_cutoff:
        should, acc = True, 0.0
    else:
        shp = img_shapes[0]
        if isinstance(shp[0], (list, tuple)):  # pipeline nests: [[(1, h, w)]] * batch
            shp = shp[0]
        h, w = int(shp[1]), int(shp[2])
        mi4 = mi.reshape(mi.shape[0], h, w, mi.shape[-1])
        mi = apply_sea_with_scheduler(mi4, self._sea_scheduler, self._sea_cnt // 2,
                                      power_exp=2.0, dims=(-2, -3),
                                      norm_mode="mean").reshape(mi.shape[0], -1, mi.shape[-1])
        acc = (self._sea_acc_even if even else self._sea_acc_odd) + rel_l1(mi, prev)
        should = acc >= self._sea_thresh
        if should:
            acc = 0.0
    if even:
        self._sea_prev_even, self._sea_acc_even = mi.clone(), acc
    else:
        self._sea_prev_odd, self._sea_acc_odd = mi.clone(), acc

    if should:
        hs = he
        for block in self.transformer_blocks:
            ehs, hs = block(hidden_states=hs, encoder_hidden_states=ehs,
                            encoder_hidden_states_mask=encoder_hidden_states_mask,
                            temb=temb, image_rotary_emb=rotary,
                            joint_attention_kwargs=attention_kwargs)
        if even:
            self._bag_res_even = hs - he
            self._sea_ncomp_even += 1
        else:
            self._bag_res_odd = hs - he
            self._sea_ncomp_odd += 1
    else:
        hs = he + (self._bag_res_even if even else self._bag_res_odd)

    out = self.proj_out(self.norm_out(hs, temb))
    self._sea_cnt += 1
    return (out,) if not return_dict else Transformer2DModelOutput(sample=out)


class QwenBackbone:
    output_ext = "png"

    def __init__(self, cfg, device="cuda"):
        self.cfg = cfg
        self.device = device
        self.height = int(cfg.get("height", 1024))
        self.width = int(cfg.get("width", 1024))
        self.true_cfg_scale = float(cfg.get("true_cfg_scale", 4.0))
        self.negative_prompt = cfg.get("negative_prompt", " ")
        self.pipe = QwenImagePipeline.from_pretrained(cfg["model_path"],
                                                      torch_dtype=torch.bfloat16)
        self.pipe.set_progress_bar_config(disable=True)
        total_gb = (torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
                    if torch.cuda.is_available() else 0)
        self.offload = bool(cfg.get("cpu_offload", total_gb < 64))
        if self.offload:
            QwenImagePipeline._execution_device = property(lambda s, d=device: torch.device(d))
            self.pipe.vae.to(device)
        else:
            self.pipe.to(device)
        QwenImageTransformer2DModel.forward = _bag_qwen_forward
        tr = self.pipe.transformer
        tr._bag, tr._bag_cnt = None, 0
        tr._bag_res_even = tr._bag_res_odd = None
        tr._bag_cfg_pair = self.true_cfg_scale > 1

    def encode(self, prompt):
        if self.offload:
            self.pipe.transformer.to("cpu")
            torch.cuda.empty_cache()
            self.pipe.text_encoder.to(self.device)
        with torch.no_grad():
            pe, pem = self.pipe.encode_prompt(prompt=prompt, device=self.device)
            npe, npem = self.pipe.encode_prompt(prompt=self.negative_prompt, device=self.device)
        if self.offload:
            self.pipe.text_encoder.to("cpu")
            torch.cuda.empty_cache()
            self.pipe.transformer.to(self.device)
        return {"prompt_embeds": pe, "prompt_embeds_mask": pem,
                "negative_prompt_embeds": npe, "negative_prompt_embeds_mask": npem}

    def rollout(self, cond, controller, seed, steps=None, height=None, width=None,
                true_cfg_scale=None):
        tr = self.pipe.transformer
        tr._bag, tr._bag_cnt = controller, 0
        tr._bag_res_even = tr._bag_res_odd = None
        cfg_scale = self.true_cfg_scale if true_cfg_scale is None else float(true_cfg_scale)
        tr._bag_cfg_pair = cfg_scale > 1
        kw = dict(cond)
        if not tr._bag_cfg_pair:  # no true CFG -> the pipeline must not see negatives
            kw.pop("negative_prompt_embeds", None)
            kw.pop("negative_prompt_embeds_mask", None)
        with torch.no_grad():
            img = self.pipe(**kw, height=height or self.height, width=width or self.width,
                            num_inference_steps=steps or controller.T,
                            true_cfg_scale=cfg_scale,
                            generator=torch.Generator("cpu").manual_seed(seed)).images[0]
        return img

    def seacache_probe(self, cond, seed, thresholds, steps=None):
        """Run SeaCache at each threshold; returns [{thresh, steps, steps_equiv,
        video}] — `video` holds the PIL image (key name shared with the Wan
        probe so the search driver stays backbone-agnostic)."""
        steps = steps or int(self.cfg["steps"])
        cls = self.pipe.transformer.__class__
        tr = self.pipe.transformer
        computed = []

        def spy(model_self, *a, **kw):
            before = model_self._sea_ncomp_even
            r = _sea_qwen_forward(model_self, *a, **kw)
            if model_self._sea_cnt % 2 == 1 and model_self._sea_ncomp_even > before:
                computed.append((model_self._sea_cnt - 1) // 2)
            return r

        out = []
        try:
            cls.forward = spy
            for th in thresholds:
                computed.clear()
                tr._sea_thresh = th
                tr._sea_cnt, tr._sea_ret, tr._sea_cutoff = 0, 1 * 2, steps * 2 - 2
                tr._sea_prev_even = tr._sea_prev_odd = None
                tr._sea_acc_even = tr._sea_acc_odd = 0.0
                tr._sea_ncomp_even = tr._sea_ncomp_odd = 0
                tr._bag_res_even = tr._bag_res_odd = None
                tr._sea_scheduler = self.pipe.scheduler
                with torch.no_grad():
                    img = self.pipe(**cond, height=self.height, width=self.width,
                                    num_inference_steps=steps,
                                    true_cfg_scale=self.true_cfg_scale,
                                    generator=torch.Generator("cpu").manual_seed(seed)).images[0]
                out.append({"thresh": th, "steps": sorted(computed),
                            "steps_equiv": (tr._sea_ncomp_even + tr._sea_ncomp_odd) / 2.0,
                            "video": img})
        finally:
            cls.forward = _bag_qwen_forward
        return out

    def save_output(self, out, path):
        out.save(path)

    def load_output(self, path):
        from PIL import Image
        return Image.open(path).convert("RGB")
