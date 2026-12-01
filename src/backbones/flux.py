"""FLUX.1-dev backbone (diffusers) with the BAG forward patch.

The patched transformer forward runs the standard residual-reuse cache: on a
computed step the double- and single-stream blocks run and the block-stack
residual is cached; on a reused step the cached residual is added to the
embedded tokens. Whether a step computes comes from the CacheController
(fixed mask during search, gate + budget-exact rules at deployment).

The controller's trajectory features read the packed latent token tensor as fed
to the transformer (before x_embedder), matching the recorded training bank.
Denoise latency is measured inside the forward with cuda synchronization at the
first and last step, so it covers exactly the denoising loop.
"""
import time
from typing import Union

import torch
from diffusers import DiffusionPipeline
from diffusers.models import FluxTransformer2DModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.utils import USE_PEFT_BACKEND, scale_lora_layers, unscale_lora_layers


def _bag_forward(self, hidden_states, encoder_hidden_states=None, pooled_projections=None,
                 timestep=None, img_ids=None, txt_ids=None, guidance=None,
                 joint_attention_kwargs=None, controlnet_block_samples=None,
                 controlnet_single_block_samples=None, return_dict=True,
                 controlnet_blocks_repeat=False) -> Union[torch.FloatTensor, Transformer2DModelOutput]:
    ctl = self._bag
    if joint_attention_kwargs is not None:
        joint_attention_kwargs = joint_attention_kwargs.copy()
        joint_attention_kwargs.pop("scale", 1.0)
    if USE_PEFT_BACKEND:
        scale_lora_layers(self, 1.0)
    x_in = hidden_states
    he = self.x_embedder(hidden_states)
    ts = timestep.to(he.dtype) * 1000
    gg = guidance.to(he.dtype) * 1000 if guidance is not None else None
    temb = (self.time_text_embed(ts, pooled_projections) if gg is None
            else self.time_text_embed(ts, gg, pooled_projections))
    ehs = self.context_embedder(encoder_hidden_states)
    txt = txt_ids[0] if txt_ids.ndim == 3 else txt_ids
    img = img_ids[0] if img_ids.ndim == 3 else img_ids
    rotary = self.pos_embed(torch.cat((txt, img), dim=0))

    step = int(self._bag_cnt)
    if step == 0:
        torch.cuda.synchronize()
        self._bag_t0 = time.time()

    compute = ctl.decide(x_in[0], step, have_cache=self._bag_residual is not None)
    if compute:
        hs = he
        for block in self.transformer_blocks:
            ehs, hs = block(hidden_states=hs, encoder_hidden_states=ehs, temb=temb,
                            image_rotary_emb=rotary, joint_attention_kwargs=joint_attention_kwargs)
        for block in self.single_transformer_blocks:
            ehs, hs = block(hidden_states=hs, encoder_hidden_states=ehs, temb=temb,
                            image_rotary_emb=rotary, joint_attention_kwargs=joint_attention_kwargs)
        self._bag_residual = hs - he
    else:
        hs = he + self._bag_residual

    out = self.proj_out(self.norm_out(hs, temb))
    if USE_PEFT_BACKEND:
        unscale_lora_layers(self, 1.0)
    self._bag_cnt += 1
    if self._bag_cnt >= ctl.T:
        self._bag_cnt = 0
        torch.cuda.synchronize()
        ctl.denoise_s = time.time() - self._bag_t0
    return (out,) if not return_dict else Transformer2DModelOutput(sample=out)


class FluxBackbone:
    output_ext = "png"

    def __init__(self, cfg, device="cuda"):
        self.cfg = cfg
        self.device = device
        self.pipe = DiffusionPipeline.from_pretrained(cfg["model_path"], torch_dtype=torch.bfloat16)
        self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)
        FluxTransformer2DModel.forward = _bag_forward
        tr = self.pipe.transformer
        tr._bag, tr._bag_residual, tr._bag_cnt = None, None, 0

    def encode(self, prompt):
        with torch.no_grad():
            pe, ppe, _ = self.pipe.encode_prompt(
                prompt=prompt, prompt_2=prompt, device=self.device,
                num_images_per_prompt=1, max_sequence_length=512)
        return {"prompt_embeds": pe, "pooled_prompt_embeds": ppe}

    def rollout(self, cond, controller, seed, steps=None, height=None, width=None,
                guidance_scale=None):
        """One sampling run under `controller`; returns the PIL image."""
        tr = self.pipe.transformer
        tr._bag, tr._bag_residual, tr._bag_cnt = controller, None, 0
        kw = {}
        if height is not None:
            kw["height"] = height
        if width is not None:
            kw["width"] = width
        if guidance_scale is not None:
            kw["guidance_scale"] = guidance_scale
        with torch.no_grad():
            img = self.pipe(prompt_embeds=cond["prompt_embeds"],
                            pooled_prompt_embeds=cond["pooled_prompt_embeds"],
                            num_inference_steps=steps or controller.T,
                            generator=torch.Generator("cpu").manual_seed(seed), **kw).images[0]
        return img

    def save_output(self, out, path):
        out.save(path)

    def load_output(self, path):
        from PIL import Image
        return Image.open(path).convert("RGB")
