"""Fused residual + LayerNorm + AdaLN-modulate kernels for Anima / Cosmos-Predict2 blocks.

Profiling Anima 2.9B on an RTX 5090 (fp16 weights, fp32 residual stream) showed ~28% of every sampling step
in memory-bound glue around the matmuls: addcmul through a slow broadcast path, separate mul/add for (1 + scale) and
shift, fp32 LayerNorm and fp16<->fp32 copies. One Triton kernel does "residual update -> LayerNorm -> modulate ->
cast" in a single pass. Measured on the 5090: 204.6 -> 180.3 ms per forward at 1024x1024 (-12%), output within
0.35% relative L2 of stock (summation-order rounding, amplified by the int8 attention).

The attention and MLP submodules are called unchanged, so LoRA (merged or on-the-fly), attn/mlp patches and Spectrum
(which hooks at the model level) keep working. Anything unexpected falls back to the stock Block.forward.
"""
import logging
import types

import torch
import triton
import triton.language as tl
import comfy.model_management
import comfy.ops
from comfy.ldm.cosmos.predict2 import Block

try:
    import comfy_kitchen as _ck
    # both are internals that older ComfyUI versions lack: without them the linears simply stay stock
    _HAS_CK_FP16 = (hasattr(_ck, "fp16_linear") and hasattr(comfy.ops, "CastBiasWeightContext")
                    and hasattr(comfy.ops, "run_every_op"))
except Exception:
    _ck, _HAS_CK_FP16 = None, False
from .lean_calls import direct_fp16_linear, lean_export

_fp16_linear = direct_fp16_linear() if _HAS_CK_FP16 else None
try:
    from comfy.quant_ops import QuantizedTensor
except Exception:
    QuantizedTensor = ()


def fast_linear_forward(self, input):
    """Linear through comfy_kitchen's fp16-accumulate CUTLASS GEMM (same numerics as cuBLAS with
    allow_fp16_accumulation, 4-12% faster on Anima's shapes on the 5090). Weights come through ComfyUI's own
    cast path, so LoRA (merged or on-the-fly) and offloading still apply. Anything else -> stock forward."""
    if (_HAS_CK_FP16 and input.dtype == torch.float16 and input.is_cuda
            and getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
            and not comfy.model_management.in_training and not isinstance(self.weight, QuantizedTensor)):
        if self.comfy_cast_weights or len(self.weight_function) > 0 or len(self.bias_function) > 0:
            comfy.ops.run_every_op()
            with comfy.ops.CastBiasWeightContext(self, input, offloadable=True) as (weight, bias):
                if weight.dtype == torch.float16 and not isinstance(weight, QuantizedTensor):
                    return _fp16_linear(input, weight, bias)
                return torch.nn.functional.linear(input, weight, bias)
        if self.weight.dtype == torch.float16 and self.weight.is_cuda:
            comfy.ops.run_every_op()
            return _fp16_linear(input, self.weight, self.bias)
    return type(self).forward(self, input)


def linear_patch_targets(dm):
    """(attribute path, bound fast forward) for every Linear inside the DiT blocks."""
    out = []
    if not _HAS_CK_FP16:
        return out
    for i, blk in enumerate(dm.blocks):
        for name, mod in blk.named_modules():
            if isinstance(mod, torch.nn.Linear) and hasattr(mod, "comfy_cast_weights"):
                out.append((f"diffusion_model.blocks.{i}.{name}.forward", types.MethodType(fast_linear_forward, mod)))
    return out


@triton.jit
def _res_ln_mod_kernel(X, R, G, SC, SH, XO, Y, L, D: tl.constexpr, GS, MS, eps,
                       HAS_R: tl.constexpr, HAS_LN: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    b = row // L
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    x = tl.load(X + row * D + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_R:
        r = tl.load(R + row * D + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G + b * GS + cols, mask=mask, other=0.0).to(tl.float32)
        x = x + g * r
        tl.store(XO + row * D + cols, x.to(XO.dtype.element_ty), mask=mask)
    if HAS_LN:
        mean = tl.sum(x, axis=0) / D
        xc = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) / D
        rstd = 1.0 / tl.sqrt(var + eps)
        sc = tl.load(SC + b * MS + cols, mask=mask, other=0.0)
        sh = tl.load(SH + b * MS + cols, mask=mask, other=0.0).to(tl.float32)
        one_sc = (1.0 + sc.to(tl.float32)).to(SC.dtype.element_ty).to(tl.float32)  # stock rounds (1 + scale) to fp16
        y = (xc * rstd) * one_sc + sh
        tl.store(Y + row * D + cols, y.to(Y.dtype.element_ty), mask=mask)


def res_ln_mod(x2, L, r=None, gate=None, scale=None, shift=None, eps=1e-6, out_dtype=torch.float16):
    M, D = x2.shape
    has_r = r is not None
    has_ln = scale is not None
    xo = torch.empty_like(x2) if has_r else x2
    y = torch.empty((M, D), device=x2.device, dtype=out_dtype) if has_ln else x2
    _res_ln_mod_kernel[(M,)](
        x2, r.contiguous() if has_r else x2, gate if has_r else x2, scale if has_ln else x2, shift if has_ln else x2,
        xo, y, L, D, gate.stride(0) if has_r else 0, scale.stride(0) if has_ln else 0, eps, HAS_R=has_r, HAS_LN=has_ln, BLOCK=triton.next_power_of_2(D),
        num_warps=8 if D >= 2048 else 4,
    )
    return xo, (y if has_ln else None)


_READY = None  # does the kernel compile and run here? (checked once)


def kernel_ready(device, d):
    """Compile all three variants on a tiny input, so a broken Triton shows up here and not in the middle of an image."""
    global _READY
    if _READY is None:
        try:
            x, r = torch.ones(2, d, device=device), torch.ones(2, d, device=device, dtype=torch.float16)
            m = torch.zeros(1, 3 * d, device=device, dtype=torch.float16)
            sh, sc, g = m.chunk(3, dim=-1)
            res_ln_mod(x, 2, scale=sc, shift=sh)
            res_ln_mod(x, 2, r, g, sc, sh)
            out = res_ln_mod(x, 2, r, g)[0]
            _READY = bool((out == 1).all())
        except Exception as e:
            _READY = False
            logging.warning(f"[Anima Fused Blocks] the Triton kernel does not run here: {e}")
    return _READY


_ACTIVATED = [None, None]  # the step's embedding and SiLU of it: the same for all 120 modulation layers


def _modulation(seq, emb):
    """seq(emb) for Sequential(SiLU, Linear, ...), with the SiLU done once per step."""
    if not isinstance(seq[0], torch.nn.SiLU) or seq._forward_hooks or seq._forward_pre_hooks:
        return seq(emb)
    if _ACTIVATED[0] is not emb:
        _ACTIVATED[:] = emb, torch.nn.functional.silu(emb)
    x = _ACTIVATED[1]
    for layer in list(seq._modules.values())[1:]:
        x = layer(x) if layer._forward_hooks or layer._forward_pre_hooks else layer.forward(x)
    return x


def forget_step():
    _ACTIVATED[:] = None, None


def fused_block_forward(self, x_B_T_H_W_D, emb_B_T_D, crossattn_emb, rope_emb_L_1_1_D=None, adaln_lora_B_T_3D=None,
                        extra_per_block_pos_emb=None, transformer_options={}):
    step = self.__dict__.get("_fused_step")
    if step is not None and step.active:
        done = step.block(self, x_B_T_H_W_D, emb_B_T_D, crossattn_emb, rope_emb_L_1_1_D, adaln_lora_B_T_3D, extra_per_block_pos_emb, transformer_options)
        if done is not None:
            return done
    if (not x_B_T_H_W_D.is_cuda or emb_B_T_D.shape[1] != 1
            or getattr(self.layer_norm_self_attn, "weight", None) is not None
            or x_B_T_H_W_D.shape[-1] > 16384):
        return Block.forward(self, x_B_T_H_W_D, emb_B_T_D, crossattn_emb, rope_emb_L_1_1_D=rope_emb_L_1_1_D,
                             adaln_lora_B_T_3D=adaln_lora_B_T_3D, extra_per_block_pos_emb=extra_per_block_pos_emb,
                             transformer_options=transformer_options)
    compute_dtype = emb_B_T_D.dtype
    if extra_per_block_pos_emb is not None:
        x_B_T_H_W_D = x_B_T_H_W_D + extra_per_block_pos_emb
    mods = (self.adaln_modulation_self_attn, self.adaln_modulation_cross_attn, self.adaln_modulation_mlp)
    if self.use_adaln_lora:
        outs = [_modulation(m, emb_B_T_D) + adaln_lora_B_T_3D for m in mods]
    else:
        outs = [_modulation(m, emb_B_T_D) for m in mods]
    (sh_sa, sc_sa, g_sa), (sh_ca, sc_ca, g_ca), (sh_mlp, sc_mlp, g_mlp) = [[c[:, 0] for c in o.chunk(3, dim=-1)] for o in outs]

    B, T, H, W, D = x_B_T_H_W_D.shape
    L = T * H * W
    x2 = x_B_T_H_W_D.contiguous().view(B * L, D)

    _, y = res_ln_mod(x2, L, scale=sc_sa, shift=sh_sa, eps=self.layer_norm_self_attn.eps, out_dtype=compute_dtype)
    r = self.self_attn(y.view(B, L, D), None, rope_emb=rope_emb_L_1_1_D, transformer_options=transformer_options)
    x2, y = res_ln_mod(x2, L, r.reshape(B * L, D), g_sa, sc_ca, sh_ca, eps=self.layer_norm_cross_attn.eps, out_dtype=compute_dtype)
    r = self.cross_attn(y.view(B, L, D), crossattn_emb, rope_emb=rope_emb_L_1_1_D, transformer_options=transformer_options)
    x2, y = res_ln_mod(x2, L, r.reshape(B * L, D), g_ca, sc_mlp, sh_mlp, eps=self.layer_norm_mlp.eps, out_dtype=compute_dtype)

    y5 = y.view(B, T, H, W, D)
    patches = transformer_options.get("patches", {})
    if "mlp_patch" in patches:
        args = {"x": y5, "transformer_options": transformer_options}
        for patch in patches["mlp_patch"]:
            args = patch(args)
        y5 = args["x"]
    r = self.mlp(y5)
    x2, _ = res_ln_mod(x2, L, r.reshape(B * L, D), g_mlp)
    return x2.view(B, T, H, W, D)
