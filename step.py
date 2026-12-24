"""All transformer blocks of one Anima step in one loop, with direct kernel calls.

ComfyUI runs a block as ~20 modules; every module looks its weight up again, reshapes, allocates and exports tensors. That is
~90 ms of Python per step, more than the GPU needs below 1024x1024 or without guidance. Here the weights of all blocks are looked
up once, pinned for the length of the step with one call per memory range, and the kernels are launched one after the other into
buffers that stay the same for the whole image.

What is computed differently from the model file:
  * modulation: all 3 x 40 AdaLN projections in two launches, summed in fp32 (stock: 360 small kernels, summed in fp16)
  * cross-attention: exact softmax over the prompt's real tokens (stock with --use-ck-attention: int8). The zero vectors that pad
    every prompt to 512 tokens are counted, not computed. Keys and values are computed once per prompt
Same bits as stock, only faster:
  * matmuls cut into pieces that fill whole rounds of the GPU's processors
  * RMSNorm + rotary embedding in place, GELU in place
  * cross-attention and MLP for a group of rows at a time, so that the residual stream stays in the GPU's cache

Anything unusual in the model or the options (patches, hooks, foreign forwards, other dtypes, weights that do not stay in VRAM) =
not used: the caller runs the blocks one by one as before.
"""
import functools
import logging
import math
import types
import weakref

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.ops
import comfy.ldm.modules.attention as attention
from comfy.ldm.cosmos.position_embedding import VideoRopePosition3DEmb
from comfy.ldm.cosmos.predict2 import Attention, GPT2FeedForward

try:
    import comfy_aimdo.model_vbar as aimdo_vbar
except Exception:
    aimdo_vbar = None
try:
    import comfy_kitchen
    import comfy_kitchen.backends.cuda as ck_cuda
    import comfy_kitchen.sage_attention as ck_sage
except Exception:
    comfy_kitchen = ck_cuda = ck_sage = None
try:
    from comfy.quant_ops import QuantizedTensor
except Exception:
    QuantizedTensor = ()

from . import forecast
from . import kernels as K

FP16 = torch.float16
TILE = 128  # rows per tile of the matmul kernels
MAX_ROWS = 8192  # comfy_kitchen's fp16 kernel refuses more
KEYS = 64  # the cross-attention kernel exists for 64, 128, 256 and 512 tokens
_dl = torch._C._to_dlpack


def _processors():
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def cut_groups(rows):
    """Row counts for cross-attention + MLP: at most one round of 2048-wide tiles (+ 2 tile rows), as equal as possible."""
    tiles, unit = -(-rows // TILE), max(1, _processors() // 8)
    n = max(1, -(-(tiles - 2) // unit))
    out = [(tiles // n + (1 if i < tiles % n else 0)) * TILE for i in range(n)]
    out[-1] -= tiles * TILE - rows
    return out


def cut_rounds(rows):
    """Row counts for one 2048-wide matmul.

    The kernel gives every GPU processor one tile of 128 x 256. 8192 rows are 512 tiles: on 170 processors three full rounds and
    a fourth one for the last 2 tiles, which takes as long as the others. So: pieces that fill whole rounds + the rest. A small
    rest goes to cuBLAS, which has smaller tiles for it; one that nearly fills a round gets its own; in between it is cheaper to
    leave it with the last piece."""
    tiles, unit = -(-rows // TILE), max(1, _processors() // 8)
    parts = [unit] * (tiles // unit)
    rest = tiles - unit * len(parts)
    if unit // 2 < rest < unit * 3 // 4 and parts:
        parts[-1] += rest
    elif rest:
        parts.append(rest)
    out = [t * TILE for t in parts]
    out[-1] -= tiles * TILE - rows
    return out


_BETTER = {}  # row count -> does cuBLAS round less in the second MLP matmul?


@torch.inference_mode()
def cublas_rounds_less(rows, weight):
    """The second MLP matmul adds up 8192 products in fp16. Both libraries split such a long sum now and then, and the one that
    does rounds less. For most row counts comfy_kitchen is ahead, for some (4096 = 1024x1024 without guidance) cuBLAS, which is
    what ComfyUI uses: then it stays with cuBLAS. Measured once per row count and session, about 10 ms."""
    key = (rows, tuple(weight.shape))
    if key not in _BETTER:
        n, k = weight.shape
        g = torch.Generator(weight.device).manual_seed(1)
        x = F.gelu(torch.randn(rows, k, device=weight.device, generator=g)).to(FP16)
        exact = x[:256].double() @ weight.double().t()
        off = lambda y: float((y[:256].double() - exact).norm() / exact.norm())
        ours, ok, m = torch.empty(rows, n, dtype=FP16, device=weight.device), False, cut_groups(rows)[0]
        if m <= MAX_ROWS and comfy_kitchen._fp16_linear_fills_gpu(m, n, k):
            ok = ck_cuda._C.cutlass_fp16_linear(_dl(x[:m]), _dl(weight), _dl(x[:0, 0]), _dl(ours[:m]), torch.cuda.current_stream().cuda_stream)
        _BETTER[key] = not ok or off(F.linear(x, weight)) < off(ours) * 0.98
    return _BETTER[key]


_CHECKED = {}  # does comfy_kitchen still behave as this file expects? (once per session)


@torch.inference_mode()
def kitchen_check(device, D, H):
    """The kernels are called below comfy_kitchen's public functions. One small comparison with the public ones tells whether an
    update changed them. -> None or the reason not to use them."""
    if (D, H) not in _CHECKED:
        try:
            native, sm, Dh, rows = ck_cuda._C, torch.cuda.current_stream().cuda_stream, D // H, 1536
            g = torch.Generator(device).manual_seed(1)
            x, w, scale = (torch.randn(*s, device=device, generator=g).to(FP16) for s in ((rows, D), (D, D), (Dh,)))
            y, code = torch.empty(rows, D, dtype=FP16, device=device), ck_sage.DTYPE_TO_CODE[FP16]
            far = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm())
            took = native.cutlass_fp16_linear(_dl(x), _dl(w), _dl(x[:0, 0]), _dl(y), sm)
            why = None if not took or far(y, F.linear(x, w)) < 1e-2 else "matmul"
            q, k, v = (x.view(1, rows, H, Dh).clone() for _ in range(3))
            turn = torch.randn(1, rows, 1, Dh // 2, 1, device=device, generator=g)
            table = torch.cat((turn.cos(), -turn.sin(), turn.sin(), turn.cos()), -1).view(1, rows, 1, Dh // 2, 2, 2)
            q0, k0 = comfy_kitchen.rms_rope_split_half(q, k, table, scale, scale, 1e-6)
            native.rms_rope(_dl(q), _dl(k), _dl(table), _dl(scale), _dl(scale), _dl(q), _dl(k), 1e-6, sm, True, 0)
            why = why or (None if far(q, q0) < 1e-2 and far(k, k0) < 1e-2 else "rotary embedding")
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            cta = ck_sage._select_cta_k(q, k, has_mask=False)
            o = torch.empty(1, H, rows, Dh, dtype=FP16, device=device)
            native.sage_sdpa_workspace(_dl(q), _dl(k), _dl(v), _dl(o), _dl(torch.empty(_scratch_bytes(1, rows, H, Dh, cta), dtype=torch.uint8, device=device)), Dh ** -0.5, code, code, sm, None, cta)
            why = why or (None if far(o, ck_sage.int8_attention_from_prequantized(ck_sage.prequantize_int8_attention(q, k, v))) < 1e-2 else "attention")
            _CHECKED[D, H] = why and f"comfy_kitchen's {why} kernel changed"
        except Exception as e:
            _CHECKED[D, H] = f"comfy_kitchen has changed: {e!r}"
    return _CHECKED[D, H]


def _scratch_bytes(B, L, H, Dh, cta):
    """Workspace of the int8 attention: q, k, v as int8 + their scales (see comfy_kitchen.sage_attention)."""
    padded = -(-L // cta) * cta
    return B * H * (2 * L * Dh + Dh * padded + 4 * ((L + 127) // 128 * (64 if Dh == 256 else 32) + padded // cta * 4 + Dh + 1))


def _release(allocs):
    for a in allocs:
        try:
            aimdo_vbar.vbar_unpin(a)
        except Exception:  # the others still have to be released
            logging.exception("[Anima Fused Blocks] could not release a weight")


class _Pins:
    """Allocations in ComfyUI's (or our) VBARs, pinned together: neighbours become one range."""

    def __init__(self, allocs):
        self.ranges, self.signatures = [], None
        for vbar in {id(a[0]): a[0] for a in allocs}.values():
            spans = sorted((a, a + s) for v, a, s in allocs if v is vbar)
            lo, hi = spans[0]
            for a, b in spans[1:]:
                if a - hi > 2 ** 20:
                    self.ranges.append((vbar, lo, hi - lo))
                    lo = a
                hi = max(hi, b)
            self.ranges.append((vbar, lo, hi - lo))

    def pin(self):
        """True = all pinned, and the pages are still the ones that were there when the signatures were taken."""
        found = []
        try:
            for i, r in enumerate(self.ranges):
                sig = aimdo_vbar.vbar_fault(r)
                if sig is not None:
                    found.append(sig)
                if sig is None or (self.signatures is not None and not aimdo_vbar.vbar_signature_compare(sig, self.signatures[i])):
                    _release(self.ranges[:len(found)])
                    return False
        except BaseException:
            _release(self.ranges[:len(found)])
            raise
        self.signatures = self.signatures or found
        return True

    def unpin(self):
        _release(self.ranges)


class _Weights:
    """Every weight of the blocks as a plain tensor in VRAM, and what tells whether it is still valid."""

    LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.output_proj", "cross_attn.q_proj", "cross_attn.k_proj",
               "cross_attn.v_proj", "cross_attn.output_proj", "mlp.layer1", "mlp.layer2")
    ADALN = tuple(f"adaln_modulation_{part}.{i}" for i in (1, 2) for part in ("self_attn", "cross_attn", "mlp"))
    NORMS = ("self_attn.q_norm", "self_attn.k_norm", "cross_attn.q_norm", "cross_attn.k_norm")

    def __init__(self, blocks, device, probe, patches):
        self.checks, self.stores, self.held, self.blocks, self.patches = [], {}, [], [], patches
        try:
            self._collect(blocks, device, probe)
            self.pins = _Pins(self.held) if self.held else None
            if self.pins is not None and not self.pins.pin():
                raise LookupError("the weights do not fit into VRAM together")
        finally:
            _release(self.held)  # held one by one until the ranges are pinned: nothing can be evicted in between

    def _collect(self, blocks, device, probe):
        with torch.inference_mode(False), torch.no_grad():
            for blk in blocks:
                w = {}
                for name in self.LINEARS + self.ADALN:
                    w[name] = self._linear(blk.get_submodule(name), device, probe)
                for name in self.NORMS:
                    w[name] = self._norm(blk.get_submodule(name), device)
                self.blocks.append(w)
            self.down, self.up = (torch.tensor([w[n].data_ptr() for w in self.blocks for n in names], dtype=torch.int64).to(device)
                                  for names in (self.ADALN[:3], self.ADALN[3:]))

    def _linear(self, mod, device, probe):
        fwd = mod.__dict__.get("forward")
        if isinstance(fwd, functools.partial):  # a layer with LoRAs: our own merged copy
            module, loras, key, _ = fwd.args
            weight, bias, alloc = loras.get(key, module, probe)
            if alloc is None:
                raise LookupError("no VRAM for a merged weight")
            self.held.append(alloc)
            store = loras.store()
            self.stores[id(store)] = (store, loras.owner(), store.version)
        else:
            alloc = getattr(mod, "_v", None)
            if alloc is None and not mod.weight.is_cuda:
                raise LookupError("a weight is not in VRAM")
            with comfy.ops.CastBiasWeightContext(mod, dtype=FP16, device=device, bias_dtype=FP16, offloadable=True) as (weight, bias):
                if alloc is not None:
                    if mod._v_signature is None or aimdo_vbar.vbar_fault(alloc) is None:
                        raise LookupError("a weight does not stay in VRAM")
                    self.held.append(alloc)
                    weight = mod._v_weight
            self._watch(mod)
        if (bias is not None or weight.dtype != FP16 or not weight.is_cuda or not weight.is_contiguous() or weight.data_ptr() % 16
                or type(weight) not in (torch.Tensor, torch.nn.Parameter)):
            raise LookupError("a weight has another format")
        return weight.detach()

    def _norm(self, mod, device):
        """A copy: ComfyUI puts such small weights on the GPU anew before every run. They change only with the applied patches."""
        with comfy.ops.CastBiasWeightContext(mod, dtype=FP16, device=device, offloadable=True) as (weight, _):
            return weight.detach().clone()

    def _watch(self, mod):
        names = (mod.__dict__, "_v_signature", "_v_weight") if hasattr(mod, "_v") else (mod._parameters, "weight", "weight")
        self.checks.append((*names, names[0].get(names[1]), names[0].get(names[2])))

    def pin(self, patches):
        """Pins everything for one step. False if ComfyUI or a new LoRA set changed any of it."""
        if patches != self.patches:
            return False
        for store, owner, version in self.stores.values():
            if store.owner != owner or store.version != version:
                return False
        for d, a, b, va, vb in self.checks:
            if d.get(a) is not va or d.get(b) is not vb:
                return False
        return self.pins is None or self.pins.pin()

    def unpin(self):
        if self.pins is not None:
            self.pins.unpin()


class Step:
    """State of one fused model."""

    def __init__(self, base, dm, block_forward, linear_forwards):
        self.base = weakref.ref(base)  # ComfyUI's model object: carries the id of the patches in its weights
        self.model = weakref.ref(dm)  # the blocks point to this object while it is in use: no cycle
        self.block_forward, self.linear_forwards = block_forward, linear_forwards
        self.active = False  # inside the model's own _forward
        self.result = None  # output of the last block, already computed when block 0 was called
        self.weights = self.why_not = self.found = None
        self.checked, self.scanned, self.broken, self.suspicious = False, False, None, None
        self.prompts, self.rope, self.plans, self.trust = {}, {}, {}, True

    @property
    def dm(self):
        return self.model()

    # ---- how the model calls it ----------------------------------------------------------------------------------------
    def forward(self, *args, **kwargs):
        """Stands in for the model's own _forward: runs that same code, but block 0 may answer for all blocks, and the rotary
        table of a resolution is built once."""
        dm = self.dm
        table = dm.pos_embedder
        cached = type(table) is VideoRopePosition3DEmb and "forward" not in table.__dict__ and not table._forward_hooks and not table._forward_pre_hooks
        if cached:
            table.__dict__["forward"] = functools.partial(self._rope_table, table)
        self.active, self.result = True, None
        forecast.adopt(dm.final_layer)
        args = [a.as_subclass(torch.Tensor) if isinstance(a, torch.Tensor) and type(a) is not torch.Tensor else a for a in args]  # see sampler.Known
        try:
            return type(dm)._forward(dm, *args, **kwargs)
        finally:
            self.active, self.result = False, None
            if cached:
                table.__dict__.pop("forward", None)

    def _rope_table(self, table, x, fps=None, device=None, dtype=None):
        if fps is not None:
            return type(table).forward(table, x, fps=fps, device=device, dtype=dtype)
        key = (tuple(x.shape[1:4]), str(device), dtype)
        if key not in self.rope:
            if len(self.rope) > 8:
                self.rope.clear()
            self.rope[key] = type(table).forward(table, x, fps=fps, device=device, dtype=dtype)
        return self.rope[key]

    def block(self, blk, x, emb, ctx, rope, adaln, extra, options):
        """Called by every block. Block 0 computes all of them, the others hand the result on. None = run yourself."""
        if self.result is not None:
            return x if x is self.result else None
        if blk is self.dm.blocks[0]:
            self.result = self.run(x, emb, ctx, rope, adaln, extra, options)
        return self.result

    def new_run(self):
        self.checked, self.scanned, self.trust = False, False, True
        self.broken = None  # whatever it was, the next image may work

    def forget(self):
        """End of a sampling run: give the buffers back."""
        self.prompts.clear()
        self.plans.clear()
        self.result = None

    # ---- when may the loop be used -------------------------------------------------------------------------------------
    def _layout(self):
        """Once per run: is this the model the loop was written for?"""
        native = getattr(ck_cuda, "_C", None)
        if aimdo_vbar is None or native is None or not all(hasattr(native, n) for n in ("cutlass_fp16_linear", "rms_rope", "sage_sdpa_workspace")):
            return "comfy_kitchen lacks a kernel"
        self.int8 = attention.optimized_attention is attention.attention_comfy_kitchen_int8
        if len({id(b) for b in self.dm.blocks}) != len(self.dm.blocks):
            return "repeated blocks"
        for blk in self.dm.blocks:
            if getattr(blk.__dict__.get("forward"), "__func__", None) is not self.block_forward:
                return "a block has another forward"
            if type(blk.self_attn) is not Attention or type(blk.cross_attn) is not Attention or type(blk.mlp) is not GPT2FeedForward or not blk.use_adaln_lora:
                return "another block layout"
            for part in (blk.self_attn, blk.cross_attn, blk.mlp):  # what other nodes usually replace; _scan looks at everything
                if part._forward_hooks or part._forward_pre_hooks or getattr(part.forward, "__func__", None) is not type(part).forward:
                    return "another node changed the attention or the MLP"
        if self.suspicious:  # something was found in the last run: look before the first step, not after it
            self.suspicious = self._scan()
            if self.suspicious:
                return self.suspicious
        att = self.dm.blocks[0].self_attn
        return kitchen_check(torch.device("cuda", torch.cuda.current_device()), att.query_dim, att.n_heads)

    def _scan(self):
        """Has another node changed or hooked a layer? All modules once per run (2-3 ms), after the first step has been launched:
        the GPU does not wait for it, and if there is something, that step is thrown away and done block by block."""
        self.seen = []
        for name, mod in self.dm.blocks.named_modules():
            d = mod.__dict__
            self.seen.append((d, d.get("forward")))
            if d["_forward_hooks"] or d["_forward_pre_hooks"]:
                return f"hook on block {name}"
            fwd = d.get("forward")
            if fwd is not None:
                kind = getattr(fwd, "func", None) or getattr(fwd, "__func__", None)
                if kind not in self.linear_forwards and kind is not self.block_forward and kind is not type(mod).forward:  # ComfyUI leaves the last one behind
                    return f"{name} has another forward"
            if d.get("weight_function") or d.get("bias_function") or isinstance(d["_parameters"].get("weight"), QuantizedTensor):
                return f"{name} is quantized or hooked"
            if type(mod) is attention.ComfyAttention and mod.function is not None:
                return "a preferred attention is set"
        return None

    def _unchanged(self):
        return all(d.get("forward") is f and not d["_forward_hooks"] and not d["_forward_pre_hooks"] for d, f in self.seen)

    def _refuse(self, x, emb, ctx, rope, adaln, extra, options):
        if self.broken:
            return self.broken
        if x.dtype != torch.float32 or emb.dtype != FP16 or ctx.dtype != FP16 or not x.is_cuda or adaln is None or rope is None or extra is not None:
            return "other dtypes"
        if not (x.shape[0] == emb.shape[0] == ctx.shape[0] == adaln.shape[0]) or tuple(rope.shape[:3]) != (1, x.shape[1] * x.shape[2] * x.shape[3], 1):
            return "other shapes"
        if emb.shape[1] != 1 or comfy.model_management.in_training or not getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False):
            return "other settings"
        p = options.get("patches", {})
        if options.get("torus") or options.get("patches_replace") or any(p.get(n) for n in ("attn1_patch", "attn2_patch", "mlp_patch")):
            return "attention or MLP patches"
        if not self.checked:
            self.found, self.checked = self._layout(), True
        return self.found

    # ---- one step ------------------------------------------------------------------------------------------------------
    def run(self, x, emb, ctx, rope, adaln, extra, options):
        """-> output of the last block, or None if the blocks have to run one by one."""
        self.why_not = self._refuse(x, emb, ctx, rope, adaln, extra, options)
        if self.why_not is not None:
            return None
        pinned = False
        try:
            patches = getattr(self.base(), "current_weight_patches_uuid", None)
            if self.weights is None or not self.weights.pin(patches):
                self.weights = None
                self.plans.clear()
                self.prompts.clear()
                self.weights = _Weights(self.dm.blocks, x.device, emb, patches)  # comes back pinned
            pinned = True
            other = self._read_override(options.get("optimized_attention_override"), x.shape[1] * x.shape[2] * x.shape[3], ctx)
            prompt, check = self._prompt(ctx, other is None, options)
            if other is not None and other[1] and prompt.count > K.MAX_WEIGHTED:
                other = None
                prompt, check = self._prompt(ctx, True, options)
            out = self._loop(x, emb, rope, adaln, prompt, options, other)
            if check is not None:
                check.synchronize()
                if not bool(prompt.same):  # something changed the prompt on the way: its keys and values, and the step again
                    self.prompts.clear()
                    self.trust = False
                    out = self._loop(x, emb, rope, adaln, self._prompt(ctx, other is None, options)[0], options, other)
            if not self.scanned or not self._unchanged():  # first step, or a node hooked in later (LLLite with a start percent ...)
                self.why_not = self.found = self.suspicious = self._scan()
                self.scanned = True
            return None if self.found else out
        except LookupError as e:
            self.why_not = self.broken = f"not possible: {e}"
            return None
        except torch.OutOfMemoryError:
            self.why_not = self.broken = "VRAM: not enough for the buffers"
            self.plans.clear()
            self.prompts.clear()
            return None
        except comfy.model_management.InterruptProcessingException:
            raise
        except Exception as e:  # never let a shortcut stop an image
            self.why_not = self.broken = repr(e)
            logging.exception("[Anima Fused Blocks] fast step switched off")
            return None
        finally:
            if pinned:
                self.weights.unpin()

    def _read_override(self, o, tokens, ctx):
        """The attention overrides of our own Anima nodes, as settings for the kernels: (factor for the self-attention logits, mode and
        factors for the prompt's tokens). None = another node's override: its own code has to run."""
        logits, mode, factor = 1.0, 0, None
        while o is not None:
            kind = type(o).__name__
            if kind == "_PropAttention" and all(hasattr(o, a) for a in ("n_base", "strength", "only_above", "previous", "state")):
                if tokens > o.n_base or not o.only_above:
                    m = (math.log(tokens) / math.log(o.n_base)) ** o.strength
                    o.state["last_attn"] = (tokens, round(m, 4))
                    logits *= m
            elif (kind == "_CrossAttentionReweight" and all(hasattr(o, a) for a in ("factor", "mode", "balance", "previous")) and mode == 0
                    and tuple(o.factor.shape) == tuple(ctx.shape[:2]) and tokens != ctx.shape[1] and o.mode in ("key_scale", "logit_bias")
                    and o.balance in ("plain", "keep other tags", "keep text level")):
                mode = 1 + (o.mode == "logit_bias") + 2 * ("plain", "keep other tags", "keep text level").index(o.balance)
                factor = o.factor
            else:
                return None
            o = o.previous
        return logits, mode, factor

    def _prompt(self, ctx, every_token, options):
        """Keys and values of the cross-attention: they depend on the prompt only.

        Each step brings a new copy of the same prompt tensor. Whether it really is the same is computed on the GPU and read at
        the end of the step, when the answer has long been there (event)."""
        key = (tuple(ctx.shape), every_token, tuple(options.get("uuids") or ()), tuple(options.get("cond_or_uncond") or ()))
        p = self.prompts.get(key)
        if p is not None and not self.trust and not torch.equal(ctx, p.ctx):
            p = None
        if p is not None:
            p.same.copy_((ctx == p.ctx).all(), non_blocking=True)
            event = torch.cuda.Event()
            event.record()
            return p, event
        B, N, _ = ctx.shape
        n = N
        if not every_token:
            real, n = (ctx != 0).any(-1).any(0).nonzero(), KEYS
            while len(real) and n <= int(real.max()):
                n *= 2
            if n > 512:
                raise LookupError("the prompt is longer than the kernels allow")
        att = self.dm.blocks[0].cross_attn
        keys = torch.zeros((len(self.weights.blocks), B, att.n_heads, n, att.head_dim), dtype=FP16, device=ctx.device)
        if len(self.prompts) >= 4:
            self.prompts.clear()
        p = self.prompts[key] = types.SimpleNamespace(ctx=ctx.clone(), keys=keys, values=torch.zeros_like(keys), count=n, padding=float(N - n),
                                                      ready=0, same=torch.zeros((), dtype=torch.bool).pin_memory())
        return p, None

    def _keys_and_values(self, prompt, i):
        """Those of block i, when the first step gets there: until then the GPU is busy with the block's self-attention."""
        B, H, n, Dh = prompt.keys.shape[1:]
        w, ctx = self.weights.blocks[i], prompt.ctx[:, :n]
        k, v = (F.linear(ctx, w[f"cross_attn.{q}_proj"]).view(B, -1, H, Dh) for q in "kv")
        prompt.keys[i, :, :, :ctx.shape[1]].copy_(torch.rms_norm(k, (Dh,), w["cross_attn.k_norm"], self.dm.blocks[0].cross_attn.k_norm.eps).transpose(1, 2))
        prompt.values[i, :, :, :ctx.shape[1]].copy_(v.transpose(1, 2))
        prompt.ready = i + 1

    def _make_plan(self, shape, prompt, every_token, mode):
        """Buffers, their views and the kernel calls for one image size."""
        B, T, Hh, Ww, D = shape
        blocks, dev = self.weights.blocks, prompt.ctx.device
        p = types.SimpleNamespace()
        L = T * Hh * Ww
        M, H, n_blocks = B * L, self.dm.num_heads, len(blocks)
        Dh, Hid, KN = D // H, blocks[0]["mlp.layer1"].shape[0], prompt.count
        fills = comfy_kitchen._fp16_linear_fills_gpu

        def new(*s, dtype=FP16):
            return torch.empty(s, dtype=dtype, device=dev)

        def parts(src, dst, sizes):  # one matmul, cut by rows: [(input, output, comfy_kitchen's kernel?)]
            out, at = [], 0
            for m in sizes:
                out.append((src[at:at + m], dst[at:at + m], m <= MAX_ROWS and fills(m, dst.shape[1], src.shape[1])))
                at += m
            return out

        p.none, p.prompt = new(0), prompt
        # modulation of all blocks: [3 * block + part, batch, shift | scale | gate]
        R = blocks[0][_Weights.ADALN[0]].shape[0]
        p.mod, p.hid = new(3 * n_blocks, B, 3 * D), new(3 * n_blocks, B, R, dtype=torch.float32)
        p.down = K.modulation_down.bind((R // 4, 3 * n_blocks), (B,), K=D, R=R, BR=4)
        p.up = K.modulation_up.bind((3 * D // 16, 3 * n_blocks), (B, 3 * D), R=R, BN=16)
        m0, part, row = p.mod.data_ptr(), 3 * D * B * 2, D * 2
        shift, scale, gate = ([[m0 + (3 * i + q) * part + k * row for q in range(3)] for i in range(n_blocks)] for k in range(3))

        # the residual stream x (fp32), the normalised input y, the result r of a layer
        p.x, p.y, p.r, p.flat, p.o = new(M, D, dtype=torch.float32), new(M, D), new(M, D), new(M, D), new(B, H, L, Dh)
        px, py, pr = p.x.data_ptr(), p.y.data_ptr(), p.r.data_ptr()
        ln = functools.partial(K.res_ln_mod.bind, floats=(1e-6,), D=D, BLOCK=D)

        def glue(first, m, has_r, has_ln):
            return ln((m,), (L, 3 * D, 3 * D, first), HAS_R=has_r, HAS_LN=has_ln)

        p.first_norm = glue(0, M, False, True)
        p.first_args = (px, px, px, scale[0][0], shift[0][0], px, py)

        # self-attention
        p.q, p.k, p.v = (new(B, L, H, Dh) for _ in range(3))
        p.qt, p.kt, p.vt = (t.transpose(1, 2) for t in (p.q, p.k, p.v))
        p.cta = ck_sage._select_cta_k(p.qt, p.kt, has_mask=False)
        p.scratch = new(_scratch_bytes(B, L, H, Dh, p.cta), dtype=torch.uint8) if self.int8 else None
        p.ot, p.flat4 = p.o.transpose(1, 2), p.flat.view(B, L, H, Dh)
        rounds = cut_rounds(M)
        p.to_q, p.to_k, p.to_v = (parts(p.y, t.view(M, D), rounds) for t in (p.q, p.k, p.v))
        p.out = parts(p.flat, p.r, rounds)

        # cross-attention and MLP
        p.factor = torch.full((B, KN), 0.0 if mode % 2 == 0 else 1.0, dtype=torch.float32, device=dev)  # prompt weights
        pf = p.factor.data_ptr()
        p.groups = []
        cublas = cublas_rounds_less(M, blocks[0]["mlp.layer2"])
        sizes = [M] if cublas else cut_groups(M)
        most = max(sizes)
        yc, fc, rc, hidden = new(most, D), p.flat, new(most, D), new(most, Hid)
        pyc, pfc, prc, pk, pv, kv = yc.data_ptr(), fc.data_ptr(), rc.data_ptr(), prompt.keys.data_ptr(), prompt.values.data_ptr(), H * KN * Dh * 2
        at = 0
        for m in sizes:
            g = types.SimpleNamespace()
            off = at * D * 4
            g.glue, g.last = glue(at, m, True, True), glue(at, m, True, False)
            # addresses for the three times x += gate * r, y = norm(x) * (1 + scale) + shift; per block
            g.a1 = [(px + off, pr + at * row, gate[i][0], scale[i][1], shift[i][1], px + off, pyc) for i in range(n_blocks)]
            g.a2 = [(px + off, prc, gate[i][1], scale[i][2], shift[i][2], px + off, pyc) for i in range(n_blocks)]
            g.a3 = [(px + off, prc, gate[i][2], scale[i + 1][0], shift[i + 1][0], px + off, py + at * row) for i in range(n_blocks - 1)]
            g.a3.append((px + off, prc, gate[-1][2], px, px, px + off, px))
            g.a2_all = [(px + off, pr + at * row, *a[2:]) for a in g.a2]
            y_, f_, r_, h_ = yc[:m], fc[:m], rc[:m], hidden[:m]
            g.query, g.out = parts(y_, f_, cut_rounds(m)), parts(f_, r_, cut_rounds(m))
            g.attend, a0 = [], at
            while a0 < at + m:  # a group may contain the end of one image and the start of the next
                n, b = min(at + m, (a0 // L + 1) * L) - a0, a0 // L
                q = pfc + (a0 - at) * row
                if not every_token:
                    call = K.cross_attention(n, KN, prompt.padding, H, Dh, 1e-6, mode)
                    g.attend.append((call, [(q, w["cross_attn.q_norm"].data_ptr(), pk + (i * B + b) * kv, pv + (i * B + b) * kv, pf + 4 * b * KN, q) for i, w in enumerate(blocks)]))
                a0 += n
            g.h, g.mlp1, g.mlp2 = h_, parts(y_, h_, cut_groups(m)), [(h_, r_, False)] if cublas else parts(h_, r_, [m])
            p.groups.append(g)
            at += m
        # with an attention override (prompt weights, HiRes) cross-attention runs over all rows at once
        if every_token:
            p.query_all, p.glue_all = parts(p.y, p.flat, rounds), glue(0, M, True, True)
            p.a1_all = [(px, pr, gate[i][0], scale[i][1], shift[i][1], px, py) for i in range(n_blocks)]
        return p

    def _loop(self, x5, emb, rope, adaln, prompt, options, other):
        foreign = other is None  # another node replaced the attention function
        logits, mode, factor = other or (1.0, 0, None)
        key, w = (tuple(x5.shape), id(prompt), mode), self.weights
        if key not in self.plans:
            if len(self.plans) >= 2:
                self.plans.clear()
            self.plans[key] = self._make_plan(x5.shape, prompt, foreign, mode)
        p = self.plans[key]
        native = ck_cuda._C
        gemm, rotate, attend, code = native.cutlass_fp16_linear, native.rms_rope, native.sage_sdpa_workspace, ck_sage.DTYPE_TO_CODE[FP16]
        stream, d, none, gelu, mm = torch.cuda.current_stream().cuda_stream, _dl, p.none, torch._C._nn.gelu, torch.mm
        B, T, Hh, Ww, D = x5.shape
        n_blocks = len(w.blocks)

        def matmul(parts, weight):
            for a, out, kitchen in parts:
                if not kitchen or not gemm(d(a), d(weight), d(none), d(out), stream):
                    mm(a, weight.t(), out=out)

        silu, add = F.silu(emb).view(B, D), adaln.reshape(B, 3 * D)
        p.down(stream, w.down.data_ptr(), silu.data_ptr(), p.hid.data_ptr())
        p.up(stream, w.up.data_ptr(), p.hid.data_ptr(), add.data_ptr(), p.mod.data_ptr())
        x_in = x5.contiguous()
        start = x_in.data_ptr()
        p.first_norm(stream, start, *p.first_args[1:])
        freqs = rope.contiguous()
        scale = (D // self.dm.num_heads) ** -0.5 * logits
        if factor is not None:
            m = min(p.factor.shape[1], factor.shape[1])
            p.factor[:, :m].copy_(factor[:, :m])
        comfy.ops.run_every_op()

        for i, t in enumerate(w.blocks):
            matmul(p.to_q, t["self_attn.q_proj"])
            matmul(p.to_k, t["self_attn.k_proj"])
            matmul(p.to_v, t["self_attn.v_proj"])
            rotate(d(p.q), d(p.k), d(freqs), d(t["self_attn.q_norm"]), d(t["self_attn.k_norm"]), d(p.q), d(p.k), 1e-6, stream, True, 0)
            if self.int8 and not foreign:
                attend(d(p.qt), d(p.kt), d(p.vt), d(p.o), d(p.scratch), scale, code, code, stream, None, p.cta)
                p.flat4.copy_(p.ot)
            else:
                p.flat.copy_(self._other_attention(p.qt, p.kt, p.vt, options).view(-1, D))
            matmul(p.out, t["self_attn.output_proj"])
            if prompt.ready == i:
                self._keys_and_values(prompt, i)
            if foreign:
                p.glue_all(stream, start if i == 0 else p.a1_all[i][0], *p.a1_all[i][1:])
                matmul(p.query_all, t["cross_attn.q_proj"])
                q = torch.rms_norm(p.flat4, (p.flat4.shape[-1],), t["cross_attn.q_norm"], 1e-6).transpose(1, 2)
                p.flat.copy_(self._other_attention(q, prompt.keys[i], prompt.values[i], options).view(-1, D))
                matmul(p.out, t["cross_attn.output_proj"])
            for g in p.groups:
                if not foreign:
                    a = g.a1[i]
                    g.glue(stream, a[0] if i else a[0] - p.first_args[0] + start, *a[1:])
                    matmul(g.query, t["cross_attn.q_proj"])
                    for call, args in g.attend:
                        call(stream, *args[i])
                    matmul(g.out, t["cross_attn.output_proj"])
                    g.glue(stream, *g.a2[i])
                else:
                    g.glue(stream, *g.a2_all[i])
                matmul(g.mlp1, t["mlp.layer1"])
                gelu(g.h, out=g.h)
                matmul(g.mlp2, t["mlp.layer2"])
                (g.glue if i + 1 < n_blocks else g.last)(stream, *g.a3[i])
        # The buffer is used again in the next step. That is safe: the model turns the result into fp16, a copy, right away.
        return p.x.view(B, T, Hh, Ww, D)

    def _other_attention(self, q, k, v, options):
        box = attention.AttentionTensorContainer
        return attention.optimized_attention(box(q), box(k), box(v), q.shape[1], skip_reshape=True, preferred_attention=None, transformer_options=options)
