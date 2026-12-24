"""Triton kernels for one Anima step, launched without Triton's per-call argument checks."""
import torch
import triton
import triton.language as tl
from triton.runtime import driver

NULL_KEYS = 512  # Anima pads every prompt with zero vectors to this many tokens


@triton.jit
def _res_ln_mod_kernel(X, R, G, SC, SH, XO, Y, L, GS, MS, FIRST, eps, D: tl.constexpr,
                       HAS_R: tl.constexpr, HAS_LN: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    b = (FIRST + row) // L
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
        sc = tl.load(SC + b * MS + cols, mask=mask, other=0.0).to(tl.float32)
        sh = tl.load(SH + b * MS + cols, mask=mask, other=0.0).to(tl.float32)
        y = (xc * rstd) * (1.0 + sc) + sh  # stock rounds (1 + scale) and every product to fp16 on the way
        tl.store(Y + row * D + cols, y.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _cross_attention_kernel(Q, QS, K, V, F, OUT, S, KN, eps, scale, npad, H: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, MODE: tl.constexpr):
    """RMSNorm of the queries + attention over the prompt's real tokens, in place in [tokens, heads * dim].

    `npad` more keys are zero vectors with zero values. Each adds exactly exp(0) to the softmax denominator and nothing to the
    output, so they are counted instead of computed.
    MODE 0: plain attention. Others: prompt weights as in ComfyUI-Anima-PromptWeights, F = one factor or bias per token.
      1 logits x factor   2 logits + bias   3, 4 the same with "keep other tags"   5, 6 with "keep text level".
    """
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    h = tl.program_id(1)
    cols = tl.arange(0, D)
    keys = tl.arange(0, BN)
    at = rows[:, None].to(tl.int64) * (H * D) + h * D + cols[None, :]
    rmask = rows[:, None] < S
    q = tl.load(Q + at, mask=rmask, other=0.0).to(tl.float32)
    q = q * (1.0 / tl.sqrt(tl.sum(q * q, axis=1) / D + eps))[:, None] * tl.load(QS + cols).to(tl.float32)[None, :]
    kat = h * KN * D + keys[:, None] * D + cols[None, :]
    k = tl.load(K + kat)
    v = tl.load(V + kat)
    s = tl.dot(q.to(tl.float16), tl.trans(k), out_dtype=tl.float32) * scale
    if MODE == 0:
        m = tl.maximum(tl.max(s, axis=1), 0.0)
        p = tl.exp(s - m[:, None])
        out = tl.dot(p.to(tl.float16), v, out_dtype=tl.float32) / (tl.sum(p, axis=1) + npad * tl.exp(-m))[:, None]
    else:
        f = tl.load(F + keys)
        s1 = s * f[None, :] if MODE % 2 == 1 else s + f[None, :]
        m = tl.maximum(tl.max(s1, axis=1), 0.0)
        p = tl.exp(s1 - m[:, None])
        p = p / (tl.sum(p, axis=1) + npad * tl.exp(-m))[:, None]
        if MODE > 2:
            m0 = tl.maximum(tl.max(s, axis=1), 0.0)
            p0 = tl.exp(s - m0[:, None])
            p0 = p0 / (tl.sum(p0, axis=1) + npad * tl.exp(-m0))[:, None]
            real = tl.max(tl.abs(k.to(tl.float32)), axis=1) > 0
            if MODE > 4:  # the other tags pay: the text as a whole keeps its share
                text = tl.sum(tl.where(real[None, :], p0, 0.0), axis=1)
                p = tl.where(real[None, :], p, 0.0)
                p = p * (text / tl.maximum(tl.sum(p, axis=1), 1e-30))[:, None]
            else:  # the padding pays: the weighted tags may take what it holds, every other tag keeps its share
                heavy = real & (f != (1.0 if MODE % 2 == 1 else 0.0))
                keep = tl.where((real & (heavy == 0))[None, :], p0, 0.0)
                room = 1.0 - tl.sum(keep, axis=1)
                gain = tl.where(heavy[None, :], p, 0.0)
                p = keep + gain * tl.minimum(room / tl.maximum(tl.sum(gain, axis=1), 1e-30), 1.0)[:, None]
        # fp16 tensor cores, but the shares in two parts: as exact as an fp32 matmul
        high = p.to(tl.float16)
        out = tl.dot(high, v, out_dtype=tl.float32) + tl.dot((p - high.to(tl.float32)).to(tl.float16), v, out_dtype=tl.float32)
    tl.store(OUT + at, out.to(tl.float16), mask=rmask)


@triton.jit
def _long_cross_attention_kernel(Q, QS, K, V, F, OUT, S, KN, eps, scale, npad, H: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """MODE 0 for prompts whose keys do not fit into one tile (more than 256 tokens): the softmax is built up tile by tile."""
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    h = tl.program_id(1)
    cols = tl.arange(0, D)
    at = rows[:, None].to(tl.int64) * (H * D) + h * D + cols[None, :]
    rmask = rows[:, None] < S
    q = tl.load(Q + at, mask=rmask, other=0.0).to(tl.float32)
    q = (q * (1.0 / tl.sqrt(tl.sum(q * q, axis=1) / D + eps))[:, None] * tl.load(QS + cols).to(tl.float32)[None, :]).to(tl.float16)
    top = tl.zeros((BM,), dtype=tl.float32)  # logit of a zero key
    total = tl.zeros((BM,), dtype=tl.float32) + npad
    out = tl.zeros((BM, D), dtype=tl.float32)
    for start in range(0, KN, BN):
        kat = h * KN * D + (start + tl.arange(0, BN))[:, None] * D + cols[None, :]
        k = tl.load(K + kat)
        v = tl.load(V + kat)
        s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale
        m = tl.maximum(tl.max(s, axis=1), top)
        fade = tl.exp(top - m)
        p = tl.exp(s - m[:, None])
        total = total * fade + tl.sum(p, axis=1)
        out = tl.dot(p.to(tl.float16), v, out * fade[:, None], out_dtype=tl.float32)
        top = m
    tl.store(OUT + at, (out / total[:, None]).to(tl.float16), mask=rmask)


@triton.jit
def _modulation_down_kernel(PTR, S, HID, B, K: tl.constexpr, R: tl.constexpr, BR: tl.constexpr):
    """hidden[layer, batch, r] = W1[layer][r] . silu(emb)[batch], fp32"""
    layer = tl.program_id(1)
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.arange(0, K)
    w = tl.load(PTR + layer).to(tl.pointer_type(tl.float16))
    w = tl.load(w + rows[:, None] * K + cols[None, :]).to(tl.float32)
    for b in range(B):
        s = tl.load(S + b * K + cols).to(tl.float32)
        tl.store(HID + (layer * B + b) * R + rows, tl.sum(w * s[None, :], axis=1))


@triton.jit
def _modulation_up_kernel(PTR, HID, ADD, OUT, B, N, R: tl.constexpr, BN: tl.constexpr):
    """out[layer, batch, n] = W2[layer][n] . hidden[layer, batch] + add[batch, n]"""
    layer = tl.program_id(1)
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    cols = tl.arange(0, R)
    mask = rows < N
    w = tl.load(PTR + layer).to(tl.pointer_type(tl.float16))
    w = tl.load(w + rows[:, None] * R + cols[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
    for b in range(B):
        s = tl.load(HID + (layer * B + b) * R + cols)
        y = tl.sum(w * s[None, :], axis=1) + tl.load(ADD + b * N + rows, mask=mask, other=0.0).to(tl.float32)
        tl.store(OUT + (layer * B + b) * N + rows, y.to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def _weighted_sum_kernel(OUT, H0, H1, H2, H3, H4, H5, H6, H7, N, c0, c1, c2, c3, c4, c5, c6, c7, MORE: tl.constexpr, BLOCK: tl.constexpr):
    """out = (out +) c0 * h0 + ... + c7 * h7 in fp32"""
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    x = tl.load(OUT + i, mask=mask, other=0.0) if MORE else tl.zeros((BLOCK,), dtype=tl.float32)
    x += c0 * tl.load(H0 + i, mask=mask, other=0.0).to(tl.float32) + c1 * tl.load(H1 + i, mask=mask, other=0.0).to(tl.float32)
    x += c2 * tl.load(H2 + i, mask=mask, other=0.0).to(tl.float32) + c3 * tl.load(H3 + i, mask=mask, other=0.0).to(tl.float32)
    x += c4 * tl.load(H4 + i, mask=mask, other=0.0).to(tl.float32) + c5 * tl.load(H5 + i, mask=mask, other=0.0).to(tl.float32)
    x += c6 * tl.load(H6 + i, mask=mask, other=0.0).to(tl.float32) + c7 * tl.load(H7 + i, mask=mask, other=0.0).to(tl.float32)
    tl.store(OUT + i, x, mask=mask)


class Launcher:
    """Calls a Triton kernel with plain addresses. Triton's own call checks and hashes every argument again (15-20 us). Here a
    call site is bound once: sizes, constants and the compiled kernel stay, only the addresses change (3-4 us)."""

    def __init__(self, fn, dtypes, **options):
        self.fn, self.dtypes, self.options, self.compiled = fn, dtypes, options, {}

    def bind(self, grid, ints, floats=(), **consts):
        """-> call(stream, address, address, ...)"""
        grid = (*grid, 1, 1)[:3]
        # what Triton compiles in: the constants, and whether an integer is 1 or a multiple of 16
        key = (*consts.values(), *[(i % 16 == 0, i == 1) for i in ints])
        k = self.compiled.get(key)
        if k is None:
            k = self.compiled[key] = self.fn.warmup(*self.dtypes, *ints, *floats, grid=grid, **consts, **self.options)
        run, function, meta, tail = k.run, k.function, k.packed_metadata, (*ints, *floats, *consts.values())
        if function is None:
            k._init_handles()
            function = k.function

        def call(stream, *addresses):
            run(*grid, stream, function, meta, None, None, None, *addresses, *tail)
        return call


_h, _f = torch.float16, torch.float32
res_ln_mod = Launcher(_res_ln_mod_kernel, (_f, _h, _h, _h, _h, _f, _h), num_warps=8)
_cross = [(limit, Launcher(fn, (_h, _h, _h, _h, _f, _h), num_warps=warps, **more), tile) for limit, fn, warps, tile, more in (
    (64, _cross_attention_kernel, 4, 64, {}), (128, _cross_attention_kernel, 4, 32, {}), (256, _cross_attention_kernel, 8, 64, {}),
    (512, _long_cross_attention_kernel, 8, 128, {"num_stages": 1}))]
MAX_WEIGHTED = 256  # prompt weights need all tokens in one tile


def cross_attention(rows, tokens, padding, H, D, eps, mode):
    """The kernel for a prompt of 64, 128, 256 or 512 tokens (tiles measured on an RTX 5090) -> call(stream, q, q scale, k, v, factors, out)"""
    launcher, tile = next((launcher, tile) for limit, launcher, tile in _cross if tokens <= limit)
    long = tokens > MAX_WEIGHTED
    return launcher.bind((-(-rows // tile), H), (rows, tokens), (eps, D ** -0.5, padding), H=H, D=D, BM=tile, BN=64 if long else tokens, **({} if long else {"MODE": mode}))


modulation_down = Launcher(_modulation_down_kernel, (torch.int64, _h, _f), num_warps=4)
modulation_up = Launcher(_modulation_up_kernel, (torch.int64, _f, _h, _h), num_warps=2)


_sums = {t: Launcher(_weighted_sum_kernel, (torch.float32, *[t] * 8), num_warps=4) for t in (torch.float16, torch.bfloat16, torch.float32)}


def weighted_sum(weights, tensors):
    """sum(w * t) in fp32, eight tensors per launch. Weights and addresses travel with the launch: nothing to copy or wait for."""
    first = tensors[0]
    out = torch.empty(first.shape, dtype=torch.float32, device=first.device)
    n, stream = first.numel(), torch.cuda.current_stream().cuda_stream
    for i in range(0, len(tensors), 8):
        c, h = weights[i:i + 8], [t.data_ptr() for t in tensors[i:i + 8]]
        spare = 8 - len(h)  # places without a tensor: weight 0
        _sums[first.dtype].bind((-(-n // 4096),), (n,), (*c, *[0.0] * spare), MORE=i > 0, BLOCK=4096)(stream, out.data_ptr(), *h, *[h[0]] * spare)
    return out
