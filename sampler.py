"""res_multistep without waiting for the GPU in every step.

ComfyUI's version asks "is the next sigma 0?" with a value that lives on the GPU. The answer comes back only when all work queued
so far is done, so the GPU runs dry in every step and then waits until Python has prepared the next one (4-5 ms on an RTX 5090).
Here the question is answered for all steps before the first one. Every calculation is the same, so are the bits.

Nodes on the way ask too: Spectrum reads the noise level of every step to find out which step it is. `Known` answers such
questions from a copy in normal memory; for every calculation the tensor on the GPU is used as before.
"""
import hashlib
import inspect

import torch

import comfy.k_diffusion.sampling as sampling

KNOWN = {"0dae37f5e417882b"}  # the versions of ComfyUI's res_multistep this copy stands for; any other one is left alone


def _fingerprint():
    try:
        return hashlib.sha256("\n".join(line.rstrip() for line in inspect.getsource(sampling.res_multistep).splitlines()).encode()).hexdigest()[:16]
    except Exception:
        return None


class Known(torch.Tensor):
    """A small tensor on the GPU whose values Python knows as well (`copy`). Reading it (item, float, bool, tolist, cpu) does not
    wait for the GPU. Whatever is computed only from known tensors stays known; mixed with others it is a normal tensor."""

    ASK = {torch.Tensor.item, torch.Tensor.tolist, torch.Tensor.__bool__, torch.Tensor.__float__, torch.Tensor.__int__, torch.Tensor.cpu, torch.Tensor.numpy}

    RANDOM = {"randn_like", "rand_like", "randint_like", "bernoulli", "normal", "multinomial", "poisson"}
    CHANGES = {"__setitem__", "__iadd__", "__isub__", "__imul__", "__itruediv__", "__ifloordiv__", "__ipow__", "__imod__"}

    @staticmethod
    def make(tensor, copy):
        t = tensor.as_subclass(Known)
        t.copy_in_ram = copy
        return t

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs, known = kwargs or {}, True

        def split(x):
            nonlocal known
            if isinstance(x, Known) and getattr(x, "copy_in_ram", None) is not None:
                return x.as_subclass(torch.Tensor), x.copy_in_ram
            if isinstance(x, torch.Tensor):
                known = False
                return x.as_subclass(torch.Tensor) if isinstance(x, Known) else x, None
            if isinstance(x, (list, tuple)) and any(isinstance(y, torch.Tensor) for y in x):
                pairs = [split(y) for y in x]
                return type(x)(a for a, _ in pairs), type(x)(b for _, b in pairs)
            return x, x

        with torch._C.DisableTorchFunctionSubclass():
            pairs = [split(a) for a in args]
            named = {k: split(v) for k, v in kwargs.items()}
            if known and func in cls.ASK:
                return func(*(b for _, b in pairs), **{k: b for k, (_, b) in named.items()})
            out = func(*(a for a, _ in pairs), **{k: a for k, (a, _) in named.items()})
            name = getattr(func, "__name__", "")
            if name in cls.CHANGES or (name.endswith("_") and not name.endswith("__")):  # changed in place: the copy is no longer true
                for a in (*args, *kwargs.values()):
                    if isinstance(a, Known):
                        a.copy_in_ram = None
                return out
            if known and name not in cls.RANDOM and type(out) is torch.Tensor and out.is_cuda and out.numel() <= 64:
                try:
                    copy = func(*(b for _, b in pairs), **{k: b for k, (_, b) in named.items() if k != "device"})
                    if type(copy) is torch.Tensor and copy.shape == out.shape and copy.dtype == out.dtype:
                        return cls.make(out, copy.cpu())
                except Exception:
                    pass  # then it is a normal tensor from here on
            return out


@torch.no_grad()
def res_multistep(model, x, sigmas, extra_args=None, callback=None, disable=None, s_noise=1., noise_sampler=None):
    """comfy.k_diffusion.sampling.res_multistep for eta = 0 and cfg_pp = False."""
    extra_args = {} if extra_args is None else extra_args
    in_ram = sigmas.cpu()
    last = (in_ram == 0).tolist()
    s_in = x.new_ones([x.shape[0]])
    sigma_fn = lambda t: t.neg().exp()
    t_fn = lambda sigma: sigma.log().neg()
    phi1_fn = lambda t: torch.expm1(t) / t
    phi2_fn = lambda t: (phi1_fn(t) - 1.0) / t
    old_sigma_down = old_denoised = None
    for i in sampling.trange(len(sigmas) - 1, disable=disable):
        denoised = model(x, Known.make(sigmas[i] * s_in, in_ram[i].repeat(x.shape[0])), **extra_args)
        sigma_down = sigmas[i + 1]
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": denoised})
        if last[i + 1] or old_denoised is None:
            d = sampling.to_d(x, sigmas[i], denoised)
            x = x + d * (sigma_down - sigmas[i])
        else:
            t, t_old, t_next, t_prev = t_fn(sigmas[i]), t_fn(old_sigma_down), t_fn(sigma_down), t_fn(sigmas[i - 1])
            h = t_next - t
            c2 = (t_prev - t_old) / h
            phi1_val, phi2_val = phi1_fn(-h), phi2_fn(-h)
            b1 = torch.nan_to_num(phi1_val - phi2_val / c2, nan=0.0)
            b2 = torch.nan_to_num(phi2_val / c2, nan=0.0)
            x = sigma_fn(h) * x + h * (b1 * denoised + b2 * old_denoised)
        old_denoised, old_sigma_down = denoised, sigma_down
    return x


def wrapper(executor, *args, **kwargs):
    """SAMPLER_SAMPLE wrapper: swaps the sampler function for the length of one run."""
    sampler = executor.class_obj
    if getattr(sampler, "sampler_function", None) is not sampling.sample_res_multistep or _fingerprint() not in KNOWN:
        return executor(*args, **kwargs)
    sampler.sampler_function = res_multistep
    try:
        return executor(*args, **kwargs)
    finally:
        sampler.sampler_function = sampling.sample_res_multistep
