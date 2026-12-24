"""Less Python between GPU kernels.

One Anima step launches about 1,900 kernels. With guidance off, or below 1024x1024, the GPU finishes them faster than Python
can queue them and waits (measured on an RTX 5090: 76 ms of work in a 137 ms step). Nothing here changes the maths: the same
kernels run on the same data, only the way to them is shorter. Every shortcut falls back to the normal route if comfy_kitchen
looks different from what is expected.
"""
import types
from contextlib import contextmanager

import torch

try:
    import comfy_kitchen
    import comfy_kitchen.backends.cuda as ck_cuda
except Exception:
    comfy_kitchen = ck_cuda = None

_to_dlpack = getattr(torch._C, "_to_dlpack", None)


def _original_export(fn):
    """comfy_kitchen's own exporter. Some node packs wrap it with checks for several GPUs."""
    seen = set()
    while fn is not None and id(fn) not in seen:
        seen.add(id(fn))
        if getattr(fn, "__module__", "").startswith("comfy_kitchen"):
            return fn
        inner = [c.cell_contents for c in (getattr(fn, "__closure__", None) or ()) if isinstance(c.cell_contents, types.FunctionType)]
        fn = next((f for f in inner if f.__name__ == "_wrap_for_dlpack"), None)
    return None


@contextmanager
def lean_export():
    """While active, tensors go to comfy_kitchen's kernels without per-call device checks. Only with a single visible GPU,
    where those checks cannot find anything."""
    current = getattr(ck_cuda, "_wrap_for_dlpack", None)
    original = _original_export(current) if current is not None and _to_dlpack is not None and torch.cuda.device_count() == 1 else None
    if original is None:
        yield
        return

    def export(tensor):
        if type(tensor) is torch.Tensor and tensor.is_cuda and not tensor.requires_grad:
            return _to_dlpack(tensor)
        return original(tensor)

    ck_cuda._wrap_for_dlpack = export
    try:
        yield
    finally:
        ck_cuda._wrap_for_dlpack = current


def direct_fp16_linear():
    """comfy_kitchen.fp16_linear without the backend search on every call."""
    public = getattr(comfy_kitchen, "fp16_linear", None)
    backend, fills = getattr(ck_cuda, "fp16_linear", None), getattr(comfy_kitchen, "_fp16_linear_fills_gpu", None)
    if public is None or backend is None or fills is None:
        return public
    big = {}

    def fp16_linear(x, weight, bias=None):
        shape = (x.shape[:-1].numel(), weight.shape)
        use = big.get(shape)
        if use is None:
            use = big[shape] = bool(fills(shape[0], weight.shape[0], weight.shape[1]))
        return backend(x, weight, bias) if use else torch.nn.functional.linear(x, weight, bias)

    return fp16_linear
