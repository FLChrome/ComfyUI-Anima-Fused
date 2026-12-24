"""Fast LoRA swaps for Anima.

ComfyUI treats every change of the LoRA set as a new model: with dynamic VRAM it drops all weights from the GPU, copies the
whole model again and merges the LoRAs while the first step runs. On an RTX 5090 that costs about 1.8 s per change, while
the merge itself needs a fraction of that.

This module takes the LoRA patches off the model (so the clean model stays on the GPU) and keeps its own merged copy of the
weights they touch. New LoRAs = new merge from the clean weights already in VRAM. The copy (about 5 GB for Anima 2.9B)
lives in a VBAR of comfy-aimdo, the allocator behind ComfyUI's dynamic VRAM: when another model needs the space, its pages
are taken away like those of any other model, and the affected weights are merged again when they are next used.

Anything unusual (LoRAs on other layers than Linear, weight hooks, quantized weights, changed shapes, dynamic VRAM off) is
left to ComfyUI.
"""
import functools
import logging
import types
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F

import comfy.lora
import comfy.model_management
import comfy.ops
import comfy.patcher_extension
import comfy.utils
from comfy.weight_adapter.lora import LoRAAdapter

from . import lora_batches

try:
    import comfy_aimdo.model_vbar as aimdo_vbar
    import comfy_aimdo.torch as aimdo_torch
except Exception:
    aimdo_vbar = aimdo_torch = None
try:
    from comfy.quant_ops import QuantizedTensor
except Exception:
    QuantizedTensor = ()

CALLBACK_KEY = "anima_fused_loras"
VRAM_FOR_WORK = 6 * 2 ** 30  # on top of the model and its merged copy: sampling, text encoder, VAE, desktop
_STORES = weakref.WeakKeyDictionary()  # base model -> _Store


class _Store:
    """Merged weights of ONE LoRA set for one base model. A different set takes over the same memory."""

    def __init__(self, device, size):
        self.device = device
        self.vbar = aimdo_vbar.ModelVBAR(size, device.index)  # address space only; pages are filled on use
        self.slots = {}  # key -> (allocation, tensor on it)
        self.signatures = {}  # key -> pages the current content was written to
        self.bias = {}
        self.uploaded = None  # LoRA tensors in VRAM while a new set is being merged
        self.owner = None  # (LoRA set, state of the clean weights) the content belongs to
        self.version = 0  # grows whenever a slot gets new content: step.py keeps the slots' addresses
        self.clean_uuid = uuid.uuid4()  # one id for "no LoRAs attached", so ComfyUI keeps the clean model loaded

    def slot(self, key, weight, dtype):
        hit = self.slots.get(key)
        if hit is None:
            alloc = self.vbar.alloc(weight.numel() * dtype.itemsize)
            with torch.inference_mode(False):  # a normal tensor can be filled inside and outside inference mode
                hit = self.slots[key] = (alloc, aimdo_torch.aimdo_to_tensor(alloc, self.device).view(dtype).view(weight.shape))
        return hit

    def free(self):
        self.version += 1
        self.signatures, self.bias, self.owner, self.uploaded = {}, {}, None, None
        self.vbar.free_memory(self.vbar.loaded_size())


def _run_dtype(module):
    """The dtype ComfyUI runs this layer in (the file may hold another one)."""
    return getattr(module, "weight_comfy_model_dtype", None) or module.weight.dtype


def _fits(p, weight):
    """False for a LoRA made for another layer size: ComfyUI logs and skips those, so they are left to it."""
    up, down = p[1].weights[0], p[1].weights[1]
    return (up.shape[0] == weight.shape[0] and up.flatten(1).shape[1] == down.shape[0]
            and down.flatten(1).shape[1] == weight.flatten(1).shape[1])


def _is_plain(p):
    strength, value, strength_model, offset, function = p
    return (isinstance(value, LoRAAdapter) and strength_model == 1.0 and offset is None and function is None
            and value.weights[3] is None and value.weights[4] is None and value.weights[5] is None)


_STAGING = []  # two pinned buffers, made on first use
STAGING_BYTES = 32 * 2 ** 20


@torch.inference_mode()
def upload(tensors, device):
    """Copy many small CPU tensors to the GPU in a few big transfers. -> {id(tensor): tensor on the GPU}

    A LoRA is hundreds of small tensors; sending them one by one from file-backed memory wastes most of the time."""
    todo, offset = [], 0
    for t in tensors:
        if t.device.type == "cpu" and t.is_contiguous() and t.numel():
            n = t.numel() * t.element_size()
            todo.append((t, offset, n))
            offset = (offset + n + 63) & ~63
    if not todo:
        return {}
    if not _STAGING:
        _STAGING.extend(torch.empty(STAGING_BYTES, dtype=torch.uint8, pin_memory=True) for _ in range(2))
    target = torch.empty(offset, dtype=torch.uint8, device=device)
    pieces = []  # (source bytes, position in target), no piece larger than a buffer
    for t, at, n in todo:
        raw = t.detach().view(-1).view(torch.uint8)
        pieces += [(raw[i:i + STAGING_BYTES], at + i) for i in range(0, n, STAGING_BYTES)]
    events, side, i = [None, None], 0, 0
    with ThreadPoolExecutor(4) as pool:
        while i < len(pieces):
            start, j = pieces[i][1], i
            while j < len(pieces) and pieces[j][1] + pieces[j][0].numel() - start <= STAGING_BYTES:
                j += 1
            buf, group = _STAGING[side], pieces[i:j]
            if events[side] is not None:
                events[side].synchronize()  # the GPU may still be reading this buffer

            def fill(part):
                with torch.inference_mode():  # per thread: the pool's threads do not inherit it
                    for src, at in part:
                        buf[at - start:at - start + src.numel()].copy_(src)

            step = max(1, len(group) // 4 + 1)
            list(pool.map(fill, [group[k:k + step] for k in range(0, len(group), step)]))
            end = group[-1][1] + group[-1][0].numel()
            target[start:end].copy_(buf[:end - start], non_blocking=True)
            events[side] = torch.cuda.Event()
            events[side].record()
            side, i = 1 - side, j
    for e in events:
        if e is not None:
            e.synchronize()  # the buffers are shared: never leave with a transfer in flight
    return {id(t): target[at:at + n].view(t.dtype).view(t.shape) for t, at, n in todo}


def merge_weight(weight, patches, key, uploaded=None):
    """fp32 result of `weight` with all `patches`. Ordinary LoRAs of one weight become a single matmul."""
    base = weight.to(torch.float32)
    if base is weight:
        base = base.clone()
    if not all(_is_plain(p) for p in patches):
        return comfy.lora.calculate_weight(patches, base, key, intermediate_dtype=torch.float32)
    uploaded = uploaded or {}
    ups, downs = [], []
    for strength, value, *_ in patches:
        up, down, alpha = value.weights[0], value.weights[1], value.weights[2]
        scale = strength * (alpha / down.shape[0] if alpha is not None else 1.0)
        if scale == 0:
            continue
        # two steps on purpose: .to(device, dtype) in one call converts on the CPU first and then sends twice the bytes
        ups.append(uploaded.get(id(up), up).to(base.device).to(torch.float32).flatten(1) * scale)
        downs.append(uploaded.get(id(down), down).to(base.device).to(torch.float32).flatten(1))
    if not ups:
        return base
    up = ups[0] if len(ups) == 1 else torch.cat(ups, 1)
    down = downs[0] if len(downs) == 1 else torch.cat(downs, 0)
    return base.addmm_(up, down)


class LoraSet:
    """The patches one fused model carries, by weight key."""

    def __init__(self, model, patches, patches_uuid, modules):
        self.id = patches_uuid  # ComfyUI's own id of this exact set of patches: survives a re-run of the nodes
        self.model = weakref.ref(model)
        self.patches = patches
        self.modules = modules  # key -> layer

    def _begin(self, store, device, x):
        """First use of a new set: bring all LoRAs to the GPU and merge every ordinary layer in batches. What is left (LoKr and the
        like, layers without VRAM) is merged one by one when it is used."""
        plain = {k: all(_is_plain(p) for p in ps) for k, ps in self.patches.items()}
        tensors = [t for k, ps in self.patches.items() for p in ps if _is_plain(p) for t in p[1].weights[:2]]
        try:
            try:
                store.uploaded = lora_batches.read(tensors, device)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception:
                logging.exception("[Anima Fused Blocks] could not read the LoRA files directly, using the normal way")
                store.uploaded = {}
            store.uploaded.update(upload([t for t in tensors if id(t) not in store.uploaded], device))
            lora_batches.merge_all([(k, self.modules[k], ps) for k, ps in self.patches.items() if plain[k]], store, store.uploaded, _run_dtype, x)
        except torch.cuda.OutOfMemoryError:
            logging.warning("[Anima Fused Blocks] not enough VRAM to merge the LoRAs in batches, merging one by one")
            store.uploaded = {}

    def store(self):
        return _STORES[self.model()]

    def owner(self):
        return self.id, getattr(self.model(), "current_weight_patches_uuid", None)

    def get(self, key, module, x):
        """-> (merged weight, bias, allocation to unpin after use or None)"""
        store, owner = self.store(), self.owner()
        if store.owner != owner:
            store.owner, store.signatures, store.bias, store.uploaded = owner, {}, {}, None
            store.version += 1
            self._begin(store, x.device, x)
            self._finish(store)
        alloc, merged = store.slot(key, module.weight, _run_dtype(module))
        signature = aimdo_vbar.vbar_fault(alloc)  # None = no VRAM left for it: merge into a temporary tensor instead
        if signature is not None and aimdo_vbar.vbar_signature_compare(signature, store.signatures.get(key)):
            return merged, store.bias[key], alloc
        try:
            with torch.no_grad(), comfy.ops.CastBiasWeightContext(module, x, dtype=merged.dtype, offloadable=True) as (weight, bias):
                new = merge_weight(weight, self.patches[key], key, store.uploaded)
                bias = None if bias is None else bias.clone()
                if signature is None:
                    return new.to(merged.dtype), bias, None
                merged.copy_(new)
        except BaseException:
            if signature is not None:
                aimdo_vbar.vbar_unpin(alloc)
            raise
        store.signatures[key], store.bias[key] = signature, bias
        store.version += 1
        self._finish(store)
        return merged, bias, alloc

    def _finish(self, store):
        if len(store.signatures) == len(self.patches):
            store.uploaded = {}  # all merged: free that VRAM (single weights that get evicted later come from RAM)


def _merged_forward(module, loras, key, fp16_linear, x):
    comfy.ops.run_every_op()
    weight, bias, alloc = loras.get(key, module, x)
    try:
        if weight.dtype != x.dtype:
            weight = weight.to(x.dtype)
            bias = None if bias is None else bias.to(x.dtype)
        if (fp16_linear is not None and x.dtype == torch.float16 and x.is_cuda
                and getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)):
            return fp16_linear(x, weight, bias)
        return F.linear(x, weight, bias)
    finally:
        aimdo_vbar.vbar_unpin(alloc)


def take_loras(m, fp16_linear=None):
    """Move the LoRA patches of the cloned patcher `m` into our own merge. Returns (weights taken, reason if none)."""
    patches = {k: v for k, v in m.patches.items() if v}
    if not patches:
        return 0, None
    if aimdo_vbar is None or not m.is_dynamic() or m.load_device.type != "cuda":
        return 0, "dynamic VRAM is off"
    if m.weight_wrapper_patches or getattr(m, "hook_patches", None) or getattr(m, "forced_hooks", None):
        return 0, "weight hooks are in use"
    modules, size = {}, 0
    for key, plist in patches.items():
        path, _, name = key.rpartition(".")
        if name != "weight" or not path.startswith("diffusion_model."):
            return 0, f"{key} is not a layer weight"
        try:
            module = comfy.utils.get_attr(m.model, path)
        except AttributeError:
            return 0, f"{key} not found"
        weight = getattr(module, "weight", None)
        if not isinstance(module, torch.nn.Linear) or not hasattr(module, "comfy_cast_weights"):
            return 0, f"{key} is not a linear layer"
        if isinstance(weight, QuantizedTensor) or getattr(module, "weight_function", None) or getattr(module, "bias_function", None):
            return 0, f"{key} is quantized or hooked"
        if f"{path}.forward" in m.object_patches:
            return 0, f"{path} is already patched by another node"
        if any(_is_plain(p) and not _fits(p, weight) for p in plist):
            return 0, f"a LoRA does not fit {key}"
        if comfy.lora.calculate_shape(plist, weight, key) != weight.shape:
            return 0, f"{key} changes its shape"
        modules[key] = (path, module)
        size += weight.numel() * _run_dtype(module).itemsize
    if comfy.model_management.get_total_memory(m.load_device) < m.model_size() + size + VRAM_FOR_WORK:
        return 0, "not enough VRAM for a second copy of the merged weights"
    store = _STORES.get(m.model)
    if store is None:
        store = _STORES[m.model] = _Store(m.load_device, m.model_size() * 4)
    loras = LoraSet(m.model, patches, m.patches_uuid, {key: module for key, (_, module) in modules.items()})
    for key, (path, module) in modules.items():
        m.add_object_patch(f"{path}.forward", functools.partial(_merged_forward, module, loras, key, fp16_linear))
    m.patches = {}
    m.patches_uuid = store.clean_uuid
    events = comfy.patcher_extension.CallbacksMP
    for event in (events.ON_LOAD, events.ON_DETACH, events.ON_CLEANUP):
        m.remove_callbacks_with_key(event, CALLBACK_KEY)
    m.add_callback_with_key(events.ON_CLEANUP, CALLBACK_KEY, _on_cleanup)
    m.add_callback_with_key(events.ON_LOAD, CALLBACK_KEY, _on_load)
    m.add_callback_with_key(events.ON_DETACH, CALLBACK_KEY, _on_detach)
    show_loras_to_others(m)
    return len(modules), None


def _on_load(patcher, *_):
    store = _STORES.get(patcher.model)
    if store is not None:
        store.vbar.prioritize()


def _on_cleanup(patcher, *_):
    store = _STORES.get(patcher.model)
    if store is not None and store.uploaded:
        store.uploaded = {}  # a LoRA for a layer that never ran would otherwise keep all LoRAs in VRAM


def give_back_loras(patcher):
    """Undo take_loras on a clone that sits on another copy of the model: ComfyUI merges there."""
    restored = False
    for path, patch in list(patcher.object_patches.items()):
        if isinstance(patch, functools.partial) and patch.func is _merged_forward:
            module, loras, key, fp16_linear = patch.args
            del patcher.object_patches[path]
            if fp16_linear is not None and path.startswith("diffusion_model.blocks."):  # keep the fast matmul there
                from .fused import fast_linear_forward
                patcher.object_patches[path] = types.MethodType(fast_linear_forward, module)
            patcher.patches[key] = list(loras.patches[key]) + list(patcher.patches.get(key, []))
            restored = True
    if restored:
        patcher.patches_uuid = uuid.uuid4()
    return restored


def has_loras(patcher):
    return any(isinstance(p, functools.partial) and p.func is _merged_forward for p in patcher.object_patches.values())


def _with_native_loras(patcher):
    native = patcher.clone()
    give_back_loras(native)
    return native


def show_loras_to_others(patcher):
    """Nodes that merge or save models read the patches from the patcher. Let them find our LoRAs there."""
    ref = weakref.ref(patcher)  # no strong reference: the patcher must still be freed as usual
    cls = type(patcher)

    def get_key_patches(filter_prefix=None):
        return cls.get_key_patches(_with_native_loras(ref()), filter_prefix)

    def state_dict_for_saving(*args, **kwargs):
        return cls.state_dict_for_saving(_with_native_loras(ref()), *args, **kwargs)

    def add_patches(patches, strength_patch=1.0, strength_model=1.0):
        if strength_model != 1.0:  # scales "weights + LoRAs": only right if ComfyUI has the LoRAs
            give_back_loras(ref())
        return cls.add_patches(ref(), patches, strength_patch, strength_model)

    patcher.get_key_patches = get_key_patches
    patcher.state_dict_for_saving = state_dict_for_saving
    patcher.add_patches = add_patches


def _on_detach(patcher, unpatch_all):
    store = _STORES.get(patcher.model)
    if store is not None and unpatch_all:  # False = ComfyUI only re-registers the model before a run
        store.free()
