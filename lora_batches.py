"""The two slow parts of a LoRA change, done in bulk.

Reading: a LoRA file is hundreds of small tensors that lie next to each other. ComfyUI remembers where each one sits in its file, so the
whole stretch goes to the GPU with one native read instead of one page fault after the other (12 instead of 6 GB/s).

Merging: an Anima LoRA changes 400 layers, but only four different shapes. Layers of one shape are merged together with one batched
matmul: 25 launches instead of 400, the same fp32 arithmetic.
"""
import collections
import functools
import logging

import torch

import comfy.ops

try:
    import comfy_aimdo.host_buffer as host_buffer
    import comfy_aimdo.model_vbar as aimdo_vbar
except Exception:
    host_buffer = aimdo_vbar = None

BATCH_BYTES = 768 * 2 ** 20  # fp32 weights merged at once
MAX_GAP = 2 ** 20  # unused bytes between two tensors that are still read along


def _in_file(t):
    """Where this tensor sits in its file, or None if it is not (all of) what ComfyUI mapped."""
    info = getattr(t.untyped_storage(), "_comfy_tensor_file_slice", None)
    if (info is None or info.file_ref is None or t.device.type != "cpu" or t.storage_offset() != 0 or not t.is_contiguous() or t.numel() * t.element_size() != info.size
            or info.size == 0 or info.offset % t.element_size()):
        return None
    return info


@torch.inference_mode()
def read(tensors, device):
    """-> {id(tensor): the same tensor on the GPU} for all tensors that are still backed by their file. The rest is left out."""
    if not hasattr(host_buffer, "read_file_to_device"):
        return {}
    files = collections.defaultdict(list)
    for t in tensors:
        info = _in_file(t)
        if info is not None:
            files[id(info.lock)].append((info.offset, info.size, info.file_ref, t))
    result, stream = {}, torch.cuda.current_stream(device).cuda_stream
    for parts in files.values():
        parts.sort(key=lambda p: p[0])
        runs = [[parts[0]]]
        for p in parts[1:]:
            last = runs[-1][-1]
            if p[0] - (last[0] + last[1]) > MAX_GAP:
                runs.append([p])
            else:
                runs[-1].append(p)
        for run in runs:
            start = run[0][0] & ~63
            size = max(o + n for o, n, _, _ in run) - start
            target = torch.empty(size, dtype=torch.uint8, device=device)
            host_buffer.read_file_to_device(run[0][2], start, size, stream, target.data_ptr(), device.index, mark_cold=False)
            for offset, n, _, t in run:
                result[id(t)] = target[offset - start:offset - start + n].view(t.dtype).view(t.shape)
    return result


def _strength(patch):
    strength, value = patch[0], patch[1]
    down, alpha = value.weights[1], value.weights[2]
    return strength * (float(alpha) / down.shape[0] if alpha is not None else 1.0)


@torch.inference_mode()
def merge_all(todo, store, uploaded, run_dtype, probe):
    """Merge many weights at once. todo: [(key, module, patches)], all of them ordinary LoRAs on Linear layers.

    Fills the slots of `store` and records them as done. A weight that has no VRAM is skipped: it is merged on use, as before."""
    groups = collections.defaultdict(list)
    for key, module, patches in todo:
        live = [p for p in patches if _strength(p) != 0]
        ranks = tuple(p[1].weights[1].shape[0] for p in live)
        groups[tuple(module.weight.shape), ranks].append((key, module, live))
    for (shape, ranks), items in groups.items():
        n = max(1, BATCH_BYTES // (shape[0] * shape[1] * 4))
        for i in range(0, len(items), n):
            _merge(items[i:i + n], ranks, store, uploaded, run_dtype, probe)


def _merge(items, ranks, store, uploaded, run_dtype, probe):
    pinned, contexts, clean = [], [], []
    try:
        for key, module, live in items:
            alloc, slot = store.slot(key, module.weight, run_dtype(module))
            signature = aimdo_vbar.vbar_fault(alloc)
            if signature is None:
                continue
            pinned.append((key, alloc, slot, signature, live))
            context = comfy.ops.CastBiasWeightContext(module, probe, dtype=slot.dtype, offloadable=True)
            weight, bias = context.__enter__()
            contexts.append(context)
            clean.append((weight, None if bias is None else bias.clone()))
        if not pinned:
            return
        device = clean[0][0].device
        on_gpu = lambda t: uploaded.get(id(t), t).to(device)
        merged = torch.stack([w for w, _ in clean]).to(torch.float32)
        if ranks:
            up, down = [], []
            for j in range(len(ranks)):
                patches = [p[4][j] for p in pinned]
                scale = torch.tensor([_strength(p) for p in patches], dtype=torch.float32).pin_memory().to(device, non_blocking=True)
                up.append(torch.stack([on_gpu(p[1].weights[0]).flatten(1) for p in patches]).to(torch.float32) * scale.view(-1, 1, 1))
                down.append(torch.stack([on_gpu(p[1].weights[1]).flatten(1) for p in patches]).to(torch.float32))
            merged.baddbmm_(torch.cat(up, 2) if len(up) > 1 else up[0], torch.cat(down, 1) if len(down) > 1 else down[0])
        torch._foreach_copy_([p[2] for p in pinned], list(merged.unbind()))
        for (key, _, _, signature, _), (_, bias) in zip(pinned, clean):
            store.signatures[key], store.bias[key] = signature, bias
    finally:
        for release in [functools.partial(c.__exit__, None, None, None) for c in contexts] + [functools.partial(aimdo_vbar.vbar_unpin, p[1]) for p in pinned]:
            try:
                release()
            except Exception:  # the others still have to be released
                logging.exception("[Anima Fused Blocks] could not release a weight")
