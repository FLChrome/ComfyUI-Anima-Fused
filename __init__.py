"""Anima Fused Blocks: faster Anima sampling via fused Triton kernels. See fused.py for details."""
import functools
import logging
import types

try:
    from .fused import fused_block_forward, linear_patch_targets
    from .fused import _HAS_CK_FP16, _fp16_linear, lean_export, fast_linear_forward, forget_step, kernel_ready
    import comfy.patcher_extension
    import comfy.utils
    from .fast_lora import _merged_forward, give_back_loras, has_loras, show_loras_to_others, take_loras
    from comfy.ldm.cosmos.predict2 import Block
    from .step import Step
    from . import sampler
    _IMPORT_ERROR = None
except Exception as e:  # Triton missing or broken: node passes the model through
    fused_block_forward = linear_patch_targets = Block = _HAS_CK_FP16 = _fp16_linear = lean_export = _merged_forward = take_loras = None
    _IMPORT_ERROR = e


def _foreign_patch(m, path, own):
    """True if another node already patched this method (our own earlier patch does not count)."""
    prev = m.object_patches.get(path)
    return prev is not None and getattr(prev, "__func__", None) is not own


def _lean_forward(executor, *args, **kwargs):
    try:
        with lean_export():
            return executor(*args, **kwargs)
    finally:
        forget_step()


def _on_clone(old, new):
    """A clone on another copy of the model (LoRA hooks, torch.compile, multi-GPU): our methods must use ITS layers."""
    if new.model is old.model:
        if has_loras(new):
            show_loras_to_others(new)
        return
    give_back_loras(new)
    had_step = False
    for path, patch in list(new.object_patches.items()):
        func = getattr(patch, "__func__", None)
        if func in (fused_block_forward, fast_linear_forward):
            new.object_patches[path] = types.MethodType(func, comfy.utils.get_attr(new.model, path.rpartition(".")[0]))
        elif isinstance(patch, Step) or func is Step.forward:
            del new.object_patches[path]
            had_step = True
    if had_step:
        _attach_step(new, new.model.diffusion_model)


def _attach_step(m, dm, keep_pace=True):
    """The fast loop over all blocks (step.py)."""
    step = Step(m.model, dm, fused_block_forward, (_merged_forward, fast_linear_forward))
    m.add_object_patch("diffusion_model._forward", step.forward)
    for i in range(len(dm.blocks)):
        m.add_object_patch(f"diffusion_model.blocks.{i}._fused_step", step)
    if keep_pace:
        kind = comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE
        m.remove_wrappers_with_key(kind, "anima_fused")
        m.add_wrapper_with_key(kind, "anima_fused", sampler.wrapper)
    events = comfy.patcher_extension.CallbacksMP
    for event, call in ((events.ON_PRE_RUN, lambda *_: step.new_run()), (events.ON_CLEANUP, lambda *_: step.forget())):
        m.remove_callbacks_with_key(event, "anima_step")
        m.add_callback_with_key(event, "anima_step", call)
    return step


class AnimaFusedBlocks:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "enabled": ("BOOLEAN", {"default": True}),
                             "fast_fp16_gemm": ("BOOLEAN", {"default": True,
                                                            "tooltip": "Route the block's linear layers through comfy_kitchen's fp16 GEMM (needs --fast fp16_accumulation)"})},
                "optional": {"fast_lora": ("BOOLEAN", {"default": True,
                                                       "tooltip": "Merge LoRAs from the clean weights in VRAM instead of reloading the whole model "
                                                                  "whenever a LoRA or its strength changes. Uses about 5 GB more VRAM. "
                                                                  "Put this node after all LoRA loaders."}),
                             "fast_step": ("BOOLEAN", {"default": True, "tooltip": "Run all blocks in one loop with direct kernel calls"}),
                             "keep_pace": ("BOOLEAN", {"default": True, "tooltip": "res_multistep: do not wait for the GPU in every step"})}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "advanced/model"
    DESCRIPTION = ("Runs all of Anima's blocks in one loop of custom GPU kernels and merges LoRAs on the GPU. About 1.3x faster at 1024x1024 on an RTX 5090, more at smaller sizes. "
                   "Put it after all LoRA loaders and model patches, before Spectrum and the sampler.")

    def patch(self, model, enabled, fast_fp16_gemm=True, fast_lora=True, fast_step=True, keep_pace=True):
        if not enabled:
            return (model,)
        if _IMPORT_ERROR is not None:
            logging.warning(f"[Anima Fused Blocks] disabled, import failed: {_IMPORT_ERROR}")
            return (model,)
        dm = model.get_model_object("diffusion_model")
        blocks = getattr(dm, "blocks", None)
        if not blocks or not isinstance(blocks[0], Block):
            logging.warning("[Anima Fused Blocks] not an Anima/Cosmos-Predict2 model; passing through")
            return (model,)
        if model.load_device.type != "cuda" or not kernel_ready(model.load_device, blocks[0].layer_norm_self_attn.normalized_shape[-1]):
            logging.warning("[Anima Fused Blocks] kernel not available; passing through")
            return (model,)
        m = model.clone()
        if fast_lora:
            n_lora, why = take_loras(m, _fp16_linear if fast_fp16_gemm and _HAS_CK_FP16 else None)
            if why:
                logging.info(f"[Anima Fused Blocks] LoRAs stay with ComfyUI: {why}")
            elif n_lora:
                logging.info(f"[Anima Fused Blocks] fast LoRA merge for {n_lora} weights")
        clone_event = comfy.patcher_extension.CallbacksMP.ON_CLONE
        m.remove_callbacks_with_key(clone_event, "anima_fused")
        m.add_callback_with_key(clone_event, "anima_fused", _on_clone)
        forward_event = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
        m.remove_wrappers_with_key(forward_event, "anima_fused")
        m.add_wrapper_with_key(forward_event, "anima_fused", _lean_forward)
        n_blk = n_lin = n_skip = 0
        for i, blk in enumerate(blocks):
            path = f"diffusion_model.blocks.{i}.forward"
            if _foreign_patch(m, path, fused_block_forward):  # another node already replaced it: leave that one working
                n_skip += 1
                continue
            m.add_object_patch(path, types.MethodType(fused_block_forward, blk))
            n_blk += 1
        if fast_fp16_gemm:
            for path, fn in linear_patch_targets(dm):
                prev = m.object_patches.get(path)
                if isinstance(prev, functools.partial) and prev.func is _merged_forward:  # LoRA layer: has the fast matmul already
                    continue
                if _foreign_patch(m, path, fn.__func__):
                    n_skip += 1
                    continue
                m.add_object_patch(path, fn)
                n_lin += 1
        logging.info(f"[Anima Fused Blocks] patched {n_blk} blocks, {n_lin} linears")
        if fast_step and fast_fp16_gemm and n_blk == len(blocks) and not _foreign_patch(m, "diffusion_model._forward", Step.forward):
            m.fused_step = _attach_step(m, dm, keep_pace)
        if n_skip:
            logging.warning(f"[Anima Fused Blocks] left {n_skip} modules alone: another node had already patched them")
        return (m,)


NODE_CLASS_MAPPINGS = {"AnimaFusedBlocks": AnimaFusedBlocks}
NODE_DISPLAY_NAME_MAPPINGS = {"AnimaFusedBlocks": "Anima Fused Blocks"}
