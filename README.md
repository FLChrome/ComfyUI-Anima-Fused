<p align="center"><img src="assets/banner.jpg" alt="Anima Fused: faster, cleaner Anima in ComfyUI" width="100%"></p>

<p align="center">
  <img src="https://img.shields.io/badge/ComfyUI-custom_node-33c7ff" alt="ComfyUI custom node">
  <img src="https://img.shields.io/badge/models-Anima_2B_%7C_2.9B-1b2530" alt="Models: Anima 2B and Anima 2.9B">
  <img src="https://img.shields.io/badge/tested_on-RTX_5090_%7C_4080_SUPER-1b2530" alt="Tested on RTX 5090 and RTX 4080 SUPER">
  <img src="https://img.shields.io/badge/license-GPL--3.0-1b2530" alt="License: GPL-3.0">
</p>

**Anima Fused** makes Anima up to **2.7× faster** in ComfyUI, and up to **3.4× faster** right after a LoRA change. It works
with both the original **Anima (2B)** and **Anima 2.9B**.

Those are the best cases, at 512×512. From 1024×1024 up it is a steady **1.3× faster**. It is one node: no retraining, no new model files, and one switch to turn it off.

<p align="center"><img src="assets/gallery.jpg" alt="Six images made with Anima 2.9B Aesthetic and Anima Fused" width="100%"></p>
<p align="center"><sub>Anima 2.9B Aesthetic, no LoRAs, 1536×864, 30 steps. About 3.9 seconds each on an RTX 5090.</sub></p>

## Speed

<p align="center"><img src="assets/speed.jpg" alt="Seconds per image with and without Anima Fused" width="100%"></p>

### Anima 2.9B

| Seconds per image | ComfyUI | Anima Fused | |
|---|---|---|---|
| 512×512 | 2.25 | 0.83 | **2.7×** |
| 768×768 | 2.21 | 1.50 | **1.5×** |
| 1024×1024 | 3.36 | 2.63 | **1.3×** |
| 896×1408 | 4.12 | 3.19 | **1.3×** |
| 1536×864, 30 steps | 5.16 | 3.89 | **1.3×** |
| 1280×1280 | 5.42 | 4.17 | **1.3×** |
| 1536×1536 | 8.14 | 6.27 | **1.3×** |
| 512×512, new LoRA settings every image | 3.99 | 1.16 | **3.4×** |
| 768×768, new LoRA settings every image | 3.96 | 1.83 | **2.2×** |
| 1024×1024, new LoRA settings every image | 5.02 | 2.95 | **1.7×** |

### Anima 2B

| Seconds per image | ComfyUI | Anima Fused | |
|---|---|---|---|
| 512×512 | 1.60 | 0.65 | **2.5×** |
| 768×768 | 1.60 | 1.13 | **1.4×** |
| 1024×1024 | 2.45 | 1.92 | **1.3×** |
| 512×512, new LoRA settings every image | 2.30 | 0.76 | **3.0×** |
| 1024×1024, new LoRA settings every image | 3.17 | 2.05 | **1.5×** |

### How it was measured

Small images gain the most, because ComfyUI's own overhead takes about the same time at every size, and this node removes
most of it. From 1024×1024 up the GPU math itself is the limit, and the gain stays at about 1.3×.

Whole images, from the prompt to the saved file, several in a row with a new prompt and seed each time. One RTX 5090,
20 steps (unless noted), CFG 4, res_multistep, and the Spectrum patch on both sides. The 2.9B is the Aesthetic version with
three LoRAs (none in the 1536×864 row). The 2B is `anima-base-v1.0` without LoRAs, or with one in the LoRA rows. ComfyUI ran with `--fast fp16_accumulation fp8_matrix_mult autotune --use-ck-attention`.

> [!NOTE]
> These numbers are from one RTX 5090. The node also works on an RTX 4080 SUPER (16 GB), where it was faster too. I don't
> have reliable timings for that card: it was running my desktop at the same time, and it sits in a PCIe slot with a
> single lane. If you try the node on another card, open an issue with your numbers.

## Quality

Images are not pixel-identical to ComfyUI's, because the math is rounded differently. Composition and style stay the
same, but small details can change.

To see which version is closer to the exact result, I rendered six images with Anima 2.9B in full precision (fp32) and compared both.
On average Anima Fused was closer: 22.5 dB against 20.3 dB PSNR (higher is closer). It was closer on five of the six and
0.2 dB behind on the other. This was with `--use-ck-attention`; without that option I haven't measured it.

## Requirements

- ComfyUI 0.50 (older versions may pass the model through or run only part of the speedups)
- An NVIDIA GPU and an Anima model (2B or 2.9B)
- Triton (on Windows: `triton-windows`)
- ComfyUI started with `--fast fp16_accumulation`. Without it, the biggest speedup stays off.

Tested on Windows 11 with Python 3.12, PyTorch 2.14.1 (CUDA 13.0), Triton 3.7.1 and comfy-kitchen 0.2.45.

## Install

1. Open a terminal in your `ComfyUI/custom_nodes` folder and run:

   ```
   git clone https://github.com/FLChrome/ComfyUI-Anima-Fused
   ```

2. On Windows, install Triton with the same Python that runs ComfyUI:

   ```
   python -m pip install -r ComfyUI-Anima-Fused/requirements.txt
   ```

3. Restart ComfyUI.

## How to use

Add **Anima Fused Blocks** (category `advanced/model`) after your model, LoRA loaders and other model patches. If you use
Spectrum, put it before Spectrum:

```
Load Model  →  LoRA loaders  →  other patches  →  Anima Fused Blocks  →  Spectrum (optional)  →  KSampler
```

The first image takes longer, because the GPU kernels are compiled once.

| Setting | Default | What it does |
|---|---|---|
| `enabled` | on | Turns the whole node on or off. |
| `fast_fp16_gemm` | on | Uses a faster fp16 matrix multiply. |
| `fast_lora` | on | Merges LoRAs on the GPU instead of reloading the model when they change. Uses up to about 5 GB more VRAM, and turns itself off if that doesn't fit (on 16 GB cards, for example). |
| `fast_step` | on | Runs all of the model's blocks in one loop with direct kernel calls. |
| `keep_pace` | on | With `res_multistep`: no waiting for the GPU in every step. |

If something looks wrong, turn the switches off one by one, and tell me which one it was.

## How it works

- **One loop for all blocks.** ComfyUI runs every block as about 20 separate modules. Here the weights are looked up
  once, and the kernels are launched one after the other.
- **Fewer trips to VRAM.** Adding the residual, normalizing, scaling, shifting and converting between fp16 and fp32 used
  to be separate operations. Now they are one kernel.
- **Prompt work is done once.** The prompt's keys and values don't change between steps, and most of its 512 tokens are
  padding. They are computed once, and the padding is counted instead of computed.
- **LoRAs merge in batches.** Layers of the same shape are merged together, straight from the clean weights on the GPU.

## Good to know

- **Other nodes:** if another node changes the attention or the blocks, the node steps back to a slower path that leaves
  that node's changes working. Tested with Spectrum, SnapRef and RS MultiCharacter.
- **Other models** pass through unchanged. So does everything if Triton is missing; the console says so.
- **Not tested:** ControlNet-LLLite, Linux, more than one GPU at a time, and cards with less than 16 GB of VRAM.

## Credits

Created and maintained by [FLChrome](https://github.com/FLChrome). Development and testing were AI-assisted. Built on the Anima / Cosmos-Predict2 block code in
[ComfyUI](https://github.com/Comfy-Org/ComfyUI).

## License

Copyright (C) 2026 FLChrome

[GPL-3.0](LICENSE), the same license as ComfyUI. You can use, change and share it, as long as shared versions stay open
under the same license.
