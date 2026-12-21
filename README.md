# MiniMax H3 (SingularityV3 × 10Eros-Max) on RTX 5070 Ti (16GB VRAM + 64GB RAM) with Tela

English | [日本語](README.ja.md)

A practical reproduction guide and script kit for running the MiniMax H3 PRISM merge model **[OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA](https://huggingface.co/OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA)** using the native CUDA inference engine **[Tela](https://github.com/sfumato-ai/tela)** on a local **NVIDIA RTX 5070 Ti (16GB VRAM, Blackwell `sm_120`) + 64GB System RAM** (Windows 11) setup.

> **Important (License & Contents)**
> This repository contains only documentation, scripts, and a generic SFW prompt template. It does **not** include model weights, generated videos, or generated frames. Please review the License Notes section at the bottom before using the model or publishing outputs.

---

## Measured Benchmarks (RTX 5070 Ti 16GB + 64GB RAM)

Measured on Windows 11 Pro / Ryzen 9 8945HS / **64GB System RAM (61.8 GiB usable)** / RTX 5070 Ti (16GB, OCuLink) / Driver `617.14` (CUDA `13.4`) / Tela `v0.5.26` (`--spark on`, 8 steps, `864x480`, 24 fps, synchronized audio generation).

| Mode | DiT Quant | Clip Length | Condition | Wall Time | Peak VRAM (`nvidia-smi`) | Whole-OS Peak RAM |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Persistent `tela serve` | W4A8 (4-bit) | 5.17 s (124f) | Post-startup, new prompt (miss) | **38.18 s** | 12.80 GiB (50/50 resident) | 48.07 GiB |
| Persistent `tela serve` | W4A8 (4-bit) | 5.17 s (124f) | Post-startup, cached prompt (hit) | **32.37 s** | 12.80 GiB (50/50 resident) | 49.60 GiB |
| Persistent `tela serve` | W4A8 (4-bit) | 10.1 s (243f) | Post-startup, new prompt (miss) | **76.43 s** | 13.15 GiB (47/50 resident) | 50.43 GiB |
| Persistent `tela serve` | W4A8 (4-bit) | 10.1 s (243f) | Post-startup, cached prompt (hit) | **72.98 s** | 13.15 GiB (47/50 resident) | 51.09 GiB |
| Persistent `tela serve` | INT8 ConvRot | 5.17 s (124f) | Post-startup, new prompt (miss*) | **44.18 s** | 13.20 GiB (31/50 resident) | 58.56 GiB |
| Persistent `tela serve` | INT8 ConvRot | 5.17 s (124f) | Post-startup, cached prompt (hit) | **32.54 s** | 13.20 GiB (31/50 resident) | 47.08 GiB |
| One-shot `tela render` | W4A8 (4-bit) | 5.17 s (124f) | New prompt (miss) | 66.47–69.59 s | 12.80–12.82 GiB | 28.83–29.09 GiB |
| One-shot `tela render` | W4A8 (4-bit) | 5.17 s (124f) | Cached prompt (hit) | 44.97 s | 12.79 GiB (50/50 resident) | 18.03 GiB |
| One-shot `tela render` | W4A8 (4-bit) | 10.1 s (243f) | New prompt (miss) | 107.66 s | 13.15 GiB (47/50 resident) | 29.40 GiB |
| Reference: ComfyUI 0.49.0 | INT8 ConvRot | 5.17 s (124f) | Warm server, new prompt | 69.90 s | 14.96 GiB | 59.30 GiB |
| Reference: ComfyUI 0.49.0 | INT8 ConvRot | 10.1 s (243f) | Cold run | 211.27 s | 14.88 GiB | 59.43 GiB |

- `tela serve` startup time: `56.39 s` for W4A8 (idle RAM `44.20 GiB`), `61.01 s` for INT8 (idle RAM `56.82 GiB`). Calling `POST /free` dropped VRAM from `13,462 MiB` to `204 MiB` within 2 seconds.
- `*` The INT8 `tela serve` miss run (`44.18 s`) overlapped with an unrelated background CPU load (`~1.08 GiB` host spill).
- On a **64GB RAM** machine, **`tela serve` + W4A8** delivers the fastest iteration. If you need lower host RAM usage, use one-shot **`tela render` + W4A8** (`18.0–29.4 GiB`; 32GB RAM swap-free operation is untested).

---

## Prerequisites

- **GPU**: **NVIDIA Blackwell (`sm_120`, e.g., RTX 5070 Ti 16GB)** — the included scripts fix `--quant text=nvfp4` for 16GB VRAM, which requires Blackwell hardware (older CUDA 12.8+ GPUs need a non-NVFP4 text encoder configuration).
- **System RAM**: **64GB recommended** (verified on 64GB installed / 61.8 GiB usable)
  - Persistent `tela serve` (W4A8) uses **48–51 GiB** whole-OS RAM (INT8 up to **58.6 GiB**), and ComfyUI INT8 uses **58.5–59.4 GiB**.
  - One-shot `tela render` (W4A8) stays within **18.0–29.4 GiB** (32GB RAM machines have not been tested).
- **Driver**: NVIDIA Driver supporting CUDA 12.8+ (tested with Driver `617.14` / CUDA `13.4`)
- **Free Disk Space**: **80 GB+ recommended** (**110 GB+** with `--include-optional`) — covers 4 required models (~40.2 GB), quantized W4A8 (~11.8 GB), NVFP4 pre-scale cache (~14.9 GB), plus Tela's required 4 GiB+ cache headroom. A fast secondary SSD (e.g. `D:`) is recommended to keep `C:` clear.
- **Python 3.10+**: For downloading/verifying models (`huggingface_hub`) and calling `tela serve` (stdlib only).

---

## Required Models (Hugging Face, SHA-256 Verified)

### 1. Main Diffusion Model (PRISM Merge)
- Repository: **[OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA](https://huggingface.co/OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA)**
- Lineage: PRISM merge of `DataifyResearch/Minimax-h3_Singularity_V3` × `TenStrip/10Eros-Max` (20.1B pruned Ref2VA format)

| Role | Filename | Size | Verified SHA-256 |
| --- | --- | ---: | --- |
| **Required (Recommended, 8-step baked)** | `Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_TurboFusion8s_pruned_int8_convrot.safetensors` | 19.61 GiB | `2299f7312f8e639581881c02a4579d3a1270f1540dacb264a4a39dd2e33f7d0e` |
| Optional (Non-Turbo, 20–25 steps / LoRA tests) | `Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_pruned_int8_convrot.safetensors` | 19.61 GiB | `0935e5a57b5a16b61e14d752dd8cda52c722db056d2a25be1f07cdbae1ae37d8` |

> **Note**: On 16GB VRAM GPUs, use the **INT8 ConvRot** file (19.61 GiB)—not BF16 (37.54 GiB)—and optionally quantize it to **W4A8** (10.97 GiB) with `tela quantize --format int4`. Because `TurboFusion8s` already bakes in 8-step acceleration, always pass `--lora none` to prevent double-Turbo stacking.

### 2. Companion Files ([Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3))

| Role | Repo Path | Size | Verified SHA-256 |
| --- | --- | ---: | --- |
| **Required: Text Encoder (16GB)** | `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 14.61 GiB | `35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6` |
| **Required: Video VAE (Tela encoder incl.)** | `vae/minimax_h3_video_vae_int8_convrot.safetensors` | 2.62 GiB | `52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e` |
| **Required: Audio VAE** | `vae/minimax_h3_audio_vae_fp32.safetensors` | 0.56 GiB | `8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48` |
| Optional: Video VAE FP16 (for ComfyUI) | `vae/minimax_h3_video_vae_fp16.safetensors` | 4.85 GiB | `7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522` |

### 3. Optional Runtime LoRA ([lightx2v/Minimax-H3-Turbo-Fusion](https://huggingface.co/lightx2v/Minimax-H3-Turbo-Fusion))
- Only needed if testing the non-Turbo INT8 checkpoint with a runtime LoRA: `pruned/minimax_h3_ref2v_turbo_fusion_8step_v1.0_pruned_comfyui.safetensors` (4.86 GiB, SHA-256 `8208de8caabf9f26d3b29f5897afc747a8c817ddf2c1ac43dab865d3c8ca5fb7`).

---

## Step-by-Step Setup (Windows 11 + PowerShell)

### Step 1: Clone This Repo and Install `tela` + `ffmpeg`

```powershell
# 0) Clone this guide repo
git clone https://github.com/hibalos/minimax-h3-tela-16gb-guide.git
cd minimax-h3-tela-16gb-guide

# 1) Install Tela (pin v0.5.26 to match the measured version; omit TELA_VERSION for latest)
$env:TELA_VERSION = "v0.5.26"
irm https://raw.githubusercontent.com/sfumato-ai/tela/main/install.ps1 | iex
# Linux: TELA_VERSION=v0.5.26 curl -fsSL https://raw.githubusercontent.com/sfumato-ai/tela/main/install.sh | sh

# 2) Install FFmpeg / FFprobe (required for MP4 muxing)
winget install --id Gyan.FFmpeg -e
```

Open a new PowerShell window and verify your environment:

```powershell
$env:COMFYUI_MODELS = "D:\AI_Models\ComfyUI_models"
tela doctor
```

Confirm that your GPU shows `supported` and `ffmpeg=ok`. If `ffmpeg` is not on `PATH`, set `TELA_FFMPEG` and `TELA_FFPROBE` to the full paths of `ffmpeg.exe` and `ffprobe.exe`.

---

### Step 2: Download & SHA-256 Verify the 4 Required Models

```powershell
pip install -U huggingface_hub hf_xet

python scripts/download_models.py --models-dir "D:\AI_Models\ComfyUI_models"
```

Add `--include-optional` if you also want the non-Turbo INT8 merge, FP16 Video VAE (ComfyUI), and pruned 8-step LoRA. Temporary HF/Xet caches are placed inside the target drive and removed automatically after SHA-256 verification.

---

### Step 3: Quantize INT8 to W4A8 (4-bit, Recommended for 16GB)

Converting the 19.61 GiB INT8 checkpoint to a self-contained 10.97 GiB W4A8 file takes ~88 seconds on RTX 5070 Ti and enables **50/50 full VRAM residency + CUDA Graph ON** for 5.17 s (124-frame) clips.

```powershell
.\scripts\quantize_w4a8.ps1 -ModelsDir "D:\AI_Models\ComfyUI_models"
```

---

### Step 4A: One-Shot Generation (`tela render`, Lower Host RAM)

Use `tela render` when you want host RAM kept around `18–29 GiB`:

```powershell
.\scripts\run_render.ps1 `
  -ModelsDir "D:\AI_Models\ComfyUI_models" `
  -WorkDir "D:\AI_Models\outputs\minimax_h3_demo" `
  -Quant w4a8 `
  -RefImages @("C:\path\to\light_solo.png", "C:\path\to\dark_solo.png") `
  -PromptFile ".\prompts\multishot_4cut_template.txt" `
  -Frames 243 `
  -Seed 42 `
  -OutFile "D:\AI_Models\outputs\minimax_h3_demo\out_10s.mp4"
```

Use `-Frames 124` for a 5.17 s clip or `-Quant int8` to run INT8 directly.

---

### Step 4B: Persistent Server (`tela serve`, Fastest Iteration on 64GB RAM)

Keep both the DiT and NVFP4 text encoder resident to eliminate per-run reload overhead:

**Terminal 1 (Start server — ready in ~56 s)**

```powershell
.\scripts\start_serve.ps1 `
  -ModelsDir "D:\AI_Models\ComfyUI_models" `
  -WorkDir "D:\AI_Models\outputs\minimax_h3_demo" `
  -Quant w4a8 `
  -Listen "127.0.0.1:8765"
```

**Terminal 2 (Send render request & optionally free VRAM)**

```powershell
# 10.1 s (243 frames) dual-ref generation (measured: 76.43 s miss / 72.98 s hit)
python scripts/call_serve.py `
  --url http://127.0.0.1:8765 `
  --prompt-file .\prompts\multishot_4cut_template.txt `
  --ref C:\path\to\light_solo.png `
  --ref C:\path\to\dark_solo.png `
  --frames 243 `
  --seed 42 `
  --out D:\AI_Models\outputs\minimax_h3_demo\serve_10s.mp4

# Release GPU VRAM when idle (measured: 13,462 MiB -> 204 MiB after 2 s)
python scripts/call_serve.py --url http://127.0.0.1:8765 --free-only
```

> **Endpoint note**: `start_serve.ps1` and `call_serve.py` use the synchronous `POST /render` endpoint (enabled via `--allow-legacy-render`) that we directly benchmarked. For external app integrations, Tela also exposes OpenAI-compatible `/v1/*` endpoints.

---

## Multi-Shot Ref2VA Prompting Tip

- Passing two characters in a single two-shot reference image (`<Picture 1>`) tends to lock the camera into close-range face-offs.
- Separating them into **two solo portraits** (`<Picture 1>` and `<Picture 2>`), extending duration to **10.1 s (243 frames)**, and specifying explicit hard-cut timestamps (`00:02.500`, `00:05.000`, `00:07.600`) produces much wider cinematic scale. See [prompts/multishot_4cut_template.txt](prompts/multishot_4cut_template.txt).

---

## Common Pitfalls

1. **`ffmpeg was not found`**: Pass `-FfmpegDir` to the scripts or set `TELA_FFMPEG` and `TELA_FFPROBE` explicitly.
2. **Double-Turbo artifacts**: Always pair `--checkpoint` with `--lora none` when using `TurboFusion8s`, otherwise Tela's default preset LoRA remains active.
3. **`C:` drive filling up**: Set `TELA_CACHE` and `TELA_SPILL_DIR` to a data drive (handled automatically via `-WorkDir` in the included PowerShell scripts).
4. **Coexisting with ComfyUI**: Use ComfyUI `0.49.0+` with PyTorch `cu130` (`--reserve-vram 0.5 --fast fp16_accumulation cublas_ops`), avoid `ComfyUI-MiniMaxH3-Cache` and `SolAttn_triton` INT8 attention (`int8_qk`, `int8_pv`) on RTX 5070 Ti, and stop ComfyUI before launching Tela so 16GB VRAM does not contend.

---

## License Notes (Read Before Use)

- **Scripts & docs in this repository**: MIT License ([LICENSE](LICENSE)).
- **MiniMax-H3 & derivative merges ([Official LICENSE](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE))**:
  - The **MiniMax-H3 Community License** excludes the **EU, UK, South Korea, and United States** from its Applicable Territory.
  - Section V.4 prohibits using, copying, modifying, distributing, or displaying MiniMax H3 Works **and their Outputs (videos/images)** outside the Applicable Territory (i.e., in the EU, UK, South Korea, or US). Verify compliance with the latest LICENSE before publishing generated media on global platforms.
  - While one merge source (`10Eros-Max`) is capable of NSFW output, all templates in this repository are strictly SFW.
- **Tela ([sfumato-ai/tela](https://github.com/sfumato-ai/tela))**:
  - **BUSL-1.1**. Free for personal non-commercial use, academic/non-profit non-commercial research/education, and production use by individuals/entities whose consolidated Total Finances (including affiliates; max of revenue, cumulative funding, or annual operating budget) are under $1M, subject to exceptions such as third-party hosted/white-label services (including counterparty $1M thresholds) or competing general-purpose inference APIs. Always check the latest upstream LICENSE.

---

## References

- PRISM Merge (`OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA`): https://huggingface.co/OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA
- MiniMax-H3 Official License: https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE
- Comfy-Org/MiniMax-H3 (Text Encoder, VAEs, Stock Model): https://huggingface.co/Comfy-Org/MiniMax-H3
- LightX2V/Minimax-H3-Turbo-Fusion (Acceleration LoRAs): https://huggingface.co/lightx2v/Minimax-H3-Turbo-Fusion
- Tela (Native CUDA Inference Engine): https://github.com/sfumato-ai/tela
- ComfyUI: https://github.com/Comfy-Org/ComfyUI
