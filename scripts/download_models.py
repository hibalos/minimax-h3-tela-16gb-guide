#!/usr/bin/env python3
"""Download and SHA-256 verify MiniMax H3 PRISM merge + required files for 16GB GPUs.

Models downloaded (default, required for Tela 16GB):
  1. OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA
     - Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_TurboFusion8s_pruned_int8_convrot.safetensors
  2. Comfy-Org/MiniMax-H3
     - text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
     - vae/minimax_h3_video_vae_int8_convrot.safetensors
     - vae/minimax_h3_audio_vae_fp32.safetensors

Pass --include-optional to also download:
  - Turbo-less INT8 merge checkpoint
  - FP16 Video VAE (for ComfyUI)
  - LightX2V Turbo Fusion 8-step pruned LoRA
"""

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

REQUIRED_FILES = [
    {
        "repo_id": "OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA",
        "filename": "Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_TurboFusion8s_pruned_int8_convrot.safetensors",
        "dest_rel": "diffusion_models/Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_TurboFusion8s_pruned_int8_convrot.safetensors",
        "sha256": "2299f7312f8e639581881c02a4579d3a1270f1540dacb264a4a39dd2e33f7d0e",
    },
    {
        "repo_id": "Comfy-Org/MiniMax-H3",
        "filename": "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "dest_rel": "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "sha256": "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6",
    },
    {
        "repo_id": "Comfy-Org/MiniMax-H3",
        "filename": "vae/minimax_h3_video_vae_int8_convrot.safetensors",
        "dest_rel": "vae/minimax_h3_video_vae_int8_convrot.safetensors",
        "sha256": "52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e",
    },
    {
        "repo_id": "Comfy-Org/MiniMax-H3",
        "filename": "vae/minimax_h3_audio_vae_fp32.safetensors",
        "dest_rel": "vae/minimax_h3_audio_vae_fp32.safetensors",
        "sha256": "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48",
    },
]

OPTIONAL_FILES = [
    {
        "repo_id": "OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA",
        "filename": "Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_pruned_int8_convrot.safetensors",
        "dest_rel": "diffusion_models/Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_pruned_int8_convrot.safetensors",
        "sha256": "0935e5a57b5a16b61e14d752dd8cda52c722db056d2a25be1f07cdbae1ae37d8",
    },
    {
        "repo_id": "Comfy-Org/MiniMax-H3",
        "filename": "vae/minimax_h3_video_vae_fp16.safetensors",
        "dest_rel": "vae/minimax_h3_video_vae_fp16.safetensors",
        "sha256": "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522",
    },
    {
        "repo_id": "lightx2v/Minimax-H3-Turbo-Fusion",
        "filename": "pruned/minimax_h3_ref2v_turbo_fusion_8step_v1.0_pruned_comfyui.safetensors",
        "dest_rel": "loras/minimax_h3_ref2v_turbo_fusion_8step_v1.0_pruned_comfyui.safetensors",
        "sha256": "8208de8caabf9f26d3b29f5897afc747a8c817ddf2c1ac43dab865d3c8ca5fb7",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Download MiniMax H3 16GB models and verify SHA-256.")
    parser.add_argument(
        "--models-dir",
        required=True,
        help="Target ComfyUI-compatible models directory (e.g. D:\\AI_Models\\ComfyUI_models)",
    )
    parser.add_argument(
        "--include-optional",
        action="store_true",
        help="Also download Turbo-less INT8 merge, FP16 Video VAE, and pruned 8-step LoRA",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip downloads and only verify SHA-256 of existing files",
    )
    args = parser.parse_args()

    models_dir = Path(args.models_dir).resolve()
    targets = list(REQUIRED_FILES)
    if args.include_optional:
        targets.extend(OPTIONAL_FILES)

    hf_hub_download = None
    if not args.verify_only:
        models_dir.mkdir(parents=True, exist_ok=True)
        try:
            from huggingface_hub import hf_hub_download as _hf_hub_download
        except ImportError:
            print("ERROR: huggingface_hub is not installed. Run: pip install -U huggingface_hub hf_xet", file=sys.stderr)
            return 1
        hf_hub_download = _hf_hub_download

    cache_ctx = (
        nullcontext(None)
        if args.verify_only
        else tempfile.TemporaryDirectory(dir=models_dir, prefix=".tmp_hf_cache_")
    )

    all_ok = True
    with cache_ctx as tmp_cache_str:
        tmp_cache = Path(tmp_cache_str) if tmp_cache_str else None
        if tmp_cache is not None:
            os.environ["HF_HOME"] = str(tmp_cache)
            os.environ["HF_HUB_CACHE"] = str(tmp_cache / "hub")
            os.environ["HF_XET_CACHE"] = str(tmp_cache / "xet")

        for item in targets:
            dest = models_dir / item["dest_rel"]
            if dest.exists():
                print(f"[CHECK] {item['dest_rel']} (already exists)")
            elif args.verify_only:
                print(f"[MISSING] {item['dest_rel']}")
                all_ok = False
                continue
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                print(f"[DOWNLOAD] {item['repo_id']} :: {item['filename']}")
                downloaded = Path(
                    hf_hub_download(
                        repo_id=item["repo_id"],
                        filename=item["filename"],
                        cache_dir=str(tmp_cache / "hub"),
                    )
                )
                real_src = downloaded.resolve()
                shutil.move(str(real_src), str(dest))

            actual = sha256_file(dest)
            if actual == item["sha256"]:
                print(f"  -> SHA-256 MATCH ({actual[:16]}...)")
            else:
                print(f"  -> SHA-256 MISMATCH! expected={item['sha256']} actual={actual}", file=sys.stderr)
                all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
