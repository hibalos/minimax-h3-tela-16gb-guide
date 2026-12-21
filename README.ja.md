# MiniMax H3（SingularityV3 × 10Eros-Max）を RTX 5070 Ti（16GB VRAM＋64GB メモリ）＋ Tela で動かす再現ガイド

[English](README.md) | 日本語

NVIDIA RTX 5070 Ti（VRAM 16GB・Blackwell `sm_120`）＋ **システムメモリ 64GB**（Windows 11）などのローカル GPU 環境で、MiniMax H3 の PRISM マージモデル **[OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA](https://huggingface.co/OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA)** をネイティブ CUDA 推論エンジン **[Tela](https://github.com/sfumato-ai/tela)** で動かすための再現手順・スクリプト集です。

> **重要（ライセンス・配布物について）**
> このリポジトリには手順書・スクリプト・汎用 SFW プロンプト雛形のみを含みます。モデルの重み本体や生成動画・生成画像は一切含まれていません。利用前に必ず末尾の「ライセンスに関する注意」を確認してください。

---

## この手順で再現できること（RTX 5070 Ti 16GB＋64GB メモリ実測値）

Windows 11 Pro / Ryzen 9 8945HS / **システムメモリ 64GB（実効 61.8 GiB）** / RTX 5070 Ti（16GB・OCuLink 接続）/ Driver 617.14（CUDA 13.4）/ Tela `v0.5.26`（`--spark on`・8 ステップ・`864x480`・24fps・音声同時生成）での実測結果です。

| 実行モード | モデル量子化 | 尺（フレーム数） | 条件 | 所要時間 | ピーク VRAM（`nvidia-smi`） | OS 全体 RAM |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 常駐 `tela serve` | W4A8（4bit） | 5.17 秒（124f） | 起動後・新規（miss） | **38.18 秒** | 12.80 GiB（50/50 常駐） | 48.07 GiB |
| 常駐 `tela serve` | W4A8（4bit） | 5.17 秒（124f） | 起動後・再生成（hit） | **32.37 秒** | 12.80 GiB（50/50 常駐） | 49.60 GiB |
| 常駐 `tela serve` | W4A8（4bit） | 10.1 秒（243f） | 起動後・新規（miss） | **76.43 秒** | 13.15 GiB（47/50 常駐） | 50.43 GiB |
| 常駐 `tela serve` | W4A8（4bit） | 10.1 秒（243f） | 起動後・再生成（hit） | **72.98 秒** | 13.15 GiB（47/50 常駐） | 51.09 GiB |
| 常駐 `tela serve` | INT8 ConvRot | 5.17 秒（124f） | 起動後・新規（miss・※） | **44.18 秒** | 13.20 GiB（31/50 常駐） | 58.56 GiB |
| 常駐 `tela serve` | INT8 ConvRot | 5.17 秒（124f） | 起動後・再生成（hit） | **32.54 秒** | 13.20 GiB（31/50 常駐） | 47.08 GiB |
| 単発 `tela render` | W4A8（4bit） | 5.17 秒（124f） | 新規（miss） | 66.47〜69.59 秒 | 12.80〜12.82 GiB | 28.83〜29.09 GiB |
| 単発 `tela render` | W4A8（4bit） | 5.17 秒（124f） | 再生成（hit） | 44.97 秒 | 12.79 GiB（50/50 常駐） | 18.03 GiB |
| 単発 `tela render` | W4A8（4bit） | 10.1 秒（243f） | 新規（miss） | 107.66 秒 | 13.15 GiB（47/50 常駐） | 29.40 GiB |
| 参考：ComfyUI 0.49.0 | INT8 ConvRot | 5.17 秒（124f） | 常駐・新規 | 69.90 秒 | 14.96 GiB | 59.30 GiB |
| 参考：ComfyUI 0.49.0 | INT8 ConvRot | 10.1 秒（243f） | 初回（cold） | 211.27 秒 | 14.88 GiB | 59.43 GiB |

- ※`tela serve` 起動時間は W4A8 が `56.39 秒`（待機 RAM `44.20 GiB`）、INT8 が `61.01 秒`（待機 RAM `56.82 GiB`）。不要時は `POST /free` で 2 秒後に VRAM が `13,462 MiB → 204 MiB` へ解放されました。
- ※INT8 新規（`44.18 秒`）のみバックグラウンド CPU 負荷による約 `1.08 GiB` スピルが重なった参考値です。
- 64GB メモリ機なら速度最優先の **`tela serve`＋W4A8**、システム RAM を抑えたい場合は単発の **`tela render`＋W4A8** を使い分けられます（32GB メモリ環境での動作は未確認）。

---

## 前提要件

- **GPU**: **NVIDIA Blackwell（`sm_120`、RTX 5070 Ti 16GB 等）** — 付属スクリプトは 16GB VRAM 向けに `--quant text=nvfp4` を固定使用しているため Blackwell 世代が前提です（前世代 GPU では非 NVFP4 テキストエンコーダ設定へ変更が必要）。
- **システムメモリ（RAM）**: **64GB 推奨（検証環境は 64GB 搭載 / 実効 61.8 GiB）**
  - 常駐 `tela serve`（W4A8）は OS 全体で **48〜51 GiB**（INT8 は最大 **58.6 GiB**）、ComfyUI INT8 は **58.5〜59.4 GiB** を消費するため、快適運用には 64GB メモリが必要です。
  - 単発 `tela render`（W4A8）は **18.0〜29.4 GiB** に収まりますが、32GB メモリ環境でのスワップなし動作は未確認です。
- **ドライバ**: NVIDIA Driver（CUDA 12.8 以上、検証時は Driver `617.14` / CUDA `13.4`）
- **ストレージ空き容量**: **80 GB 以上推奨（任意モデル込みは 110 GB 以上）** — 必須モデル 4 点（約 40.2 GB）＋ W4A8 変換後（約 11.8 GB）＋ NVFP4 キャッシュ（約 14.9 GB）に加え、Tela のキャッシュ構築時に追加 4 GiB 以上の空きが必要です。`C:` を圧迫しないよう `D:` などの高速 SSD を推奨します。
- **Python 3.10+**: モデルダウンロード・SHA-256 検証用（`huggingface_hub` 使用）および `tela serve` 呼び出し用（標準ライブラリのみ）

---

## 使用モデル（Hugging Face・SHA-256 照合済み）

### 1. メインモデル（PRISM マージ）
- リポジトリ: **[OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA](https://huggingface.co/OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA)**
- 系譜: `DataifyResearch/Minimax-h3_Singularity_V3` × `TenStrip/10Eros-Max` の PRISM マージ（20.1B pruned Ref2VA 形式）

| 用途 | ファイル名 | サイズ | 検証済み SHA-256 |
| --- | --- | ---: | --- |
| **必須（推奨・8 step 焼き込み）** | `Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_TurboFusion8s_pruned_int8_convrot.safetensors` | 19.61 GiB | `2299f7312f8e639581881c02a4579d3a1270f1540dacb264a4a39dd2e33f7d0e` |
| 任意（Turbo なし・20〜25 step / LoRA 検証用） | `Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_pruned_int8_convrot.safetensors` | 19.61 GiB | `0935e5a57b5a16b61e14d752dd8cda52c722db056d2a25be1f07cdbae1ae37d8` |

> **注意**: 16GB VRAM 環境では BF16 版（37.54 GiB）ではなく **INT8 ConvRot 版（19.61 GiB）** を使い、さらに必要に応じて `tela quantize --format int4` で W4A8（10.97 GiB）へ変換します。また TurboFusion8s 版には 8 ステップ高速化が焼き込み済みのため、実行時 LoRA は重ねず必ず `--lora none` を指定します。

### 2. 周辺ファイル（[Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)）

| 種別 | リポジトリ内パス | サイズ | 検証済み SHA-256 |
| --- | --- | ---: | --- |
| **必須・テキストエンコーダ（16GB 向け）** | `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 14.61 GiB | `35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6` |
| **必須・映像 VAE（Tela 用エンコーダ入り）** | `vae/minimax_h3_video_vae_int8_convrot.safetensors` | 2.62 GiB | `52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e` |
| **必須・音声 VAE** | `vae/minimax_h3_audio_vae_fp32.safetensors` | 0.56 GiB | `8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48` |
| 任意・映像 VAE FP16（ComfyUI 併用時） | `vae/minimax_h3_video_vae_fp16.safetensors` | 4.85 GiB | `7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522` |

### 3. 任意の実行時 LoRA（[lightx2v/Minimax-H3-Turbo-Fusion](https://huggingface.co/lightx2v/Minimax-H3-Turbo-Fusion)）
- Turbo なし INT8 モデルと組み合わせて検証する場合のみ使用: `pruned/minimax_h3_ref2v_turbo_fusion_8step_v1.0_pruned_comfyui.safetensors`（4.86 GiB、SHA-256 `8208de8caabf9f26d3b29f5897afc747a8c817ddf2c1ac43dab865d3c8ca5fb7`）

---

## 再現手順（Windows 11 + PowerShell）

### Step 1: リポジトリを clone し、`tela` と `ffmpeg` をインストール

```powershell
# 0) 本リポジトリを取得
git clone https://github.com/hibalos/minimax-h3-tela-16gb-guide.git
cd minimax-h3-tela-16gb-guide

# 1) Tela をインストール（実測版 v0.5.26 に固定する場合。最新版なら TELA_VERSION 指定を外す）
$env:TELA_VERSION = "v0.5.26"
irm https://raw.githubusercontent.com/sfumato-ai/tela/main/install.ps1 | iex
# Linux: TELA_VERSION=v0.5.26 curl -fsSL https://raw.githubusercontent.com/sfumato-ai/tela/main/install.sh | sh

# 2) FFmpeg / FFprobe をインストール（MP4 書き出しに必須）
winget install --id Gyan.FFmpeg -e
```

新しい PowerShell ウィンドウを開き、`tela doctor` で確認します。

```powershell
$env:COMFYUI_MODELS = "D:\AI_Models\ComfyUI_models"
tela doctor
```

GPU が `supported`、`ffmpeg=ok` になっていれば準備完了です。`ffmpeg` が PATH に見つからない場合は `TELA_FFMPEG` と `TELA_FFPROBE` 環境変数へフルパスを指定してください。

---

### Step 2: 必要モデル 4 点をダウンロード＆SHA-256 照合

```powershell
pip install -U huggingface_hub hf_xet

python scripts/download_models.py --models-dir "D:\AI_Models\ComfyUI_models"
```

ComfyUI 併用用の FP16 Video VAE や Turbo なし INT8 もまとめて落とす場合は `--include-optional` を付けます。

---

### Step 3: INT8 チェックポイントを W4A8（4bit）へ変換（推奨）

16GB VRAM 環境では、19.61 GiB の INT8 を `tela quantize --format int4` で 10.97 GiB の自己完結 W4A8 ファイルへ変換しておくと、5.17 秒（124 フレーム）で **50/50 ブロック全載せ＋CUDA Graph ON** になり、読み込みも短縮されます（RTX 5070 Ti 実測 約 88 秒）。

```powershell
.\scripts\quantize_w4a8.ps1 -ModelsDir "D:\AI_Models\ComfyUI_models"
```

---

### Step 4A: 単発生成で動かす（`tela render`・省 RAM 向け）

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

5.17 秒（124 フレーム）は `-Frames 124`、INT8 実行は `-Quant int8` を指定します。

---

### Step 4B: 常駐サーバーで高速に連続生成する（`tela serve`・64GB メモリ推奨）

**ターミナル 1（サーバー起動・約 56 秒で Ready）**

```powershell
.\scripts\start_serve.ps1 `
  -ModelsDir "D:\AI_Models\ComfyUI_models" `
  -WorkDir "D:\AI_Models\outputs\minimax_h3_demo" `
  -Quant w4a8 `
  -Listen "127.0.0.1:8765"
```

**ターミナル 2（生成リクエスト送信＋必要に応じて VRAM 解放）**

```powershell
# 10.1 秒（243 フレーム）2 枚参照生成（実測: 新規 76.43 秒 / 再生成 72.98 秒）
python scripts/call_serve.py `
  --url http://127.0.0.1:8765 `
  --prompt-file .\prompts\multishot_4cut_template.txt `
  --ref C:\path\to\light_solo.png `
  --ref C:\path\to\dark_solo.png `
  --frames 243 `
  --seed 42 `
  --out D:\AI_Models\outputs\minimax_h3_demo\serve_10s.mp4

# 生成が終わって VRAM を空けたい場合（実測: 2 秒後に 13,462 MiB -> 204 MiB）
python scripts/call_serve.py --url http://127.0.0.1:8765 --free-only
```

> **エンドポイント補足**: `start_serve.ps1` と `call_serve.py` では今回実測した同期エンドポイント `POST /render`（`--allow-legacy-render` 指定）を使用しています。アプリ連携等では Tela 標準の OpenAI 互換 `/v1/*` エンドポイントも利用できます。

---

## 躍動感を出す 4 カット・2 枚参照プロンプトのコツ

- 2 キャラクターを 1 枚のツーショット画像に収めて `<Picture 1>` で渡すと、至近距離で向かい合った構図に固定されやすくなります。
- `<Picture 1>` と `<Picture 2>` に **1 キャラずつのソロ画像** を分離して渡し、10.1 秒（243 フレーム）で `00:02.500` / `00:05.000` / `00:07.600` のハードカットを明記すると、遠景〜接写〜空中戦のスケールを出しやすくなります。
- 具体的な雛形は [prompts/multishot_4cut_template.txt](prompts/multishot_4cut_template.txt) を参照してください。

---

## よくあるつまずきポイント

1. **`ffmpeg was not found` で終了する**: `-FfmpegDir` を指定するか、`TELA_FFMPEG` / `TELA_FFPROBE` へフルパスを設定してください。
2. **`--lora none` を付け忘れて二重 Turbo になる**: `TurboFusion8s` は 8 ステップ高速化焼き込み済みです。必ず `--checkpoint` と `--lora none` をセットで渡してください。
3. **`C:` ドライブの空き容量が減る**: `TELA_CACHE` と `TELA_SPILL_DIR` をデータドライブへ逃がしてください（付属 PowerShell スクリプトは `-WorkDir` 配下に自動設定します）。
4. **ComfyUI を同じ PC で併用する場合**: ComfyUI `0.49.0` 以降・PyTorch `cu130`（`--reserve-vram 0.5 --fast fp16_accumulation cublas_ops`）を推奨。`ComfyUI-MiniMaxH3-Cache` と `ComfyUI-SolAttn_triton` INT8 アテンション（`int8_qk`, `int8_pv`）は不使用。Tela 起動前に ComfyUI を停止して VRAM を空けてください。

---

## ライセンスに関する注意（必ず確認してください）

- **本リポジトリのスクリプト・ドキュメント**: MIT License（[LICENSE](LICENSE)）
- **MiniMax-H3 モデルおよび派生マージ（[公式 LICENSE](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)）**:
  - **MiniMax-H3 Community License** は適用地域（Applicable Territory）から **EU・UK・韓国・米国** を除外しています。
  - 第 V 条第 4 項では、MiniMax H3 Works および**その生成物（Output：動画・画像等）を適用地域外――すなわち EU・UK・韓国・米国――で利用・複製・改変・配布・表示することを禁じています**。SNS 等で生成物を公開する場合は、必ず最新の公式 LICENSE を確認してください。
  - マージ元モデル（10Eros-Max）は成人向け表現も生成可能ですが、本ガイドのテンプレートはすべて SFW 用途のみを想定しています。
- **Tela（[sfumato-ai/tela](https://github.com/sfumato-ai/tela)）**:
  - **BUSL-1.1**。非商用の個人利用、非商用研究・教育目的の学術・非営利利用に加え、関連会社を含む連結基準の Total Finances（売上・累計調達額・年間運営予算の最大値）が 100 万ドル未満の個人事業者・法人は一定の例外を除き production use も無償です。第三者向けホスティング（相手側の 100 万ドル基準等）や競合する汎用推論 API などの例外があるため、商用展開時は最新の LICENSE を確認してください。

---

## 参考リンク

- PRISM マージモデル（OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA）: https://huggingface.co/OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA
- MiniMax-H3 公式ライセンス: https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE
- Comfy-Org/MiniMax-H3（テキストエンコーダ・VAE・標準モデル）: https://huggingface.co/Comfy-Org/MiniMax-H3
- LightX2V/Minimax-H3-Turbo-Fusion（高速化 LoRA）: https://huggingface.co/lightx2v/Minimax-H3-Turbo-Fusion
- Tela（ネイティブ CUDA 推論エンジン）: https://github.com/sfumato-ai/tela
- ComfyUI（公式リポジトリ）: https://github.com/Comfy-Org/ComfyUI
