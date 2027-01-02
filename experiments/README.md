# AssetInk Diffusion Experiments — Issue #2 SDXL Baseline

SDXL (`stabilityai/stable-diffusion-xl-base-1.0`) を使ったスケッチからの画像変換（img2img）を、UI なしで再現実行・計測するための実験一式。画風比較（#7）、高速化比較（#8）、GPU 推論サーバー接続（#9）の共通基準として使う。

> **重要（模擬実行と実機確認の区別）**:
> このリポジトリの開発用 VM（`assetink`）は CPU のみのため、`--dry-run` による CLI・入出力・寸法維持・異常系・マニフェスト出力の検証と、NVIDIA A100 / H100 実機での SDXL 推論・画質・遅延・VRAM 計測を明確に分ける。`--dry-run` の出力は `execution_mode: "dry_run"`、`real_gpu_verified: false` として記録され、実機結果としては扱わない。

## ファイル構成

| パス | 役割 |
| --- | --- |
| `experiments/sdxl_baseline.py` | Issue #2: SDXL img2img 再現実行 CLI（A100/H100 Diffusers 実行 + CPU `--dry-run`） |
| `experiments/compare_reference_style.py` | Issue #7: 参考画像の画風比較 CLI（文章のみ / IP-Adapter / InstantStyle、別トラック `--with-controlnet`） |
| `experiments/compare_preview_finish.py` | Issue #8: プレビューと仕上げの比較 CLI（通常 SDXL vs LCM-LoRA、7 フレーム描画履歴再生、切り替え計測） |
| `experiments/compare_flux3_dual_gpu.py` | Issue #159: FLUX 3 Image Klein 1 基・2 基 GPU と SDXL の比較 CLI（`--check-access` と CPU `--dry-run` 対応） |
| `experiments/presets/mvp_inference_presets.json` | Issue #8 → #11/#16 引き継ぎ用の暫定推論プリセット・切り替え手順・非対応組み合わせ一覧 |
| `experiments/generate_test_assets.py` | 基準スケッチ・参考画像・7 フレーム描画履歴仕様の再現生成スクリプト（標準ライブラリのみ） |
| `experiments/assets/stroke_history_wood_metal.json` | Issue #8/#16 用の 7 フレーム描画履歴仕様（微小な描き足しフレーム 6・7 を含む） |
| `experiments/png_utils.py` | 依存なし 8-bit PNG デコーダ/エンコーダおよび透過・パディング処理 |
| `experiments/assets/baseline_sketch_wooden_handle_metal_ornament.png` | 基準スケッチ（1024×1024 RGBA 透過 PNG、CC0 相当の合成画像） |
| `experiments/assets/baseline_sketch_wooden_handle_metal_ornament.json` | 基準スケッチの SHA-256、寸法、推奨プロンプト・推論設定 |
| `experiments/assets/reference_style_paper_cutout_teacup.png` | Issue #7 用参考画像（1024×1024 切り絵・粗紙質感＋無関係被写体のティーカップ、CC0 相当） |
| `experiments/assets/reference_style_paper_cutout_teacup.json` | 参考画像の SHA-256、被写体混入チェック項目、推奨比較設定 |
| `experiments/requirements-gpu.txt` | A100 / H100 VM 向け Python 依存関係（Diffusers / Transformers / Accelerate / einops など） |
| `experiments/requirements-flux3.txt` | Issue #159: FLUX 3 専用仮想環境 `.venv-flux3` 向け Python 依存関係（Diffusers `ModularPipeline` など） |
| `experiments/gpu_plan.md` | A100 / H100 一時 VM の手配手順、権限・費用見積もり、#2/#7/#8/#9/#11/#16 共有スケジュール |

モデルの重み（`*.safetensors` など）、未公開の作例、実験の実行出力（`experiments/runs/` など）は `experiments/.gitignore` で除外し、Git に含めない。

## 1. 基準スケッチの再生成（CPU / 標準ライブラリのみ）

Issue #1 の「木の柄と金属の飾り」を題材にした 1024×1024 透過 RGBA PNG（straight alpha、完全透過画素は `(0, 0, 0, 0)`）を確定的に生成する。

```sh
python3 experiments/generate_test_assets.py
```

別サイズ（例: 512×512）が必要な場合は `--size` と `--output` を指定する。

```sh
python3 experiments/generate_test_assets.py --size 512 \
  --output experiments/runs/baseline_512.png
```

## 2. CPU での模擬検証（`--dry-run` と単体テスト）

NVIDIA GPU や追加パッケージがない環境でも、次の項目を `--dry-run` で確認できる。

- CLI 引数検証と `strength` スイープ
- 入力寸法の維持と透過チャンネルの保持
- マニフェスト JSON 生成と異常系診断（破損画像・寸法エラー・模擬 OOM）

```sh
# 基準スケッチに対する strength スイープ模擬実行
python3 experiments/sdxl_baseline.py --dry-run \
  --input experiments/assets/baseline_sketch_wooden_handle_metal_ornament.png \
  --output-dir experiments/runs/dryrun \
  --strengths 0.35 0.55 0.75 \
  --seed 42 \
  --repeats 3

# 透過チャンネルを保つモード（#9 連携向け確認）
python3 experiments/sdxl_baseline.py --dry-run \
  --input experiments/assets/baseline_sketch_wooden_handle_metal_ornament.png \
  --output-dir experiments/runs/dryrun-alpha \
  --alpha-mode preserve \
  --strengths 0.35 0.55 0.75 \
  --seed 42

# 模擬 CUDA OOM の診断と非ゼロ終了コード（6）の確認
python3 experiments/sdxl_baseline.py --dry-run --simulate-oom \
  --input experiments/assets/baseline_sketch_wooden_handle_metal_ornament.png \
  --output-dir experiments/runs/dryrun-oom

# 単体テスト実行（Python 3.12 標準ライブラリのみ）
python3 -m unittest discover -s tests/experiments -v
```

## 3. A100 / H100 実機での依存関係構築と実行

VM の作成・接続・終了は [experiments/gpu_plan.md](gpu_plan.md) に従う。画像生成に使う GPU は NVIDIA A100（`a2-highgpu-1g`）または H100（`a3-highgpu-1g`）に限定し、`sdxl_baseline.py` 側でも CUDA デバイス名を検査して他の GPU での実行を拒否する。

### 3.1 GPU VM 上での環境構築（Ubuntu 24.04 + Python 3.12 + CUDA 12.4）

```sh
# 1) NVIDIA ドライバーの確認（未導入なら gpu_plan.md の手順で導入）
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv

# 2) 専用仮想環境を作成（システム Python と分離）
sudo apt-get update && sudo apt-get install -y python3-venv git
python3 -m venv .venv-gpu
.venv-gpu/bin/pip install --upgrade pip

# 3) PyTorch CUDA 12.4 wheel と Diffusers 依存関係をインストール
.venv-gpu/bin/pip install --index-url https://download.pytorch.org/whl/cu124 \
  "torch>=2.5.0,<2.7.0" "torchvision>=0.20.0,<0.22.0"
.venv-gpu/bin/pip install -r experiments/requirements-gpu.txt

# 4) PyTorch からの GPU 認識を確認
.venv-gpu/bin/python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

### 3.2 実機での SDXL baseline 実行コマンド（`strength` スイープ）

A100 / H100 ではネイティブ `bf16`（SDXL fp16 VAE での NaN 回避に有効）を既定としている。初回のモデル読み込み、初回推論（ウォームアップ）、読み込み後のウォーム推論（`--repeats 3`）を別々に計測し、`torch.cuda.Event` 同期と `torch.cuda.max_memory_allocated()` で GPU 処理時間と VRAM ピークを記録する。

```sh
.venv-gpu/bin/python experiments/sdxl_baseline.py \
  --backend diffusers \
  --device cuda \
  --dtype bf16 \
  --input experiments/assets/baseline_sketch_wooden_handle_metal_ornament.png \
  --output-dir experiments/runs/issue2-baseline \
  --strengths 0.35 0.55 0.75 \
  --seed 42 \
  --num-inference-steps 30 \
  --guidance-scale 7.5 \
  --scheduler euler \
  --repeats 3
```

`fp16` を使う場合は、VAE のオーバーフローを防ぐため `--dtype fp16 --vae-id madebyollin/sdxl-vae-fp16-fix` を併用する。特定のリビジョンに固定したい場合は `--model-revision <HF_COMMIT_SHA>` を追加する。

### 3.3 透過保持・単発検証（#9 引き継ぎ向けコマンド）

```sh
.venv-gpu/bin/python experiments/sdxl_baseline.py \
  --backend diffusers \
  --device cuda \
  --dtype bf16 \
  --input experiments/assets/baseline_sketch_wooden_handle_metal_ornament.png \
  --output-dir experiments/runs/issue9-handoff \
  --alpha-mode preserve \
  --strengths 0.55 \
  --seed 42 \
  --num-inference-steps 30 \
  --guidance-scale 7.5 \
  --scheduler euler \
  --repeats 1
```

## 4. 出力ファイルと計測項目

実行ごとに `<output-dir>/<run-id>/` が作られ、次のファイルを保存する。

- `manifest.json`: 入力画像（パス・SHA-256・元寸法・推論寸法・パディング量）、プロンプト、ネガティブプロンプト、乱数シード、`strength`、有効ステップ数（`int(steps * strength)`）、モデル ID・リビジョン・精度・スケジューラー、GPU 名・ドライバー・CUDA・ライブラリ版・Git コミット、初回モデル読み込み時間（`cold_model_load`）、初回推論時間（`first_inference`）、条件ごとのウォーム推論の個別値・中央値・95 パーセンタイル（`results[].stats`）、VRAM ピーク使用量（`max_memory_allocated` / `max_memory_reserved`）、失敗・OOM 件数、再実行コマンド（`reproduce_command`）
- `summary.md`: 条件ごとの計測表と再実行コマンドの要約
- `output_strength_0p35.png` / `output_strength_0p55.png` / `output_strength_0p75.png`: 入力画像と完全一致する寸法の生成画像

### 終了コードと異常系診断

失敗時は必ず非ゼロの終了コードで終了し、標準エラー出力と `manifest.json`（`status: "failed"`、`error` フィールド）に原因・失敗箇所・対処手順を出力する。

| 終了コード | `error_code` | 主な原因 |
| ---: | --- | --- |
| `0` | — | 正常終了 |
| `2` | `VALIDATION_ERROR` | 不正な引数（`strength` 範囲外、重複、`int(steps * strength) < 1` など） |
| `3` | `INVALID_IMAGE` | 画像不在、読み取り不可、破損 PNG・CRC 不一致・未対応形式 |
| `4` | `INVALID_DIMENSIONS` | 最小/最大寸法違反、`--strict-multiple-of-8` 時の 8 の倍数違反 |
| `5` | `ENVIRONMENT_OR_GPU_POLICY_ERROR` | 依存不足、CUDA 不可、または A100/H100 以外の GPU 検出 |
| `6` | `CUDA_OUT_OF_MEMORY` | `torch.cuda.OutOfMemoryError`（または dry-run の `--simulate-oom`） |
| `7` | `INFERENCE_RUNTIME_ERROR` | モデル読み込み失敗や推論中の予期しない例外 |

## 5. Issue #7 参考画像の画風比較（`compare_reference_style.py`）

同じ基準スケッチ・乱数シード・解像度・`strength` を使い、`text_only`（文章のみ）、`ip_adapter`（SDXL + IP-Adapter）、`instantstyle`（SDXL + InstantStyle の画風ブロック注入）を並べて比較する。ControlNet で輪郭を指定する場合は `--with-controlnet` を付け、全条件へ同一の輪郭マップを渡す別トラックとして保存する。

### 5.1 参考画像の再生成（CPU / 標準ライブラリのみ）

```sh
python3 experiments/generate_test_assets.py --asset all
```

### 5.2 CPU での模擬比較（`--dry-run`）

```sh
# img2img のみトラック（文章のみ / IP-Adapter / InstantStyle）
python3 experiments/compare_reference_style.py --dry-run \
  --output-dir experiments/runs/issue7-dryrun \
  --repeats 2

# ControlNet 併用トラック（共通輪郭を全 3 条件へ渡す別比較）
python3 experiments/compare_reference_style.py --dry-run --with-controlnet \
  --output-dir experiments/runs/issue7-dryrun-controlnet \
  --repeats 2
```

### 5.3 A100 / H100 実機での比較コマンド（Session A 後半）

#2 と同じ GPU 機種（A100 または H100 に統一）で実行し、各トラックの出力（`contact_sheet.png`、`comparison.html`、`manifest.json`、`evaluation_rubric.json`、`summary.md`）を回収する。

```sh
# トラック 1: img2img のみ（基準比較）
.venv-gpu/bin/python experiments/compare_reference_style.py \
  --backend diffusers --device cuda --dtype bf16 \
  --input experiments/assets/baseline_sketch_wooden_handle_metal_ornament.png \
  --reference-image experiments/assets/reference_style_paper_cutout_teacup.png \
  --output-dir experiments/runs/issue7-img2img \
  --strength 0.55 --seed 42 --num-inference-steps 30 --guidance-scale 7.5 \
  --scheduler euler --ip-adapter-scale 0.6 \
  --instantstyle-mode style_only --instantstyle-scale 0.8 \
  --repeats 3

# トラック 2: ControlNet 併用（同一輪郭マップを全条件へ渡す別比較）
.venv-gpu/bin/python experiments/compare_reference_style.py \
  --backend diffusers --device cuda --dtype bf16 --with-controlnet \
  --input experiments/assets/baseline_sketch_wooden_handle_metal_ornament.png \
  --reference-image experiments/assets/reference_style_paper_cutout_teacup.png \
  --output-dir experiments/runs/issue7-controlnet \
  --strength 0.55 --seed 42 --num-inference-steps 30 --guidance-scale 7.5 \
  --scheduler euler --ip-adapter-scale 0.6 \
  --instantstyle-mode style_only --instantstyle-scale 0.8 \
  --controlnet-scale 0.5 --repeats 3
```

## 6. Issue #8 プレビューと仕上げの比較（`compare_preview_finish.py`）

通常 SDXL（30 ステップ・Euler・CFG 7.5）と SDXL 用 LCM-LoRA（`latent-consistency/lcm-lora-sdxl`・`LCMScheduler`・4〜8 ステップ・CFG 1.0〜2.0）を同一入力と 7 フレームの描画履歴で比べ、`preview -> finish -> preview` の切り替え時間と VRAM ピークを測る。

### 6.1 CPU での模擬実行（`--dry-run`）

```sh
python3 experiments/compare_preview_finish.py --dry-run \
  --size 512 --repeats 3 \
  --output-dir experiments/runs/issue8-dryrun
```

### 6.2 A100 / H100 実機での実行コマンド（Session B）

#7 と同じ GPU 機種（A100 または H100）に揃えて実行し、`manifest.json`・`comparison.html`・`contact_sheet_static.png`・`contact_sheet_replay.png` を回収する。

```sh
.venv-gpu/bin/python experiments/compare_preview_finish.py \
  --backend diffusers --device cuda --dtype bf16 \
  --size 1024 --strength 0.55 --seed 42 --repeats 3 \
  --output-dir experiments/runs/issue8-preview-finish
```

`#11`（推論サーバー）と `#16`（実機検証）向けの暫定プリセットと切り替え手順は `experiments/presets/mvp_inference_presets.json` にまとめている。

## 7. Issue #159 FLUX 3 Image Klein の環境構築と比較（`compare_flux3_dual_gpu.py`）

SDXL 1 基を基準とし、`black-forest-labs/flux-3-image-klein` の 1 基構成と 2 基並列構成を比較する。FLUX 3 エンジンは Diffusers の `ModularPipeline` と `load_components()` を使い、付属の Prompt Upsampler（`black-forest-labs/flux-3-image-klein-pup`）と `ComponentsManager` の CPU オフロードに対応する。

### 7.1 専用仮想環境 `.venv-flux3` の構築（SDXL 環境と分離）

SDXL との比較環境を壊さないため、既存の `.venv-gpu` は変更しない。FLUX 3 専用の仮想環境 `.venv-flux3` を作り、`experiments/requirements-flux3.txt` を導入する。

```sh
python3 -m venv .venv-flux3
.venv-flux3/bin/python -m pip install --upgrade pip
.venv-flux3/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu124 \
  "torch>=2.6.0,<2.8.0" "torchvision>=0.21.0,<0.23.0"
.venv-flux3/bin/python -m pip install -r experiments/requirements-flux3.txt
```

### 7.2 Hugging Face 事前アクセス確認（`--check-access`）

GPU VM を起動する前に `hf auth login` または読み取り専用の `HF_TOKEN` で認証し、`modular_model_index.json` と付属の Prompt Upsampler へアクセスできるか確認する。認証トークンは標準出力やログへ出力しない。

```sh
hf auth login
python3 -B experiments/compare_flux3_dual_gpu.py --check-access

# Prompt Upsampler の確認を省く場合
python3 -B experiments/compare_flux3_dual_gpu.py --check-access --flux3-disable-prompt-upsampler
```

### 7.3 CPU での模擬比較（`--dry-run`）と A100 / H100 実機実行

CPU 環境では `--dry-run` で 3 場面の入出力、ブラインド比較表、信頼性検証を確認できる。実機では `--flux3-cpu-offload auto` が既定であり、VRAM 48 GiB 未満の A100 40 GB では `ComponentsManager` の自動 CPU オフロードを有効にし、H100 80 GB では GPU 常駐で動かす。Prompt Upsampler は `--flux3-pup-model-id` で差し替え、`--flux3-disable-prompt-upsampler` で無効化できる。

```sh
# CPU での模擬比較（real_gpu_verified=false）
python3 -B experiments/compare_flux3_dual_gpu.py --dry-run \
  --size 64 --seeds 42,101,202 \
  --output-dir experiments/runs/issue159-dryrun

# A100 40 GB（1 基、自動 CPU オフロード）での実機比較
.venv-flux3/bin/python experiments/compare_flux3_dual_gpu.py \
  --backend flux3 --device cuda --dtype bf16 \
  --tracks flux3_1gpu --flux3-cpu-offload auto \
  --size 1024 --seeds 42,101,202 \
  --output-dir experiments/runs/issue159-a100-1gpu

# 2x H100 80 GB（GPU 常駐、1 基・2 基並列）での実機比較
.venv-flux3/bin/python experiments/compare_flux3_dual_gpu.py \
  --backend flux3 --device cuda --dtype bf16 \
  --tracks flux3_1gpu,flux3_2gpu_concurrent,flux3_2gpu_object_shard \
  --flux3-cpu-offload auto \
  --size 1024 --seeds 42,101,202 \
  --output-dir experiments/runs/issue159-h100-2gpu
```
