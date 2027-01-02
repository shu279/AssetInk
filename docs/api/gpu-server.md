# GPU 推論サーバーの起動・接続・停止手順（Issue #9・#11）

`server/gpu_server.py` は、Issue #4 で定めた画像生成 API（`v0.1.0`）を実装する常駐型サーバーである。起動時に SDXL モデル本体と LCM-LoRA を 1 回だけ読み込み、`preview` と `finish` の切り替え、素材ごとの領域条件付け、投げ縄範囲保護、任意の参考画像反映を 1 件ずつ順番に処理する。

## 1. 実行環境と GPU の制約

画像生成（`--backend diffusers`）に使える GPU は NVIDIA A100（`a2-highgpu-1g`）または NVIDIA H100（`a3-highgpu-1g`）に限る。起動時に `torch.cuda.get_device_name(0)` を確認し、それ以外の GPU または CUDA 非対応環境ではエラー状態へ遷移して推論を行わない。一時 VM の作成・権限確認・削除手順は `experiments/gpu_plan.md` と `.agents/skills/manage-gpu-resources/SKILL.md` に従う。

推論用 VM 側の Python 環境は `experiments/requirements-gpu.txt` で用意する。

```sh
python3 -m venv .venv-gpu
.venv-gpu/bin/pip install --upgrade pip
.venv-gpu/bin/pip install --index-url https://download.pytorch.org/whl/cu124 \
  "torch>=2.5.0,<2.7.0" "torchvision>=0.20.0,<0.22.0"
.venv-gpu/bin/pip install -r experiments/requirements-gpu.txt
```

FLUX 3 Image Klein（`--backend flux3`）を使う場合は、SDXL 用の `.venv-gpu` を変更せず、専用の仮想環境 `.venv-flux3` を `experiments/requirements-flux3.txt` で別に用意する。Diffusers の `ModularPipeline` と `load_components()` に依存するパッケージ構成が SDXL 環境と異なるためである。

```sh
python3 -m venv .venv-flux3
.venv-flux3/bin/python -m pip install --upgrade pip
.venv-flux3/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu124 \
  "torch>=2.6.0,<2.8.0" "torchvision>=0.21.0,<0.23.0"
.venv-flux3/bin/python -m pip install -r experiments/requirements-flux3.txt
```

`black-forest-labs/flux-3-image-klein` と付属の Prompt Upsampler（`black-forest-labs/flux-3-image-klein-pup`）はアクセス申請が必要なリポジトリである。GPU VM を起動する前に `hf auth login` または読み取り専用の `HF_TOKEN` で認証し、`--check-access` で `modular_model_index.json` を取得できるか確認する。

```sh
hf auth login
python3 -B experiments/compare_flux3_dual_gpu.py --check-access
```

## 2. 起動方法

### 2-1. A100 / H100 VM で推論サーバーを起動する

推論プロセスは GPU VM のループバック（`127.0.0.1:8000`）で待ち受ける。HTTP ポートを起動直後に開き、バックグラウンドで SDXL を読み込むため、`GET /health` は読み込み中に `503`（`status: "starting"`）、読み込み完了後に `200`（`status: "ready"`）を返す。

```sh
.venv-gpu/bin/python -m server.gpu_server \
  --host 127.0.0.1 \
  --port 8000 \
  --backend diffusers \
  --model-id stabilityai/stable-diffusion-xl-base-1.0 \
  --scheduler euler \
  --dtype bf16
```

読み込み完了までポート受付を待ちたい場合は `--wait-ready` を付ける。ローカルキャッシュのみを使う場合は `--local-files-only` を付ける。Issue #11 で追加した主な起動オプションは次のとおりである。

- `--presets-path experiments/presets/mvp_inference_presets.json`: Issue #8 のプリセット JSON を読み込み、`GET /capabilities` のモード別既定値と機能フラグへ反映する。
- `--preview-no-cfg`: `preview` を `guidance_scale=1.0` の高速設定で動かし、`GET /capabilities` の `modes.preview.supports_negative_prompt` を `false` に設定する。
- `--reference-image-mode {instantstyle,ip_adapter,disabled}`: 参考画像の反映方式を切り替える。`disabled` を選ぶと文章のみ生成へ固定し、参考画像付きリクエストを `422` で拒否する。
- `--regional-feather-radius 1`: 隣り合う素材領域の境界を滑らかに合成するフェザー幅（0〜4 px、既定 1 px）。
- `--preload-ip-adapter {off,background,sync}`: 常駐 IP-Adapter 重みの起動時プリロード方式を選ぶ（CLI 既定は `off`、Studio A100 の `server/studio/prepare.sh` では `background` を指定して起動遅延なしで初回参照待ち時間を短縮する）。
- `--preview-preset {lcm_default,nonlcm_karras_fast,nonlcm_karras_detail}`: プレビュー推論プリセットを切り替える（CLI 既定は `lcm_default`、Studio A100 の `server/studio/prepare.sh` では `nonlcm_karras_fast` を指定）。
- `--enable-texture-prior`: 推論時のテクスチャ事前条件付けを有効化する（CLI 既定は無効、Studio A100 の `server/studio/prepare.sh` では有効化）。

Issue #158 のローカルプロンプト提案（`POST /suggest-prompts`）を有効にする場合は、次の起動オプションを指定する。既定では無効であり、`GET /capabilities` は `features.prompt_suggestions: false`、`POST /suggest-prompts` は HTTP `422`（`UNSUPPORTED_FEATURE`）を返す。

- `--enable-prompt-suggestions`: `POST /suggest-prompts` を有効化し、`GpuShareArbitrator` を通じて画像生成と調停する。実行中の手動 `finish` は中断せず、待機中の自動プレビューより最新の提案要求を優先する。
- `--prompt-suggester-backend {heuristic,local_llm}`: 提案バックエンドを選ぶ。既定は外部依存不要の `heuristic` である。GPU 上でローカル LLM を常駐させる場合は `local_llm` を指定する。
- `--prompt-suggester-model Qwen/Qwen2.5-1.5B-Instruct`: `local_llm` 利用時に読み込む Hugging Face モデル ID を指定する。外部 LLM API へは一切送信しない。
- `--prompt-suggester-quantization {none,4bit,8bit}`: `local_llm` の量子化方式を選ぶ（既定 `none`）。

Issue #159 の FLUX 3 バックエンドおよび 2 基 GPU 並列実行を有効にする場合は、次の起動オプションを指定する。既定は 1 基 GPU の SDXL 構成を維持する。

- `--backend {diffusers,flux3,stub}`: `flux3` を選ぶと FLUX 3 Image Klein（既定モデル `black-forest-labs/flux-3-image-klein`）を Diffusers の `ModularPipeline` と `load_components()` で読み込む。専用の仮想環境 `.venv-flux3` や CUDA が不足している環境ではクラッシュせず、`GET /health` が HTTP `503`（`error.code: "FLUX3_DEPENDENCY_MISSING"`）で対処手順を返す。
- `--flux3-cpu-offload {auto,always,never}`: `ComponentsManager` による CPU オフロード方針を指定する。既定の `auto` は VRAM 48 GiB 未満の A100 40 GB で自動 CPU オフロードを有効にし、H100 80 GB では GPU 常駐を保つ。
- `--flux3-pup-model-id black-forest-labs/flux-3-image-klein-pup`: 付属の Prompt Upsampler の Hugging Face モデル ID を指定する。
- `--flux3-disable-prompt-upsampler`: Prompt Upsampler の読み込みと実行を無効にする。
- `--dual-gpu`: 2 基の常駐エンジンを `DualGpuInferenceScheduler` で並列運用する。GPU 0 が連続プレビュー（`preview`・`stream_preview`）、GPU 1 がペン上げ後の高精細プレビューと手動 `finish` を担当する。片系 GPU が停止しても残る 1 基へ自動フェイルオーバーし、その状態を `GET /health` の `dual_gpu` ブロックで公開する。
- `--dual-gpu-devices cuda:0,cuda:1`: `--dual-gpu` で割り当てる 2 基の CUDA デバイスをカンマ区切りで指定する。
- `--dual-gpu-object-sharding`: 2 基とも正常稼働しているときに、重ならない複数素材の領域を GPU 0 と GPU 1 へ分割並列実行する（既定無効）。

`--backend flux3` は Material Texture Prior（`--enable-texture-prior`）に依存しない。`--enable-texture-prior` を併用しても無効として扱い、`GET /health` の `texture_prior_enabled` と `GET /capabilities` の `flux3.depends_on_texture_prior` は常に `false` を返す。`GET /capabilities` の `flux3` ブロックには、読み込み後の `pipeline_architecture`、`prompt_upsampler_enabled`、`prompt_upsampler_model_id`、`prompt_upsampler_mode`、`cpu_offload_policy`、`cpu_offload_enabled`、`execution_strategy` も反映される。

A100 40 GB で自動 CPU オフロードを使う 1 基起動と、2x H100 で 2 基並列とローカルプロンプト提案を組み合わせる起動例を次に示す。

```sh
# A100 40 GB（1 基、自動 CPU オフロード有効）
.venv-flux3/bin/python -m server.gpu_server \
  --host 127.0.0.1 \
  --port 8000 \
  --backend flux3 \
  --flux3-cpu-offload auto

# 2x H100 80 GB（2 基並列・GPU 常駐 + ローカルプロンプト提案）
.venv-flux3/bin/python -m server.gpu_server \
  --host 127.0.0.1 \
  --port 8000 \
  --backend flux3 \
  --flux3-cpu-offload auto \
  --dual-gpu \
  --dual-gpu-devices cuda:0,cuda:1 \
  --enable-prompt-suggestions \
  --prompt-suggester-backend local_llm \
  --prompt-suggester-model Qwen/Qwen2.5-1.5B-Instruct \
  --prompt-suggester-quantization 4bit
```

### 2-2. GPU なしの環境でスタブ起動する

Python 3.12 標準ライブラリのみで同じ HTTP API・キュー・キャンセル処理を検証できる。

```sh
python3 -m server.gpu_server --host 127.0.0.1 --port 18000 --backend stub --wait-ready
```

## 3. SSH ポート転送と Mac ブラウザからの接続

手元の Mac から GPU VM の `127.0.0.1:8000` をローカルの `127.0.0.1:18000` へ転送する。外部 IP のない VM では `--zone="$ZONE"` の直後に `--internal-ip` または `--tunnel-through-iap` を加える。

```sh
gcloud compute ssh "$VM" --project="$PROJECT" --zone="$ZONE" -- \
  -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18000:127.0.0.1:8000
```

転送確立後、手元の Mac で接続状態を確認する。

```sh
curl -i http://127.0.0.1:18000/health
curl -sS http://127.0.0.1:18000/capabilities
```

Mac の Chrome または Safari から画像往復を試す場合は、別端末で画面サーバーを起動して `http://127.0.0.1:4173/api-probe`（または `#10` 以降の `http://127.0.0.1:4173/`）を開き、API URL に `http://127.0.0.1:18000` を指定する。既定でループバックオリジンを CORS 許可しているため、ブラウザの保護機能を無効にする必要はない。

```sh
python3 -m server.web_server --host 127.0.0.1 --port 4173
```

## 4. 共通適合テストと基準スケッチの往復確認

Issue #4 と同じ共通適合テストをそのまま実行できる。`features.mock_fault_injection` が `false` であるため、テスト用サーバー専用の障害注入ケースだけは自動でスキップされる。

```sh
ASSETINK_API_URL=http://127.0.0.1:18000 python3 -B -m unittest tests/api/test_conformance.py -v
```

Issue #2 の 1024x1024 基準スケッチ（`experiments/assets/baseline_sketch_wooden_handle_metal_ornament.png`）を 1 枚送って結果と計測値を確認する例を次に示す。

```sh
python3 - <<'PY'
import base64, json, urllib.request
from pathlib import Path

img_b64 = base64.b64encode(
    Path("experiments/assets/baseline_sketch_wooden_handle_metal_ornament.png").read_bytes()
).decode("ascii")
payload = {
    "request_id": "verify-baseline-001",
    "layer_id": "layer_01",
    "edit_revision": 1,
    "mode": "finish",
    "image_png_base64": img_b64,
    "global_prompt": "pop dark illustration, clean vector shading, game prop asset",
    "negative_prompt": "photorealistic, blurry, watermark, text",
    "settings": {"steps": 24, "strength": 0.55, "guidance_scale": 7.5, "seed": 42},
}
req = urllib.request.Request(
    "http://127.0.0.1:18000/generate",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=180) as resp:
    data = json.loads(resp.read().decode("utf-8"))
print("status:", data["status"], "size:", data["width"], "x", data["height"])
print("timings:", json.dumps(data["timings"]))
print("applied_settings:", json.dumps(data["applied_settings"]))
PY
```

## 5. 素材入れ替え診断と境界の混ざり確認（Issue #11）

隣り合う木（`mat_wood`）と金属（`mat_metal`）の作例で素材の指定だけを入れ替え、各領域の変化量と境界の混ざり範囲を診断できる。あわせて、投げ縄範囲外の不変性と透過・半透明アルファの維持も検証する。

```sh
# ローカルのスタブエンジンで診断する
python3 -m server.inference.swap_diagnostic

# 起動済みの A100 / H100 推論サーバーへ実行する
python3 -m server.inference.swap_diagnostic --base-url http://127.0.0.1:18000
```

参考画像を指定したリクエストでは、推論終了時（エラーや停止を含む）に `unload_ip_adapter()` で重みを外すため、直後の文章のみ生成や別の参考画像へ前の画像が混ざらない。

## 6. 停止方法とログの扱い

- 推論サーバーの停止: GPU VM 上の `server.gpu_server` を `Ctrl+C`（`SIGINT`）で終了する。待機中および実行中のジョブへ停止信号を送り、HTTP サーバーとワーカースレッドを閉じる。
- SSH トンネルの停止: 手元の `gcloud compute ssh ... -L` プロセスを `Ctrl+C` で終了する。
- 一時 VM の削除: 計測結果と画像を回収した後、作成時の記録（ID・名前・ラベル・ディスク）を照合してから一時 VM を削除する。
- 秘密情報と画像の非出力: サーバーの標準エラーログには `request_id`、`layer_id`、`edit_revision`、段階別の所要時間、最大 VRAM といった運用指標のみを出力する。認証ヘッダー、トークン、プロンプト本文、`POST /suggest-prompts` の入力文や提案候補、Base64 画像データは出力しない。
