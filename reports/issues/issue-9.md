# Issue #9 報告: 常駐型 GPU 推論サーバーの実装と模擬検証

Issue #4 の画像生成 API と完全互換な常駐型 GPU 推論サーバー（`server/gpu_server.py`）とモジュール化した推論エンジン（`server/inference/`）を実装した。CPU スタブ実行とモック CUDA を使った自動テスト全 29 件、および起動済み `gpu_server` に対する `#4` 共通適合テストが通過した。開発用 VM には GPU がなく GCE 一時 VM の起動権限も不足している。そのため、実機の A100 / H100 上での SDXL 推論と Mac ブラウザからの接続確認は未実施であり、Issue #9 は開いたまま再開手順を末尾に残した。

## 実装構成とモジュール分割

後続の Issue #11 で素材別プロンプト、投げ縄範囲条件付け、`#7` の参考画像、`#8` のプレビュー・仕上げ設定切り替えを追加しやすいよう、HTTP・キュー層と推論エンジン層を分離した。

| ファイル | 役割 |
| --- | --- |
| `server/gpu_server.py` | `#4` API 準拠の HTTP/1.1 サーバー、起動時モデル常駐読み込み、単一 GPU 向け FIFO 実行キュー、待機中・実行中キャンセル、秘密情報を除外した構造化ログ |
| `server/inference/base.py` | `InferenceEngine` インターフェース、`ConditioningPlan` 拡張点、A100 / H100 限定検査、RGBA 合成・8 の倍数パディング／切り抜き・透過および投げ縄範囲外保護 |
| `server/inference/diffusers_engine.py` | NVIDIA A100 / H100 向け常駐 SDXL img2img エンジン、`torch.cuda.Event` 時間計測、`max_memory_allocated` による最大 VRAM 計測、`callback_on_step_end` によるステップ間停止、CUDA OOM 捕捉とキャッシュ解放 |
| `server/inference/stub_engine.py` | Python 標準ライブラリのみで動作する決定的スタブエンジン（`--backend stub`） |
| `docs/api/gpu-server.md` | A100 / H100 での起動、SSH ポート転送（`127.0.0.1:18000 -> 127.0.0.1:8000`）、Mac ブラウザ接続、適合テスト、停止手順 |
| `tests/api/test_gpu_server.py` | 常駐再利用、ヘルス 4 状態、キュー・ステップ停止、モック CUDA での A100 / H100 判定・OOM・キャンセル、1024x1024 基準スケッチ往復、ログ秘匿の自動テスト |

## 完了条件の確認結果

開発環境（Ubuntu 24.04、Python 3.12.3、CPU のみ）で以下を実行した。

- API 単体・統合テスト一式（`python3 -B -m unittest discover -s tests/api -v`）: 29 件すべて通過。
- 起動済み `server.gpu_server --backend stub` への `#4` 共通適合テスト（`ASSETINK_API_URL=http://127.0.0.1:18130 python3 -B -m unittest tests/api/test_conformance.py -v`）: 対象 9 件すべて通過（テスト用サーバー専用の障害注入 3 件のみ自動スキップ）。

完了条件ごとの確認状況は次のとおりである。

1. 起動・接続・停止手順とログの秘匿: 手順を `docs/api/gpu-server.md` に整理した。`Authorization` ヘッダー、プロンプト本文、Base64 画像がサーバーログへ出力されないことを自動テストで確認した。実機 A100 / H100 と Mac ブラウザ間の接続確認は未実施である。
2. `#4` 共通テスト通過と連続 2 枚での常駐再利用: `server.gpu_server --backend stub` で `#4` 共通適合テストが通過した。`layer_01 rev=1` と `layer_02 rev=4` の連続送信で ID を取り違えず、`model_load_count == 1` のままモデルを再読み込みしないことをスタブおよびモック CUDA の双方で確認した。
3. 適用設定と段階別の時間・VRAM 計測: 全応答に `applied_settings`（使用モデル、スケジューラー、精度、ステップ数、`strength`、`guidance_scale`、`seed`、透過維持、最大 VRAM）と段階別所要時間（`queue_ms`、`preprocess_ms`、`gpu_ms`、`encode_ms`、`total_ms`）を返した。モック CUDA 環境で `torch.cuda.Event` による `gpu_ms` と `max_memory_allocated` の記録を確認した。
4. 待機中・実行中の停止とエラー処理: 単一 GPU FIFO キュー上で待機中ジョブ（`previous_state: "queued"`）と実行中ジョブ（`previous_state: "running"`）をそれぞれ `POST /jobs/{request_id}/cancel` で `409 JOB_CANCELLED` として停止でき、直後の通常生成が成功することを確認した。モック CUDA で Diffusers の `callback_on_step_end` による `pipe._interrupt = True` と途中終了、CUDA OOM 時の `torch.cuda.empty_cache()` 実行と `503 GPU_OUT_OF_MEMORY` 返却、実効ステップ数 0 の `422 UNSUPPORTED_SETTING` 返却、および A100 / H100 以外の GPU（L4・T4・RTX 4090）拒否を確認した。
5. 基準スケッチの往復: Issue #2 の 1024x1024 透過スケッチ（`experiments/assets/baseline_sketch_wooden_handle_metal_ornament.png`）を `POST /generate` で往復させ、寸法 `1024x1024` と透明背景 `(0, 0, 0, 0)` の保持をスタブで確認した。

## 後続作業への引き継ぎと実機確認の再開手順

`#10` とは `http://127.0.0.1:18000` で同一 API 仕様のまま接続できる。スタブ確認は `python3 -m server.gpu_server --host 127.0.0.1 --port 18000 --backend stub --wait-ready` で即時に行える。`#11` は `server/inference/base.py` の `ConditioningPlan` と `server/inference/diffusers_engine.py` を拡張して素材マスク、投げ縄範囲、参考画像、プレビュー・仕上げ設定を組み込む構成とした。

未確認の実機項目は次のとおりである。

- A100 または H100 上での SDXL 読み込みと実測の所要時間・最大 VRAM
- 実機 GPU での実行中キャンセルと後続リクエストの復旧
- Mac ブラウザ（`#10`）から接続して `#2` のスケッチ 1 枚を送り画面で確認する往復試験

`experiments/gpu_plan.md` の手順で一時 VM を確保した後、次を実行して再開する。

```sh
# 1) A100 / H100 VM 上で起動
.venv-gpu/bin/python -m server.gpu_server --host 127.0.0.1 --port 8000 --backend diffusers --dtype bf16

# 2) 手元 Mac で SSH ポート転送
gcloud compute ssh "$VM" --project="$PROJECT" --zone="$ZONE" -- \
  -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18000:127.0.0.1:8000

# 3) 手元 Mac で共通適合テストを実行
ASSETINK_API_URL=http://127.0.0.1:18000 python3 -B -m unittest tests/api/test_conformance.py -v
```
