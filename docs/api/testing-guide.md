# テスト用サーバー起動・障害再現・共通適合テスト手順

Python 3.12 の標準ライブラリのみで動作するため、追加パッケージをインストールせずに Linux 開発機と Mac のどちらでもそのまま実行できる。

## 1. テスト用サーバーの起動（`#4`・`#10`・`#12`・`#13` 共通）

リポジトリ直下で次のコマンドを実行する。

```sh
python3 -m server.mock_server --host 127.0.0.1 --port 18000
```

主な起動オプションは次のとおり。

- `--max-concurrent 4`: 同時実行ジョブ数の上限（逆順応答を再現するには 2 以上、キュー待機キャンセルを試す場合は 1 も選べる）
- `--initial-status ready`: 初期 `/health` 状態（`starting`, `ready`, `busy`, `error`）
- `--default-delay-ms 0`: 全 `/generate` リクエストに適用する既定の疑似 GPU 遅延（ミリ秒）
- `--allow-origin https://example.local`: ループバック以外のオリジンを追加許可する場合に指定

## 2. Mac のブラウザから保護機能を無効にせず疎通確認する手順

別の端末で画面側の静的サーバー（確認用ページ `/api-probe` を内蔵）を起動する。

```sh
python3 -m server.web_server --host 127.0.0.1 --port 4173
```

1. Mac の Chrome または Safari を通常設定（CORS やセキュリティフラグを変更しない状態）で開く。
2. `http://127.0.0.1:4173/api-probe`（または `http://localhost:4173/api-probe`）を開く。
3. API URL 欄が `http://127.0.0.1:18000` であることを確認し、画面のボタンを順に押す。
   - `1. GET /health`: 接続状態 `ready` の取得を確認する。
   - `2. GET /capabilities`: `preview` / `finish` と最大解像度の取得を確認する。
   - `3. POST /generate`: `fixtures/api/request_full_with_ref.json`（64x64 木の柄＋金属の飾り＋投げ縄マスク）を送信し、市松模様の背景上で透過部分と投げ縄範囲外が変わらないことを確認する。
   - `4. 逆順応答`: 同一 `layer_id="layer_01"` の `edit_revision=1`（500 ms 遅延）と `edit_revision=2`（40 ms 遅延）を並列送信し、`rev=2` が `rev=1` より早く届き、`rev=1` が後から届くことを確認する。
   - `5. 実行中ジョブを途中停止`: 3000 ms 遅延ジョブを開始し、150 ms 後に `POST /jobs/{request_id}/cancel` を送って `409 JOB_CANCELLED` で停止することを確認する。
   - `6. 切断シミュレーション`: `fault: "drop_connection"` で TCP 切断を再現し、`fetch()` のネットワークエラー処理を確認する。

## 3. 障害再現レシピ（`#10`・`#12`・`#13` 向け）

各障害はリクエスト本文の `mock` オブジェクト、専用 HTTP ヘッダー（`X-AssetInk-Mock-Delay-Ms`、`X-AssetInk-Mock-Queue-Delay-Ms`、`X-AssetInk-Mock-Fault`）、または `POST /_mock/config` のいずれでも制御できる。

### 3-1. 同一レイヤーの新旧 2 件を逆順で返す（`#12`・`#13`）

```sh
python3 - <<'PY'
import copy, json, threading, time, urllib.request
from pathlib import Path

base = json.loads(Path("fixtures/api/request_whole_no_ref.json").read_text())
old_req = copy.deepcopy(base)
old_req.update({"request_id": "ooo-rev1", "layer_id": "layer_01", "edit_revision": 1, "mock": {"delay_ms": 500}})
new_req = copy.deepcopy(base)
new_req.update({"request_id": "ooo-rev2", "layer_id": "layer_01", "edit_revision": 2, "mock": {"delay_ms": 30}})

def send(payload):
    req = urllib.request.Request(
        "http://127.0.0.1:18000/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as r:
        d = json.loads(r.read())
        print(f"arrived: layer={d['layer_id']} rev={d['edit_revision']} req={d['request_id']} gpu_ms={d['timings']['gpu_ms']}")

t1 = threading.Thread(target=send, args=(old_req,))
t2 = threading.Thread(target=send, args=(new_req,))
t1.start()
time.sleep(0.05)
t2.start()
t1.join(); t2.join()
PY
```

### 3-2. 実行中ジョブおよび待機中ジョブの途中停止（`#10`・`#12`・`#13`）

- 実行中キャンセル: `"mock": {"delay_ms": 3000}` で `POST /generate` を送り、実行中に `curl -X POST http://127.0.0.1:18000/jobs/<request_id>/cancel` を呼ぶ。キャンセル応答は `previous_state: "running"`、生成応答は `409 JOB_CANCELLED` となる。
- 待機中キャンセル: `"mock": {"queue_delay_ms": 3000}` を付けるか、`curl -X POST http://127.0.0.1:18000/_mock/config -H 'Content-Type: application/json' -d '{"max_concurrent_jobs": 1}'` の状態で 2 件目を送り、`POST /jobs/<2件目のrequest_id>/cancel` を呼ぶ。キャンセル応答は `previous_state: "queued"` となる。

### 3-3. 通信切断・サーバーエラー・GPU メモリ不足・ヘルス状態遷移（`#10`）

- TCP 切断: `"mock": {"fault": "drop_connection"}`（または `"delay_ms": 200, "fault": "drop_after_delay"`）
- HTTP 500: ヘッダー `X-AssetInk-Mock-Fault: server_error` または `"mock": {"fault": "server_error"}`
- HTTP 503（サービス停止）: `"mock": {"fault": "service_unavailable"}`
- HTTP 503（GPU メモリ不足）: `"mock": {"fault": "oom"}`（`error_code: "GPU_OUT_OF_MEMORY"`, `retryable: true`）
- `/health` の `starting` / `error` 再現と復帰:

```sh
curl -sS -X POST http://127.0.0.1:18000/_mock/config -H 'Content-Type: application/json' -d '{"health_status": "starting"}'
curl -i http://127.0.0.1:18000/health
curl -sS -X POST http://127.0.0.1:18000/_mock/reset -H 'Content-Type: application/json' -d '{}'
```

## 4. 共通適合テストの実行手順（`#4` と実機 `#9` で共用）

### テスト用サーバー自動起動での全テスト実行

```sh
python3 -m unittest discover -s tests/api -v
```

### 起動済みのテスト用サーバーまたは実機 GPU サーバー（`#9`）への実行

```sh
ASSETINK_API_URL=http://127.0.0.1:18000 python3 -m unittest tests/api/test_conformance.py -v
```

CLI 引数でも同じテストを実行できる。

```sh
python3 -m tests.api.test_conformance --base-url http://127.0.0.1:18000
```

テストスイートは最初に `GET /capabilities` を照会する。`features.mock_fault_injection` が `false` の実機 GPU サーバーでは、テスト専用の障害注入ケースだけを自動でスキップする。それ以外の共通検証項目（ヘルス確認と機能照会、共通サンプルの往復と ID 引き継ぎ、不正入力エラー、CORS プリフライト）はそのまま実行する。

## 5. 共通サンプル（`fixtures/api/`）の再生成

```sh
python3 fixtures/api/generate_fixtures.py
```

`wood_metal_sketch.png`（64x64 RGBA）、`mat_wood_mask.png`、`mat_metal_mask.png`、`region_metal_lasso_mask.png`、`reference_style.png`、リクエスト JSON 3 種、および SHA-256 と代表画素を記録した `manifest.json` を決定的に再生成する。
