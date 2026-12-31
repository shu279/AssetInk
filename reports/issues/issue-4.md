# Issue #4 報告: 画像生成 API の入出力仕様と GPU なしのテスト用サーバー

画像生成 API（`v0.1.0`）の入出力仕様と、Python 3.12 標準ライブラリのみで動作するテスト用サーバー一式を実装した。あわせて純 Python の PNG コーデック、共通サンプル、共通適合テストを整備し、Linux 開発機で単体テストと適合テストの全 22 件が通過した。Mac の Chrome と Safari での実機ブラウザ確認は開発機に実機がないため未実施であり、再開手順を末尾に残した。

## キャンバス担当との共通契約とサンプル

`#3`・`#5`・`#6` の担当（`@canvas`）とボード上で合意した座標系、画像形式、透過、マスクの仕様を実装と共通サンプル（`fixtures/api/`）へ反映した。

- 座標系と寸法: 左上を原点 `(0, 0)` とし、画素 `(x, y)` の中心を `(x + 0.5, y + 0.5)` とする。画像の縦横ピクセル数は正の整数とし、ズーム・パン・`devicePixelRatio` などの表示変換では元画像の寸法を変えない。受け付け可能な最小・最大寸法は `GET /capabilities` で返す（既定値は `64x64` から `2048x2048`）。
- 画像と透過: 8 bit/ch の RGBA PNG（color type 6、bit depth 8、sRGB）にストレートアルファを用い、`*_png_base64` フィールドには `data:image/png;base64,` を付けない生の標準 Base64 文字列を入れる。完全透明画素（`A == 0`）は `(0, 0, 0, 0)` に正規化し、半透明画素（`1 <= A <= 254`）はアルファ値を維持する。
- マスクと ID: 素材マスク（`materials[].mask_png_base64`）と投げ縄範囲マスク（`region_mask_png_base64`）は、入力画像と縦横ピクセル数が一致する 8 bit RGBA PNG（対象内 `(255, 255, 255, 255)`、対象外 `(0, 0, 0, 0)`）を標準とし、8 bit グレースケール PNG も受理する。`request_id`、`layer_id`、レイヤーごとの非負整数 `edit_revision`、生成モード（`preview`・`finish`）を応答まで引き継ぐ。

共通サンプルは `fixtures/api/generate_fixtures.py` で決定的に生成した。`64x64` の透過キャンバス上に木の柄（`mat_wood`）と金属の飾り（`mat_metal`）を隣り合わせで配置した PNG 群を用意した。各素材は 768 画素で重なりがなく、木の左端に `A=128`、金属の右端に `A=160` の半透明画素を含む。加えて、参考画像あり・なし・投げ縄範囲ありの 3 種類のリクエスト JSON と検証用マニフェスト（`manifest.json`）を保存した。

## 実装したエンドポイントと機能

| 対象 | ファイル | 内容 |
| --- | --- | --- |
| API 仕様と手順書 | `docs/api/spec.md`, `docs/api/testing-guide.md` | 4 つの共通 API、CORS ポリシー、エラーコード一覧、障害再現・テスト実行手順 |
| PNG コーデック | `server/png_codec.py` | 5 種の PNG フィルタ復元、RGBA・RGB・グレースケール・インデックス形式の読み込み、CRC 検証、ストレートアルファ PNG 出力 |
| 共通プロトコル検証 | `server/protocol.py` | `GET /capabilities` 定義、リクエスト・応答スキーマ検証、エラーコード整形、ループバック中心の CORS 判定 |
| テスト用サーバー | `server/mock_server.py` | `GET /health`、`GET /capabilities`、`POST /generate`、`POST /jobs/{request_id}/cancel`、決定的なスタイライズ出力、遅延・逆順・停止・切断・エラー再現 |
| ブラウザ確認用サーバー | `server/web_server.py` | 静的ファイル配信に加え、別オリジンから CORS 疎通・画像往復・逆順・停止・切断を試せる `/api-probe` ページを提供 |
| 共通サンプルと適合テスト | `fixtures/api/`, `tests/api/` | 64x64 サンプル一式と、テスト用サーバー・実機 GPU サーバーの両方に向けて実行できる適合テスト |

`POST /generate` の応答には `applied_settings` に加え、サーバー単一の単調時計で計測した段階別の所要時間（`queue_ms`、`preprocess_ms`、`gpu_ms`、`encode_ms`、`total_ms`）を含めた。投げ縄範囲マスクを指定した場合、範囲外の画素は入力画像と 1 バイトの差もなく保存される。

## 完了条件の確認結果

開発環境（Ubuntu 24.04、Python 3.12.3、CPU のみ）で以下を実行し、自動テストの通過を確認した。

- 単体テストと共通適合テスト一式（`python3 -m unittest discover -s tests/api -v`）: 22 件すべて通過（約 2.3 秒）。
- 起動済みのテスト用サーバーに対する外部 URL 適合テスト（`ASSETINK_API_URL=http://127.0.0.1:18000 python3 -m unittest tests/api/test_conformance.py -v` および `python3 -m tests.api.test_conformance --base-url http://127.0.0.1:18000`）: 11 件すべて通過。

完了条件ごとの確認状況は次のとおりである。

1. サンプルからの復元（寸法、透過、素材領域、生成範囲、全体・素材プロンプト、参考画像の省略）: 模擬テストで確認済み。`request_full_with_ref.json`、`request_whole_no_ref.json`、`request_finish_lasso_no_ref.json` の復号と再符号化で一致を確認した。
2. 対応機能の照会と不正入力エラー応答: 模擬テストで確認済み。`GET /capabilities` の応答に加え、未対応モード（`422 UNSUPPORTED_MODE`）、範囲外設定・未定義設定（`422 UNSUPPORTED_SETTING`）、壊れた PNG（`400 INVALID_PNG`）、`data:` 接頭辞付き Base64（`400 INVALID_BASE64`）、素材マスクと範囲マスクの寸法不一致（`422 MASK_DIMENSION_MISMATCH`）を仕様例とテストの双方で検証した。
3. GPU なしでの逆順応答・途中停止・切断・エラー再現: 模擬テストで確認済み。同一 `layer_id="layer_01"` で `edit_revision=1`（450 ms 遅延）と `edit_revision=2`（20 ms 遅延）を並列送信し、`rev=2` が `rev=1` より早く到着することを確認した。実行中ジョブおよび待機中ジョブの `POST /jobs/{request_id}/cancel` が `409 JOB_CANCELLED` で停止して後続生成が正常動作すること、`drop_connection` と `drop_after_delay` で TCP 切断を再現できること、`500 INTERNAL_ERROR` と `503 GPU_OUT_OF_MEMORY`、`/health` の 4 状態遷移も検証した。
4. Mac ブラウザからの保護機能有効での接続・送受信・停止: 自動テストでは `http://127.0.0.1:4173` と `http://localhost:4173` に対する `OPTIONS` プリフライト（`204`）と許可外オリジン拒否（`403 ORIGIN_NOT_ALLOWED`）、および `/api-probe` 配信を確認した。Mac の Chrome と Safari 実機での画面操作は未確認である。
5. テスト用と実機用の両方に実行できる共通適合テスト: 実装・確認済み。`GET /capabilities` の `features.mock_fault_injection` を見てテスト専用の障害注入ケースだけを切り替えるため、`#9` の実機 GPU サーバーへそのまま実行できる。

## 後続作業への引き継ぎと未確認項目の再開手順

`#9` では `ASSETINK_API_URL=http://127.0.0.1:18000 python3 -m unittest tests/api/test_conformance.py -v` を実機サーバーへ実行し、共通サンプルの寸法・透過・ID 引き継ぎ・不正入力応答の一致を検証する。`#10`・`#12`・`#13` では `python3 -m server.mock_server --host 127.0.0.1 --port 18000` を起動し、`docs/api/testing-guide.md` の手順で遅延、逆順応答、停止、切断、ヘルス状態遷移を再現する。

Mac 実機で未確認の項目を再開する際は、2 つの端末で次を実行し、通常設定の Chrome と Safari で `http://127.0.0.1:4173/api-probe` を開いてボタン 1 から 6 までを順に確認する。

```sh
python3 -m server.mock_server --host 127.0.0.1 --port 18000
python3 -m server.web_server --host 127.0.0.1 --port 4173
```
