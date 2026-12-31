# Issue #12 作業報告: 描画を上書きしない 5 秒間隔のレイヤー別自動プレビュー実装

描画レイヤーと確定済みの絵を上書きせず、5 秒ごとに変更のあったレイヤーだけを選んで自動プレビューを更新するスケジューラーと計測機能を `web/src/editor/` に実装した。上限 10 枚までの複数レイヤーを個別に追跡し、自動生成がオフのレイヤーや変更のないレイヤーにはリクエストを送らない。処理が 5 秒を超過しても古い入力をためずに最新の編集内容だけを送り、古い応答・削除済みレイヤー・停止後や手動確定後の応答を破棄する二重検証を備えている。開発環境（Ubuntu 24.04）にはブラウザ、Node.js、実機 GPU がない。本環境では静的検証と HTTP 配信、Python テストを確認し、Mac 実機ブラウザと Sidecar・実機 GPU サーバーでの動作を未確認として残した。

## 変更ファイルと責務

`web/src/app.js` はすでに `initEditorConnection()` を呼ぶ構成のため、アプリ本体やキャンバス側コードには触れずに自動プレビューを組み込めた。共通ファイルの変更は `web/tests/index.html` のテスト読み込み 1 行のみである。

| 対象 | ファイル | 内容 |
| --- | --- | --- |
| 5 秒スケジューラーと計測 | `web/src/editor/autoPreviewScheduler.js` | レイヤー別の差分判定、5 秒タイマー、超過時の間引き、非同期デコード前後の鮮度検証、`#16` 向け計測集計 |
| 接続管理との連携 | `web/src/editor/connectionManager.js`, `index.js` | `generation:stop_requested` 同期通知、`getDocumentEpoch()`、素材マスク・参考画像の送信連携、`app.autoPreview` 公開 |
| パネル表示と計測コピー | `web/src/editor/connectionPanel.js`, `editor.css` | 自動更新の稼働表示、即時更新ボタン、`#16` 向け計測ログの閲覧と Markdown/JSON コピー |
| ブラウザ内テスト | `web/tests/autoPreview.test.js`, `web/tests/index.html` | 7 件のモック検証テストと、起動中サーバーへの任意のライブ連携テスト 2 件 |

## 完了条件に対する設計と動作

### 1 枚から 10 枚までの差分更新と不要送信の抑止

`AutoPreviewScheduler` は既定 5000 ms（テスト用に時計とタイマーを差し替え可能）ごとに `layerStore.getLayers()` の全レイヤーを走査する。次の条件をすべて満たすレイヤーだけを送信対象とする。

- レイヤー個別の `autoPreviewEnabled` が `true` である
- 未編集の初期状態（`editRevision === 0`）ではない
- `editRevision` またはレイヤー別の設定指紋（`computeLayerSettingsFingerprint`）が前回の適用済み状態から変化している

設定指紋には `globalPrompt`、`negativePrompt`、`referenceImage` のハッシュに加え、そのレイヤーの `semanticMask` に塗られている素材だけのメタデータを含めた。このため、木の素材プロンプトを変更したときは木を塗ったレイヤーだけが更新され、金属だけを塗った別レイヤーには不要なリクエストを送らない。

### 連続描画の非阻害、5 秒超過時の間引き、旧応答の破棄

手描きの線は `CanvasEngine` が入力のたびに `drawingCanvas` と `strokeCanvas` へ即座に描く。プレビューの送受信と PNG デコードは非同期に実行し、完了後に `engine.applyLayerPreview()` で表示専用の `previewCanvas` のみを更新する。描画中のレイヤーでは `CanvasEngine.render()` が進行中のストローク描画を優先するため、応答到着時に線が途切れたり消えたりしない。プレビューの適用・非表示・消去は `drawingCanvas`、`committedCanvas`、`editRevision`、取り消し履歴を変更しない。

あるレイヤーの生成が 5 秒を超えて実行中のまま次の更新時刻を迎えた場合、中間の編集スナップショットをキューに積まず、`needsLatestDispatch` だけを立てる。実行中リクエストの完了時点で、その時点の最新状態だけを 1 回送信する。

応答の適用前と非同期 PNG デコード完了後の 2 段階で、次の 6 条件をすべて検証する。1 つでも外れた応答は画面に反映せず破棄し、`discarded_stale` に計上する。

- `connectionEpoch` が現在の接続世代と一致する
- `documentEpoch` が現在のキャンバス世代と一致する
- `stopEpoch` とレイヤーごとの `guardEpoch` が停止・手動確定で進んでいない
- 対象 `layer_id` が削除されていない
- 対象レイヤーの `autoPreviewEnabled` が有効のままである
- 現在の `editRevision` と設定指紋が送信時と完全一致する

自動更新を一時停止（`autoPreviewPaused = true`）すると新規送信が直ちに止まり、再開時に最新の変更レイヤーを即座に送信する。実行中の停止（`stopGeneration`）では HTTP 完了直後の PNG デコード中も含めて `generation:stop_requested` を同期で通知し、停止済み応答の復活を防ぐ。手動確定（`layer:commit`）時にも進行中のプレビューを停止し、確定した版を最新済みとして記録するため、古いプレビューが確定済みの絵を上書きしない。

### `#16` 向けの単調時計計測

各自動プレビュー要求について、クライアント側の単一の単調時計（`performance.now()`）で `edit_at_ms`、`sent_at_ms`、`response_at_ms`、`displayed_at_ms` を記録し、`request_id`、`layer_id`、`edit_revision`、`settings_version` とひも付ける。5 秒間隔の待機時間を含む `edit_to_display_ms` と、送信から画面反映までを測る `send_to_display_ms` を分けて集計する。サーバー側の段階ごとの所要時間（`queue_ms`、`preprocess_ms`、`gpu_ms`、`encode_ms`、`total_ms`）はクライアント時計と直接引き算せず別項目として保持し、`app.autoPreview.getMetricsSnapshot()` とパネルの「MDコピー」「JSONコピー」から取得できる。

## 検証結果と未確認項目

開発環境（Ubuntu 24.04、Python 3.12.3、ブラウザおよび Node.js なし）で次を確認した。

- 静的検証: `web/` 配下の全 21 本の ES Module について、構文の括弧・文字列対応、全 `import`/`export` シンボル一致、`AutoPreviewScheduler`/`CanvasEngine`/`LayerStore`/`PaletteStore` の呼び出しメソッド整合、DOM ID 一致、CSS 構文、機密ログ非出力を確認した。
- HTTP 配信: `server.web_server` で `web/` 配下の全ファイルが HTTP 200 で配信されることを確認した。
- Python テスト: `python3 -B -m unittest discover -s tests -t . -v` で全 63 件が通過することを確認した。

次の項目は実機ブラウザと実機 GPU 環境が必要なため未確認である。

- Mac の Chrome と Safari で `http://127.0.0.1:4173/tests/` を開き、Issue #12 のモック検証 7 件とライブ連携テスト 2 件がすべて通過することの確認
- Sidecar 経由で Apple Pencil を動かし続けながらプレビューを更新し、応答待ち中と到着瞬間のどちらも線が途切れないことの実機確認
- `#11` の実機 A100/H100 サーバーへ接続した状態での 1 枚・複数枚・10 枚更新と、`edit_to_display_ms` / `send_to_display_ms` / サーバー `gpu_ms` の実機計測

## Mac 実機での再開手順と `#16` への引き継ぎ

Mac の端末でテスト用サーバーと画面サーバーを起動し、Chrome と Safari で確認する。

```sh
python3 -m server.mock_server --host 127.0.0.1 --port 18000
python3 -m server.web_server --host 127.0.0.1 --port 4173
```

1. `http://127.0.0.1:4173/tests/` を開き、`#3`/`#5`/`#6`（27 件）、`#10`（9 件＋ライブ 5 件）、`#12`（7 件＋ライブ 2 件）の結果を確認する。
2. `http://127.0.0.1:4173/` で `http://127.0.0.1:18000`（実機検証時は `#11` の SSH ポート転送先）に接続し、複数レイヤーと自動 ON/OFF を混在させて Sidecar 経由で描画する。
3. サイドバーの「プレビュー計測ログ（#16 引き継ぎ用）」を開き、「MDコピー」または「JSONコピー」（コンソールからは `window.AssetInk.autoPreview.getMetricsSnapshot()`）で `request_id`、`layer_id`、`edit_revision`、各時刻と中央値・p95 を記録する。

`#16` で照合できる計測レコードの形式例は次のとおりである（数値はテスト構成の例）。

```json
{
  "request_id": "prev-layer_01-m0a1b2-1-3f9c2a",
  "layer_id": "layer_01",
  "edit_revision": 3,
  "settings_version": 1,
  "outcome": "applied",
  "edit_at_ms": 1000,
  "sent_at_ms": 5000,
  "response_at_ms": 5320,
  "displayed_at_ms": 5345,
  "poll_wait_ms": 4000,
  "send_to_display_ms": 345,
  "edit_to_display_ms": 4345,
  "server_timings": {
    "queue_ms": 2.5,
    "preprocess_ms": 5.0,
    "gpu_ms": 290.0,
    "encode_ms": 12.5,
    "total_ms": 310.0
  }
}
```
