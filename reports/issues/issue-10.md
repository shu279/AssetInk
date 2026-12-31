# Issue #10 作業報告: GPU サーバーの接続先選択、切断・エラー表示、生成停止の実装

ブラウザから GPU サーバーの接続先 URL を登録・選択し、接続状態やエラー種別を区別して表示する画面と通信管理を `web/` に実装した。通信切断中も描画・消去・取り消しを続けられ、サーバー切り替えや再接続後に以前の接続から届いた遅延応答は画面へ反映しない。開発用の Ubuntu 24.04 環境にはブラウザ、Node.js、実機 GPU がない。本環境では静的検証と HTTP 配信に加え、テスト用サーバーおよび `#9` のスタブサーバーとの API 往復を確認した。Mac 実機ブラウザ、Sidecar、実機 A100/H100 サーバーでの動作は未確認として残している。

## 実装した構成とファイル

共通ファイルへの変更を抑えるため、API クライアントと接続画面を独立したディレクトリに分離し、`web/src/app.js` の既存拡張スロット（`topbar` と `generation`）へ組み込んだ。スタイルは `web/src/editor/editor.css` に閉じ込め、`web/styles.css` には触れていない。

| 対象 | ファイル | 役割 |
| --- | --- | --- |
| API クライアント | `web/src/api/client.js` | `GET /health`、`GET /capabilities`、`POST /generate`、`POST /jobs/{request_id}/cancel` の実装、URL 検証、エラー分類 |
| 接続・世代管理 | `web/src/editor/connectionManager.js` | URL 登録・保存、接続状態の管理、`connectionEpoch` による旧応答の破棄、一時停止と停止通知、1 枚生成テスト |
| 接続・生成 UI | `web/src/editor/connectionPanel.js`, `editor.css`, `index.js` | 上部バーの状態表示とクイック操作、サイドバーの接続設定・機能一覧・エラー表示・非破壊プレビュー表示 |
| ブラウザ内テスト | `web/tests/editor.test.js`, `web/tests/index.html` | 9 件のモック検証テストと、起動中のテスト用サーバーまたは `#9` サーバーへ接続する任意のライブ連携テスト |
| アプリ起動フック | `web/index.html`, `web/src/app.js` | CSS 読み込み 1 行と `initEditorConnection(app, { root })` の初期化のみ追加 |

## 完了条件に対する設計と実装内容

接続先 URL の検証では、`http://` と `https://` だけを受け付け、末尾のスラッシュを正規化する。URL 内の認証情報やクエリ文字列、フラグメントは登録時に拒否し、`localStorage` へ機密情報や画像データを保存しない。すべての通信は現在選択されている接続先 URL にのみ送る。

接続時には `GET /health` と `GET /capabilities` を順に呼び、`starting`、`ready`、`busy`、`error` の 4 状態を画面へ反映する。仕様に従い `GET /health` が HTTP 503 で `starting` や `error` の JSON を返した場合は通信不能と混同せず、サーバー側の状態として表示する。`GET /capabilities` で `preview` モードのネガティブプロンプト非対応が通知された場合は、パネル上に注意を表示する。

エラーは次の 3 種類に分けて扱う。

- `connection_error`: ネットワーク到達不能、CORS 拒否、タイムアウト、TCP 切断（`drop_connection` を含む）。赤枠の「接続エラー」バナーを表示し、「再接続を試す」ボタンから復帰できる。
- `generation_error`: 接続済みサーバーからの HTTP 4xx/5xx 応答（`GPU_OUT_OF_MEMORY`、`INTERNAL_ERROR`、`UNSUPPORTED_SETTING` など）。接続状態は維持したまま紫枠の「生成エラー」バナーにステータスと `error_code`、`request_id` を表示し、「同じ絵で再試行」で新しい `request_id` を発行して再送できる。
- `cancelled`: クライアント側の停止操作または HTTP 409 `JOB_CANCELLED`。エラーバナーは出さず、停止前の状態（`running` または `queued`）を通知欄に示す。

自動更新の一時停止（`autoPreviewPaused`）と、すでに始まった生成を止める操作（`stopGeneration`）は別の制御に分けた。自動更新を一時停止しても手動の「1枚生成テスト」は実行できる。実行中または待機中の生成を停止すると、対象の `request_id` を指定して `POST /jobs/{request_id}/cancel` を送信し、あわせてブラウザ側の `AbortController` を中断する。

1 枚生成テストでは `layerStore.exportLayerApiInput()` から現在のレイヤー画像を取得して送信し、戻った PNG を `CanvasEngine.setOverlayRenderer()` による表示専用の重ね描画とサイドパネルのサムネイルに表示する。ユーザーの描画レイヤー、確定済みの絵、`editRevision`、取り消し履歴は書き換えない。

接続、切断、再接続、サーバー切り替え、選択中 URL の変更を行うたびに `connectionEpoch` を 1 増やす。各リクエストは送信時の `connectionEpoch` と送信先 URL、`documentEpoch` を保持し、応答到着時と非同期 PNG デコード後の両方で一致を検証する。古い世代や別サーバーから遅れて届いた応答は画面へ反映せず破棄する。

## 開発環境での検証結果と未確認項目

開発環境（Ubuntu 24.04、Python 3.12.3、ブラウザおよび Node.js なし）で次の検証を実施し、すべて通過した。

- 静的検証: `web/` 配下の全 15 本の ES Module（`#3`、`#5`、`#10`）について、構文の括弧・文字列対応、全 `import`/`export` シンボルの一致、`CanvasEngine`/`LayerStore`/`ConnectionManager` の呼び出しメソッド存在確認、テストとパネルの DOM ID 一致、機密ヘッダーおよび画像 Base64 ログ出力がないことを確認した。
- HTTP 配信と CORS 疎通: `server.web_server` と `server.mock_server` を同時起動し、全 19 経路の HTTP 200 と MIME タイプ、別オリジンからの `OPTIONS` プリフライト（HTTP 204）、`/health` の 4 状態遷移、`/generate` 往復を確認した。
- `#9` サーバーとの API 往復: `server.gpu_server --backend stub --wait-ready` を起動し、`sendTestSketch()` と同一形式のリクエストとヘッダー（`X-AssetInk-Client: assetink-web/0.1.0`）で `GET /health`、`GET /capabilities`、`POST /generate` の往復が成功することを確認した。
- 既存 Python テスト: `python3 -B -m unittest discover -s tests -t . -v` を実行し、全 56 件が通過することを確認した。

一方で、次の項目は実機ブラウザと実機 GPU 環境が必要なため未確認である。

- Mac の Chrome と Safari で `http://127.0.0.1:4173/tests/` を開き、Issue #10 のモック検証 9 件とライブ連携テスト 5 件がすべて通過することの確認
- Sidecar 経由で Apple Pencil を使って描画している最中にサーバーとの通信を切断し、描画・消去・取り消しを続けた後に再接続しても線が保持されることの実機確認
- `#9` の実機 A100 または H100 サーバーへ SSH ポート転送経由で接続し、「1枚生成テスト」でスケッチ 1 枚を送って画面上で結果を確認すること

## Mac 実機での確認手順と後続タスクへの引き継ぎ

Mac の端末でテスト用サーバーと画面サーバーを起動し、通常設定の Chrome と Safari で確認する。

```sh
python3 -m server.mock_server --host 127.0.0.1 --port 18000
python3 -m server.web_server --host 127.0.0.1 --port 4173
```

1. `http://127.0.0.1:4173/tests/` を開き、`#3`/`#5` のテストと `#10` のモック検証 9 件・ライブ連携テスト 5 件が通過することを確認する。
2. `http://127.0.0.1:4173/` を開き、サイドバーの「GPU サーバー接続・生成」パネルで `http://127.0.0.1:18000` に接続する。
3. Sidecar で iPad にウインドウを移して Apple Pencil で線を描き、途中でテスト用サーバーを停止してオフラインのまま描画・消去・取り消しができること、再起動後に再接続しても描いた線が残ることを確認する。
4. `#9` の実機 A100/H100 サーバーを使う場合は、`docs/api/gpu-server.md` の手順で SSH ポート転送（`127.0.0.1:18000 -> 127.0.0.1:8000` または別ポート `18001`）を設定する。パネルの「接続先 URL の登録・編集・削除」から URL を登録して切り替えたうえで、「1枚生成テスト」を実行する。

後続の `#12` と `#13` への引き継ぎ事項は次のとおりである。

- 接続先の切り替え: `window.AssetInk.connectionManager` の UI または `registerServer()` と `selectServer(serverId, { autoConnect: true })` で、テスト用サーバーと実機 GPU サーバーを切り替えられる。切り替え時に `connectionEpoch` が進み、旧サーバーの遅延応答は自動で破棄される。
- 生成の送信と停止: `#12` の自動プレビューは `connectionManager.submitGeneration(payload, { trigger: 'auto_preview' })` を使うと、一時停止フラグ（`autoPreviewPaused`）、接続世代、`documentEpoch` による破棄判定を共通利用できる。`#13` の手動仕上げ生成は `{ trigger: 'manual' }` で呼ぶため、自動更新が一時停止中でも実行できる。実行中の生成停止は `connectionManager.stopGeneration(requestId)`（省略時は全アクティブジョブ）で行う。
