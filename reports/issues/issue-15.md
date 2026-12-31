# Issue #15 作業報告: レイヤー別透過 PNG 書き出しと再生成確認フローの実装

各レイヤーの描画と確定済みの生成結果だけを元のキャンバス寸法の 8-bit 透過 PNG として書き出す機能を `web/src/storage/` に実装した。再生成を伴わない「そのまま書き出す」と、最高品質の仕上げ候補を確認して確定してから保存する「再生成して書き出す」の 2 方式を切り替えられる。他レイヤーや投げ縄の選択枠、仮プレビュー、未確定の候補、意味マスク表示、透明部分を示す背景模様はいずれも出力に含めない。

開発環境（Ubuntu 24.04、Python 3.12.3）にはブラウザや Node.js、Sidecar 環境がない。この環境では静的検証とモジュール間のメソッド照合、HTTP 配信確認、既存 Python テスト 69 件の通過を確認した。Mac 実機の Chrome と Safari、および Sidecar で iPad に移した拡大表示からの書き出し一致確認は未確認項目として残している。

## 変更ファイルと構成

書き出し処理と UI は `web/src/storage/` に追加し、`#14` で用意した保存パネル内の専用スロット（`#storage-export-slot`）へ差し込んだ。`web/src/canvas/**`、`web/src/editor/**`、`web/src/app.js`、`web/index.html`、`server/`、`experiments/` には変更を加えていない。既存ファイルの変更はテスト登録用の `web/tests/index.html` 1 行のみである。

| 対象 | ファイル | 内容 |
| --- | --- | --- |
| PNG 書き出し・検証本体 | `web/src/storage/pngExport.js` | レイヤー分離合成、オフライン直接書き出し（単体・全レイヤー）、再生成から確定後保存までの制御、`#16` 向け読み戻し・背景重ね比較関数 |
| 書き出しパネル UI | `web/src/storage/exportPanel.js`, `storage.css`, `index.js` | `#storage-export-slot` への UI 配置、レイヤー選択、直接書き出し、再生成確認・比較・確定・キャンセル、`app.storage` 公開 |
| ブラウザ内テスト | `web/tests/export.test.js`, `web/tests/index.html` | オフライン除外確認、拡大・DPR 不変性、重なる 2 レイヤーの読み戻し＋背景縁比較、再生成確定・キャンセル・失敗保護、UI 連携、`#14`×`#15` 統合の 7 テスト |

## 完了条件に対する設計と実装内容

### オフラインの「そのまま書き出す」とズーム・DPR 不変性

`encodeLayerTransparentPng()` は対象レイヤーの `layerStore.exportLayerPngBase64()` と `exportLayerPngBlob()` を使い、`committedCanvas` と `drawingCanvas` だけを元の文書寸法 `(width, height)` で合成した 8-bit ストレートアルファ RGBA PNG を生成する。表示用キャンバス（`displayCanvas`）を経由しないため、次の要素は出力に混ざらない。

- ほかのレイヤーの描画と確定結果
- 投げ縄の選択枠や透過ティント、意味マスクの色分けオーバーレイ
- 仮プレビュー（`layer.previewCanvas` および `connectionManager.lastPreview`）と未確定の仕上げ候補（`manualFinish.candidate`）
- 透明部分を示すチェック柄の背景模様

また、ズーム倍率やパン位置、ウインドウの CSS 寸法、`devicePixelRatio` を一切参照しない。Mac の 100% 表示で書き出した PNG と、Sidecar で iPad にウインドウを移して拡大・移動した状態で書き出した PNG は、縦横寸法と全画素が一致する。

書き出し前に `#14` の `inspectPngBase64()` で PNG 署名、CRC32 チェックサム、IHDR 寸法を確認し、Safari のダウンロード引き渡しに備えて `URL.revokeObjectURL()` を 1500 ms 遅らせている。全レイヤーを個別に書き出す `exportAllLayersDirect()` では、複数ファイルの連続ダウンロードがブラウザ側で間引かれないよう、実画面では 180 ms 間隔で順に保存する。どちらの操作もサーバー未接続で動作し、生成 API は一切呼ばない。

### 読み戻し検証と別背景での縁確認

`#15` の完了条件と `#16` への引き継ぎに向け、`compareLayerToExportedPng(layerStore, layerId, pngBlobOrBase64)` を実装した。書き出した PNG の Blob または Base64 をオフスクリーンキャンバスへ読み戻し、元のレイヤー合成画像と 1 ピクセルずつ照合する。不透明（`A=255`）、半透明（`1..254`）、透明（`A=0`）の各画素数と完全一致を検証できる。

あわせて `compositeCanvasOnSolidBackground()` を使い、元のレイヤーと書き出した PNG の双方を白（`#FFFFFF`）や濃紺（`#111827`）などの単色背景へ重ねた画素差も比較する。これにより、別ツールへ読み込んで異背景に重ねたときの縁の色にじみや位置ずれを数値で確認できる。

### 「再生成して書き出す」の確認・確定手順と失敗時の保護

`RegenerateExportController` は `#13` の `manualFinish.runFinishForLayer(layerId, { scope })` を呼び出し、`mode: "finish"` の最高品質設定で仕上げ候補を生成する。キャンバス全体と投げ縄の内側の両方を選べる。候補が届いた段階では元の描画と取り消し履歴を変更せず、ファイルも出力しない。

利用者が元絵と比較して「確定して PNG を書き出す」を押したときだけ、`#13` の `confirm()` でレイヤーへ 1 回の取り消し可能操作として確定する。確定に成功した直後、そのレイヤーの透過 PNG を 1 回だけ保存する。確認待ちの状態で `#13` 側パネルの「この結果を確定」を押した場合も、`layer:commit` イベントと `requestId` 照合により二重保存を防ぎながら 1 回だけ書き出す。

次の場合はファイルを一切保存せず、元のレイヤー画素、編集版番号（`editRevision`）、取り消し履歴をそのまま保つ。

- サーバー未接続の状態で実行した場合（画面で理由を示し、「そのまま書き出す」を案内する）
- 候補の確認中または生成中にキャンセル・停止した場合
- 生成中または確定前に元絵を編集して候補が古い状態（`stale`）になった場合
- 通信切断やサーバーエラーで仕上げ生成が失敗した場合

## 開発環境での検証結果と未確認項目

開発環境（Ubuntu 24.04、Python 3.12.3、ブラウザおよび Node.js なし）で次を確認した。

- 静的検証: `web/` 配下の全 32 本の ES Module で括弧・文字列対応と全 `import`/`export` シンボル一致を確認した。`web/src/storage/` に `console.log` が残っていないこと、全 3 本の CSS 構文と HTML 内のローカル参照パス、外部モジュールに対する全メソッド・プロパティ定義の一致も確認した。
- HTTP 配信確認: `server.web_server` を起動し、`web/` 配下の全 37 ファイルが HTTP 200 で元ファイルと同一バイト列を返すことを確認した。
- 既存 Python テスト: `python3 -B -m unittest discover -s tests -t . -v` を実行し、69 件すべてが通過することを確認した。

次の項目は Mac 実機ブラウザと Sidecar が必要なため未確認である。

- Mac の Chrome と Safari で `http://127.0.0.1:4173/tests/` を開き、Issue #15 のブラウザテスト 7 件（`EX-1`〜`EX-7`）と既存テストがすべて通過することの確認
- Mac の 100% 表示で書き出した PNG と、Sidecar で iPad にウインドウを移して拡大表示したまま書き出した PNG の寸法・画素一致の実機確認
- 重なる 2 レイヤーを別々に書き出して別背景へ重ねたときの縁の色・位置確認、および実機 GPU サーバー接続時の「再生成して書き出す」の確定・キャンセル・失敗挙動の実機確認

## Mac 実機での確認手順と `#16` への引き継ぎ

Mac の端末でサーバーを起動し、Chrome と Safari から確認する。オフライン確認だけなら `server.web_server` のみで足りる。

```sh
python3 -m server.web_server --host 127.0.0.1 --port 4173
# 「再生成して書き出す」を試す場合のみ追加
python3 -m server.mock_server --host 127.0.0.1 --port 18000
```

1. `http://127.0.0.1:4173/tests/` を開き、Issue #15 のテスト 7 件（`EX-1`〜`EX-7`）がすべて `PASS` になることを確認する。
2. サーバー未接続のまま `http://127.0.0.1:4173/` で重なる 2 レイヤーを描き、「全レイヤーを個別に書き出す」で Mac に PNG を保存する。続けて Sidecar で iPad にウインドウを移して拡大表示したまま同じレイヤーを書き出し、Mac 側で保存した PNG と寸法・画素が一致することを確認する。
3. サーバー接続後に「再生成して書き出す」を実行し、候補を比較してからキャンセルした場合に元絵とファイルが変わらないこと、確定した場合だけ確定後の絵が透過 PNG として保存されることを確認する。

`#16` の通し検証向けに次の比較手順を引き継ぐ。

- 元のレイヤーと書き出し PNG の照合: ブラウザのコンソールで `await window.AssetInk.storage.compareLayerToExportedPng(layerId, blob, { backgrounds: ['#FFFFFF', '#111827', '#22C55E'] })` を実行すると、寸法・RGBA 全画素（不透明・半透明・透明）と 3 種背景へ重ねた縁の一致結果（`exactMatch`、`maxChannelDiff`、`backgroundChecks`）を取得できる。
- `#14` 保存・読み込みとの組み合わせ確認: `EX-7` と同じ手順で保存前と読み込み後に同じレイヤーを「そのまま書き出す」で出力し、2 つの PNG の寸法と画素を比べることで、制作途中の保存再開から透過 PNG 書き出しまでの一貫性を確認できる。
