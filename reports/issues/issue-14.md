# Issue #14 作業報告: プロジェクトの保存・読み込みと破損ファイル保護の実装

制作途中の絵と生成設定を単一の `.assetink.json` ファイルへ保存し、サーバー未接続のまま開き直して編集を続けられる仕組みを `web/src/storage/` に実装した。レイヤーごとの手描き画像と確定済み生成画像は、別々の 8-bit 透過 PNG として保存する。あわせて素材マスクや投げ縄範囲、オブジェクトパレット、プロンプト、使用中の参考画像、描画設定も復元する。一方で、仮プレビューや未確定の仕上げ候補、処理中のリクエスト情報、接続先 URL や認証情報は保存しない。破損ファイルは読み込み前の検証と PNG デコードの段階で拒否し、日本語の理由を表示したうえで編集中のキャンバスをそのまま保つ。

開発環境（Ubuntu 24.04、Python 3.12.3）にはブラウザや Node.js、Sidecar 環境がない。この環境では静的検証と PNG 整合性の照合、HTTP 配信確認、既存 Python テスト 69 件の通過を確認した。Mac 実機の Chrome と Safari、および Sidecar 経由の iPad 描画からの保存・再読込は未確認項目として残している。

## 変更ファイルと構成

保存・読み込みの本体は `web/src/storage/` に独立して配置し、キャンバス側とエディタ側のコードには変更を加えていない。既存ファイルの変更はスタイル読み込み、初期化呼び出し、テスト登録の 3 か所のみである。

| 対象 | ファイル | 内容 |
| --- | --- | --- |
| 形式定義・検証 | `web/src/storage/projectFormat.js` | `.assetink.json`（v1）の保存形式変換、機密・仮データ除外検査、JSON・スキーマ・PNG・非同期デコード検証 |
| 保存・復元制御 | `web/src/storage/projectStorage.js` | オフライン保存、事前検証後の復元、自動プレビューの既適用登録による勝手な生成防止 |
| 保存パネル UI | `web/src/storage/storagePanel.js`, `storage.css`, `index.js` | `storage` スロットへの保存・読み込み UI 配置、エラー表示、`#15` 書き出し用スロットの確保 |
| ブラウザ内テスト | `web/tests/storage.test.js`, `web/tests/index.html` | 往復復元、自動生成抑止、再編集・再保存、破損入力 16 種以上の保護、UI 連携、非正方形・DPR 変化の 6 テスト |
| 既存ファイル接続 | `web/index.html`, `web/src/app.js` | `storage.css` の読み込み、`initStorage(app, { root })` の登録と `destroy()` 時の解放 |

## 完了条件に対する設計と実装内容

### 保存対象と除外対象の分離

`serializeProject()` は `format: "assetink-project"`、`schema_version: 1` の JSON データを生成する。保存対象は次の 4 種類に限る。

- キャンバスとレイヤー構成: キャンバス寸法、選択中レイヤー ID、ID 採番カウンタ（`_layerSeq`）、背面から前面の順序で並べた各レイヤーの属性（不変の `layer_id`・名前・表示状態・不透明度・自動プレビュー設定・`edit_revision`）
- レイヤー別ビットマップとマスク: 手描き用 `drawingCanvas` と確定結果用 `committedCanvas` の各 8-bit ストレートアルファ RGBA PNG、および `SemanticMaskBuffer` のロスレス 16-bit 素材マスク
- 生成範囲と画風設定: `app.lassoTool.exportRegionMaskPngBase64()` で取り出す投げ縄マスク、`paletteStore` の素材一覧（不変の `id`・`maskIndex`・カラーパレット順・不透明度）、全体プロンプト、ネガティブプロンプト、使用中の参考画像（`image_png_base64`・`mode`・`weight`）
- 描画と仕上げの UI 設定: 手動仕上げの範囲（全体または投げ縄）、仮プレビューや素材マスクの表示設定、ブラシ設定

手描き画像と確定済み画像を分けて保存するため、読み込み後も消しゴムで両方を同時に消去でき、取り消しとやり直しもそのまま動く。一方で、`layer.previewCanvas` や `connectionManager.lastPreview`、`manualFinish.candidate`、`activeJobs`、`request_id`、計測ログ、サーバー URL や認証情報は読み出さない。保存前に `assertProjectContainsNoSecretsOrTransient()` で禁止キーが含まれないことも検査している。

### 破損ファイルの事前拒否と原子的復元

`loadProjectIntoApp()` は処理を「検証と全画像デコード」の第 1 段階と「ライブ状態への反映」の第 2 段階に分ける。第 1 段階では次の項目をすべて確認し、ブラウザの `Image` デコードまで完了させる。

- JSON 構文、`format`、`schema_version`、キャンバス寸法（64〜4096 の整数）
- レイヤー数（1〜10 枚）、重複しない `layer_id`、`active_layer_id` の実在、素材定義の一意性、素材マスクのバイト長
- 各 PNG の生 Base64 形式、PNG 署名、チャンク構造、CRC32 チェックサム、IHDR 寸法、および非同期デコード後の縦横寸法

途中で途切れた JSON や形式違い、寸法不一致、破損 PNG、チェックサム異常、破損マスクが見つかった場合は、第 1 段階で日本語の理由を返して終了する。編集中のキャンバス画素とレイヤー構成、マスク、パレット、取り消し履歴は一切変更しない。UI パネルはエラー欄に具体的な理由を表示し、編集中の絵が保たれていることを明示する。

### オフライン復元、勝手な生成の防止、読み込み後の再編集

第 2 段階では `engine.newDocument(width, height)` でドキュメント世代（`documentEpoch`）を進め、実行中の古い生成ジョブと仮プレビュー、未確定候補、取り消し履歴をまとめて消去する。続いて全レイヤーの画像と属性、不変 ID、`_layerSeq` を復元する。その後、`engine.importPaletteAndMasks()` でパレット・プロンプト・参考画像・素材マスクを戻し、`lassoTool.importRegionMaskFromPngBase64()` で投げ縄範囲を復元する。

読み込み直後に自動プレビューが勝手に動かないよう、復元完了の同期処理内で `markAutoPreviewClean()` を呼ぶ。この処理は各レイヤーの `(editRevision, settingsFingerprint)` を `AutoPreviewScheduler` の完了済み状態として登録する。その結果、サーバー未接続時はもちろん接続中で自動更新が有効な場合でも、読み込み直後の定期確認では生成 API を呼ばない。読み込み後に線を描き足したり素材プロンプトや全体プロンプトを変更したりすると、変更があったレイヤーだけ通常の自動プレビュー対象へ戻る。また `_layerSeq` を引き継ぐため、読み込み後にレイヤーを追加しても既存 ID と衝突しない。

保存ボタンは `Blob` と `URL.createObjectURL()` で `.assetink.json` をダウンロードする。macOS Safari でのダウンロード処理を考慮し、URL の解放は 1500 ms 遅らせている。保存パネル下部には `#15` の透過 PNG 書き出し UI を差し込む専用スロット（`#storage-export-slot`）を用意した。

## 開発環境での検証結果と未確認項目

開発環境（Ubuntu 24.04、Python 3.12.3、ブラウザおよび Node.js なし）で次を確認した。

- 静的検証: `web/` 配下の全 29 本の ES Module で括弧・文字列対応と全 `import`/`export` シンボル一致を確認した。全 3 本の CSS 構文と HTML 内のローカル参照パス、`web/src/storage/**` と `web/tests/storage.test.js` が呼ぶ全メソッド・プロパティの定義一致も確認した。
- PNG 検証ロジックの照合: `projectFormat.js` と同一の CRC32 テーブルおよびチャンク走査を Python で再現し、`fixtures/` 配下の実 PNG 5 件すべてで `zlib.crc32` と一致することを確認した。
- HTTP 配信確認: `server.web_server` を起動し、`web/` 配下の全 34 ファイルが HTTP 200 で元ファイルと同一バイト列を返すことを確認した。
- 既存 Python テスト: `python3 -B -m unittest discover -s tests -t . -v` を実行し、69 件すべてが通過することを確認した。

次の項目は Mac 実機ブラウザと Sidecar が必要なため未確認である。

- Mac の Chrome と Safari で `http://127.0.0.1:4173/tests/` を開き、Issue #14 のブラウザテスト 6 件（`ST-1`〜`ST-6`）と既存テストがすべて通過することの確認
- Sidecar で iPad に表示したキャンバス上で 2 レイヤーの描画と一部確定を行い、Mac に `.assetink.json` を保存し、ブラウザを閉じて Sidecar を切断した後に Mac で開き直して画素・透過・マスク・順序・設定が一致することの実機確認
- 開き直した絵への描き足し、素材・参考画像の変更、再保存、および破損ファイル選択時のエラー表示と元絵保持の実機確認

## Mac 実機での確認手順と `#15`・`#16` への引き継ぎ

Mac の端末で Web サーバーを起動し、サーバー未接続の状態で Chrome と Safari から確認する。

```sh
python3 -m server.web_server --host 127.0.0.1 --port 4173
```

1. `http://127.0.0.1:4173/tests/` を開き、Issue #14 のテスト 6 件（`ST-1`〜`ST-6`）がすべて `PASS` になることを確認する。
2. `http://127.0.0.1:4173/` を開き、Sidecar で iPad に移した画面で 2 枚のレイヤーに描き、一部だけを確定し、参考画像と投げ縄を設定した状態で「プロジェクト保存 (.assetink.json)」を実行する。
3. ブラウザを閉じて Sidecar を切断し、Mac で `http://127.0.0.1:4173/` を開き直して保存した `.assetink.json` を「プロジェクト読み込み」から開く。未接続のまま開けて自動生成が始まらないこと、描き足し・素材変更・再保存ができること、壊れた JSON ファイルを選んでもエラー理由が出て編集中の絵が保たれることを確認する。

`#15` と `#16` へ次を引き継ぐ。

- `#15` 向け UI 拡張スロット: `window.AssetInk.storage.registerExportPanel(element)`（または `#storage-export-slot`）に透過 PNG 書き出し UI を直接配置できる。
- `#16` 向け比較作例と手順: `createBeforeAfterCommitSample(window.AssetInk.engine)` で 2 レイヤー・一部確定・未確定プレビュー付きの決定的な作例を作成できる。保存前と読み込み後に `#15` の「そのまま書き出す」で同じレイヤーを透過 PNG として出力し、画像の縦横寸法と画素（RGBA・透過値）を比べれば、`#14` と `#15` を通じた完全一致を検証できる。
