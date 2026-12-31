# Issue #13 作業報告: キャンバス全体と投げ縄による手動仕上げ生成・候補比較・確定の実装

キャンバス全体と投げ縄の内側の 2 通りで仕上げ生成を実行し、元絵と見比べて納得した候補だけを確定できる仕組みを `web/src/editor/` に実装した。候補の表示・キャンセル・停止・通信失敗では元絵と取り消し履歴を変更せず、生成中や確定前に元絵が編集された古い候補は確定できないよう防いでいる。確定は 1 回の操作として取り消しとやり直しができ、投げ縄で囲んだ部分だけを確定しても範囲外の画素、透明部分、別レイヤーは変わらない。開発環境（Ubuntu 24.04）にはブラウザ、Node.js、実機 GPU がない。本環境では静的検証と HTTP 配信に加え、`#11` のスタブサーバーとの仕上げ API 往復と Python テストを確認した。Mac 実機ブラウザ、Sidecar、実機 A100/H100 サーバーでの動作は未確認項目として残している。

## 変更ファイルと構成

投げ縄ツールは `engine.viewportElement` のキャプチャ段階でポインター入力を受け取る設計とし、キャンバス側コードとアプリ本体には変更を加えていない。共通ファイルの変更は `web/tests/index.html` の 1 行のみである。

| 対象 | ファイル | 内容 |
| --- | --- | --- |
| 投げ縄選択ツール | `web/src/editor/lassoTool.js` | ポインター入力の輪郭取得、二値マスク化、表示専用オーバーレイ、左ツールバー登録、`#14` 向けマスク入出力 |
| 手動仕上げ制御 | `web/src/editor/manualFinishController.js` | 全体・投げ縄の仕上げ送信、元絵比較、編集検知による確定拒否、1 回 Undo/Redo 確定、`#14`/`#15` 引き継ぎ関数 |
| 画面統合と参考画像 UI | `web/src/editor/connectionPanel.js`, `editor.css`, `index.js` | 全体／投げ縄の切り替え、候補の比較・確定・破棄、参考画像の選択・強度調整・解除、`app.lassoTool`/`app.manualFinish` 公開 |
| ブラウザ内テスト | `web/tests/manualFinish.test.js`, `web/tests/index.html` | 7 件のモック検証テストと、起動中サーバーへの任意のライブ連携テスト 1 件 |

## 完了条件に対する設計と実装内容

### ズーム・パン・DPR 変化に強い投げ縄マスク

`LassoTool` は左ツールバーの `toolRail` スロットに「投げ縄」ボタン（ショートカット `L`）と選択解除ボタン（`Esc`）を配置する。投げ縄の有効中は `engine.viewportElement` のキャプチャ段階で `PointerEvent`（`getCoalescedEvents` を含む）を受け取り、ブラシや消しゴムの描画を防ぎつつ、`Space` ドラッグによる移動やホイール拡大はそのまま維持する。

取得した座標は `engine.screenToCanvas()` で元画像のピクセル座標へ変換してから保持するため、拡大・パン・DPR 変化の状態で輪郭を囲んで元の倍率へ戻しても、表示輪郭と生成範囲が一致する。閉じた多角形は `rasterizePolygonToBinaryMask()` で元画像と同一寸法の 8-bit RGBA マスクへラスタライズし、しきい値処理で内側 `(255, 255, 255, 255)`・外側 `(0, 0, 0, 0)` の完全な二値マスクにそろえる。このマスクは `materials[]` の素材マスクとは独立して `region_mask_png_base64` へ渡す。

### 非破壊の候補比較と古い候補の確定拒否

`ManualFinishController.generateFinish()` は `scope`（`whole` または `lasso`）に応じて `layerStore.exportLayerApiInput(layerId, { regionMaskCanvas })` を作成し、`mode: "finish"` で送信する。自動プレビューが一時停止中でも実行できる。

届いた候補 PNG は `CanvasEngine.setOverlayRenderer()` による表示専用の重ね描画とサイドパネルのサムネイルにのみ表示し、`drawingCanvas`、`committedCanvas`、`editRevision`、取り消し履歴は変更しない。「元絵を表示して比較」ボタンで候補と元絵を切り替えられる。キャンセル、停止、通信エラー、サーバーエラーのいずれでも元絵は変わらない。

送信時の `layerId`、`baseEditRevision`、`documentEpoch` を記録し、生成中または候補確認中に次の変化が起きた場合は候補を直ちに `stale` と判定して確定ボタンを無効化する。`confirmCandidate()` を直接呼んだ場合も確定を拒否する。

- 対象レイヤーの描画・消去・取り消し・やり直し・クリアによる `editRevision` 変化（`stale_revision`）
- 対象レイヤーの削除（`layer_deleted`）
- 新規キャンバス作成による `documentEpoch` 変化（`stale_document_epoch`）

### 1 回 Undo/Redo の確定、確定後の編集継続、参考画像 UI

確定時は `engine.commitLayerGeneration(layerId, candidateCanvas, { regionMaskCanvas })` を呼ぶ。投げ縄モードでは送信時に複製した二値マスクで厳密にクリップし、範囲外の画素、半透明を含む透明部分、他のレイヤーを確定前と完全に一致させる。確定は履歴 1 件として積まれるため 1 回で取り消し・やり直しができ、確定後に描き足した線と確定済みの絵は消しゴムで同時に消去できる。

確定時は `layer:commit` イベントの通知と `editRevision` の増加が同時に行われるため、`#12` の古いプレビューや旧候補が後から復活しない。確定後の次の生成では `exportLayerApiInput()` が `committedCanvas` と `drawingCanvas` の合成結果を出力するため、確定済みの絵と描き足した線が両方入る。

あわせてサイドバーに「参考画像（任意・画風指定）」欄を追加し、`paletteStore.setReferenceImage()` と連動させた。PNG/JPEG 画像の選択、適用強度の調整、解除による文章のみ生成への復帰を画面から操作できる。

## 開発環境での検証結果と未確認項目

開発環境（Ubuntu 24.04、Python 3.12.3、ブラウザおよび Node.js なし）で次を確認した。

- 静的検証: `web/` 配下の全 24 本の ES Module について、構文の括弧・文字列対応、全 `import`/`export` シンボル一致、`LassoTool`/`ManualFinishController`/`CanvasEngine` のメソッド整合、DOM ID 一致、CSS 構文、機密ログ非出力を確認した。
- HTTP 配信と仕上げ API 往復: `server.web_server` で `web/` 配下の全 28 ファイルが HTTP 200 を返すことを確認した。あわせて `server.mock_server` および `#11` の `server.gpu_server --backend stub --wait-ready` に対して投げ縄マスク付き `finish` リクエストと参考画像付き／解除後リクエストを往復させ、`region_mask_applied: true` と `reference_image_applied` の切り替えを確認した。
- 既存 Python テスト: `python3 -B -m unittest discover -s tests -t . -v` を実行し、全 69 件が通過することを確認した。

次の項目は実機ブラウザと実機 GPU が必要なため未確認である。

- Mac の Chrome と Safari で `http://127.0.0.1:4173/tests/` を開き、Issue #13 のモック検証 7 件とライブ連携テスト 1 件がすべて通過することの確認
- Sidecar で iPad に表示したキャンバスを拡大・移動した状態で Apple Pencil による投げ縄囲みを行い、元の倍率へ戻しても輪郭と生成範囲が一致することの実機確認
- `#11` の実機 A100/H100 サーバーに接続した状態での全体仕上げ・投げ縄部分仕上げの画質確認と確定後編集の実機確認

## Mac 実機での確認手順と `#14`・`#15` への引き継ぎ

Mac の端末でサーバーを起動し、Chrome と Safari で確認する。

```sh
python3 -m server.mock_server --host 127.0.0.1 --port 18000
python3 -m server.web_server --host 127.0.0.1 --port 4173
```

1. `http://127.0.0.1:4173/tests/` を開き、Issue #13 のモック検証 7 件とライブ連携テスト 1 件（および `#3`・`#5`・`#6`・`#10`・`#12`）がすべて通過することを確認する。
2. `http://127.0.0.1:4173/` でサーバーに接続し、Sidecar 上のキャンバスを拡大・移動して左ツールバーの「投げ縄」で一部を囲み、「投げ縄の内側」で仕上げ生成→「元絵を表示して比較」→「この結果を確定」→取り消し・描き足し・消しゴム消去を試す。

後続の `#14`（保存・読み込み）と `#15`（透過 PNG 書き出し）向けに次のインターフェースと作例を用意した。

- マスク層の保存・復元（`#14`）: `window.AssetInk.lassoTool.exportRegionMaskPngBase64()` と `importRegionMaskFromPngBase64(b64)` で投げ縄マスクを保存・復元できる。
- 再生成して書き出すフロー（`#15`）: `window.AssetInk.manualFinish.runFinishForLayer(layerId, { scope })` で仕上げ候補を生成し、利用者が確認した後に `confirm()` または `cancel()` を呼んでから `layerStore.exportLayerPngBlob(layerId)` で透過 PNG を書き出せる。
- 確定前後の比較作例（`#14`・`#15`）: `web/src/editor/manualFinishController.js` の `createBeforeAfterCommitSample(engine)` は、2 レイヤー構成で `layer_01` の金属部分だけを投げ縄確定して線を描き足し、さらに未確定の仮プレビューを重ねた状態を決定的に構築する。保存ファイルと透過 PNG に未確定の仮プレビューや候補が混ざらない検証にそのまま利用できる。
