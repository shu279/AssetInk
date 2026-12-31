# Issue #5 作業報告: 最大10枚のレイヤー管理と描画・確定結果・仮プレビューの分離

最大10枚のレイヤーを固有IDで管理し、ユーザー描画と確定済みの絵を仮プレビューと分離する機能を `web/src/canvas/` に実装した。レイヤーの追加・削除・並べ替え・表示切り替えはすべて一筆ごとの取り消し・やり直しと連動し、古い応答や削除済みレイヤーの応答は表示前に拒否する。開発用 Ubuntu 24.04 VM にはブラウザがないため、静的検証と HTTP 配信の確認までは終えた。ブラウザ内テスト 19 件の実機実行は未確認である。

## 実装したレイヤー構成と完了条件への対応

各レイヤーには並び順と独立した不変の `layer_id` を割り当て、`layer_01`、`layer_02` のように単調増加させて削除後も再利用しない。内部の画素データは 3 層に分けた。

- `drawingCanvas`: ユーザーがブラシで描いた線を保持する。
- `committedCanvas`: 手動生成で確定した絵を保持する。
- `previewCanvas`: 確認中の仮プレビューだけを表示専用として保持し、生成入力と取り消し履歴には一切含めない。

| 完了条件（Issue #5） | 実装内容 | 確認状況 |
| --- | --- | --- |
| 追加・削除・並べ替え・表示切り替えと 10 枚上限の保護 | `LayerStore` と `LayersPanel`（`layers` スロット）で最大 10 枚まで管理する。11 枚目の追加は `max_layers_reached` として拒否して通知を表示し、既存 10 枚の描画を壊さない。最後の 1 枚の削除も防ぐ。 | テスト #12・#13・#19 を作成済み、ブラウザ実行は未確認 |
| 重なり消去の対象限定と取り消しでの同時復元 | 消しゴムは選択中レイヤーの `drawingCanvas` と `committedCanvas` の両方に `destination-out` を適用し、ほかのレイヤーは変更しない。操作前後の両バッファを 1 件の履歴コマンドへ束ね、取り消し・やり直しで両方を画素単位で復元する。 | テスト #14・#15 を作成済み、ブラウザ実行は未確認 |
| 仮プレビューと生成入力・履歴の分離 | `applyLayerPreview()` は `previewCanvas` だけを更新し、`editRevision` と `HistoryManager` を動かさない。`exportLayerApiInput()` や `exportLayerPngBase64()` は常に `committedCanvas` と `drawingCanvas` の合成結果だけを返す。 | テスト #16 を作成済み、ブラウザ実行は未確認 |
| 並べ替え・削除後の古い応答の誤表示防止 | `applyPreview()` は不変の `layer_id` の存在、`expectedEditRevision === layer.editRevision` の一致、画像寸法の一致をすべて検査する。削除済み・旧版・寸法不一致の応答を拒否し、ほかのレイヤーに表示しない。 | テスト #17・#18 を作成済み、ブラウザ実行は未確認 |

## #6・#12・#13 向けの編集版ルールと引き継ぎ API

後続タスクが同じレイヤーIDと編集版を前提に連携できるよう、版（`editRevision`）の更新条件と取り出し方法を次のとおり定義した。

- `editRevision` が 1 増えるタイミング: 新規作成時は `0` とし、ブラシ描画の確定、消しゴムの確定、レイヤークリア、`commitLayerGeneration()` による生成結果の確定、画素変更の取り消し・やり直し、および削除レイヤーの取り消し復元時に 1 増やす。更新と同時に、そのレイヤーの旧版 `previewCanvas` は自動で破棄する。
- `editRevision` が増えない操作: 仮プレビューの適用・消去・表示切り替え、レイヤーの表示／非表示切り替え、並べ替え、名称変更、自動プレビュー ON/OFF 切り替えでは増やさない。
- 描画と確定済みの絵の取り出し: `layerStore.getLayerCompositeCanvas(layerId)`、`getLayerCompositeImageData(layerId)`、`exportLayerPngBase64(layerId)`、`exportLayerApiInput(layerId)` は、いずれも `committedCanvas` の上に `drawingCanvas` を合成した透過 RGBA 画像を返し、`previewCanvas` は除外する。
- 仮プレビューの反映と手動生成の確定: `#10` と `#12` は `engine.applyLayerPreview(layerId, editRevision, source, meta)` または Base64 非同期デコード後に再検証する `engine.applyLayerPreviewFromBase64()` を使う。`#13` は全体確定・投げ縄マスク確定の両方に対応する `engine.commitLayerGeneration(layerId, source, { regionMaskCanvas })` を呼び出せる。

## この環境で確認できた範囲と未確認の項目

Ubuntu 24.04 の開発 VM（Python 3.12.3、ブラウザおよび Node.js なし）では次の検証を通過した。

- `web/` 配下の全 13 経路（新規追加の `web/src/canvas/layersPanel.js` と `web/tests/layers.test.js` を含む）が `python3 -m http.server` で HTTP 200 と適切な MIME タイプで応答することを確認した。
- 全 10 本の JavaScript モジュールについて、構文の括弧対応、ES Modules の `import` / `export` 一致、`CanvasEngine` と `LayerStore` の全メソッド呼び出しの実在、HTML タグの対応を検証し、不整合がないことを確認した。

Mac 実機ブラウザで残っている確認項目は次のとおりである。

- Chrome と Safari で `python3 -m http.server 4173 --bind 127.0.0.1 --directory web` を起動し、`http://127.0.0.1:4173/tests/` で全 19 件（#3 の 11 件＋#5 の 8 件）が PASS することを確認する。
- `http://127.0.0.1:4173/` のレイヤーパネルで 10 枚追加と 11 枚目拒否の通知、上下並べ替え、表示切り替え、重なり消去と取り消し、仮プレビューの消去を手動で確認する。
