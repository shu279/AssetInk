# Issue #6 作業報告: オブジェクトパレット、SV・色相ピッカー、レイヤー別素材マスクの実装

同じ茶色で塗った領域でも「木」と「金属」を画素単位で区別できるよう、オブジェクトパレットとレイヤー別の意味マスク基盤を `web/src/canvas/` に実装した。全レイヤー共通の画風プロンプト・ネガティブプロンプトと、素材ごとの説明・色パレット・不透明度を分けて編集でき、生成用 API 仕様（`docs/api/spec.md`）に一致する形式で取り出せる。開発用 Ubuntu 24.04 VM にはブラウザと Mac・iPad 実機がない。そのため HTTP 配信と静的検証までは完了したが、ブラウザ内テスト 27 件の実行と Sidecar 実機での拡大確認は未確認である。

## 実装した構成と完了条件への対応

オブジェクトパレット（`PaletteStore`）は素材ごとに不変の文字列 `id`（`mat_wood` や `mat_metal` など）と、削除後も再利用しない単調増加の整数 `maskIndex`（`1..65535`）を割り当てる。各レイヤーは表示用の `drawingCanvas`・`committedCanvas` とは独立に、元画像と同じ縦横ピクセル寸法の `SemanticMaskBuffer`（`Uint16Array`）を保持する。1 画素につき単一の `maskIndex` を記録するため、同一レイヤー内の素材マスクどうしは重複しない。

| 完了条件（Issue #6） | 実装内容 | 確認状況 |
| --- | --- | --- |
| SV・色相での選択と同色 2 素材の登録・切り替え | `PalettePanel` に Pointer Events 対応の SV パネルと色相スライダーを実装した。同一の `#RRGGBB` 色を持つ複数素材を登録でき、素材を切り替えるとブラシ色・不透明度・記録する `maskIndex` が切り替わる。 | テスト #20・#27 を作成済み、ブラウザ実行は未確認 |
| 拡大時の境界なぞりと元倍率でのマスク一致 | ブラシ描画の確定時に、元画像ピクセル座標の一時キャンバス（`strokeCanvas`）と合成後アルファを照合して `SemanticMaskBuffer` を更新する。ズーム・パン・DPR 変更の影響を受けない。 | テスト #21 を作成済み、Sidecar 実機確認は未確認 |
| 別素材での塗り直し・消去・取り消し・やり直しの一致 | 別素材で塗り直した画素は新しい `maskIndex` に上書きし、消しゴムで透明（`A=0`）になった画素は `0` に戻す。操作前後のマスク矩形を画素履歴と同一の `HistoryManager` コマンドへ束ね、同時に復元する。 | テスト #22 を作成済み、ブラウザ実行は未確認 |
| 別レイヤー同一座標の独立性と素材名変更の安全性 | 各レイヤーが個別の `SemanticMaskBuffer` を持つため、別レイヤーの同じ `(x, y)` に異なる素材を割り当てられる。素材名や説明の編集は不変 `id` のメタデータだけを更新し、関係のない領域や他素材を変更しない。 | テスト #23 を作成済み、ブラウザ実行は未確認 |
| 画風・避けたい要素・素材マスクの取り出しと生成範囲の区別 | `layerStore.exportLayerApiInput(layerId, { regionMaskCanvas })` が `global_prompt`、`negative_prompt`、`materials[]`（各 `mask_png_base64` は `(255,255,255,255)`/`(0,0,0,0)` の 8-bit RGBA PNG）、別フィールドの `region_mask_png_base64`、任意の `reference_image` を返す。 | テスト #24 を作成済み、ブラウザ実行は未確認 |

あわせて Issue #5 のレビュー指摘（#29）への対応として、`LayerStore` に新規キャンバス作成ごとに増加する `documentEpoch` を追加した。`applyPreview()` に `documentEpoch` を渡すと、`newDocument()` 以前の `layer_01`・`rev 0` 向け応答も `stale_document_epoch` として拒否できる（テスト #26）。

## #11・#14 向けの作例と引き継ぎ API

木と金属が隣り合う 64 × 64 px の共通作例（左 `x=8..31` に `mat_wood` 768 画素、右 `x=32..55` に `mat_metal` 768 画素、いずれも `y=16..47`）を生成する `createWoodMetalSample(engine, { sameColor, withLassoRegion })` を `web/src/canvas/semanticMask.js` に用意した。

- `#11`（素材と生成範囲の推論反映）向け: `sameColor: true` と `withLassoRegion: true` を指定すると、同じ茶色（`#8B5A2B`）で塗った木と金属の分離マスク 2 件と、金属側だけの投げ縄 `region_mask_png_base64` を `docs/api/spec.md` と同じ形式で取り出せる。
- `#14`（プロジェクト保存・読み込み）向け: `engine.exportPaletteAndMasks()` と `engine.importPaletteAndMasks(snapshot)` により、全体プロンプト、ネガティブプロンプト、参考画像設定、素材の不変 `id` と `maskIndex`、および全レイヤーの `SemanticMaskBuffer`（リトルエンディアン `Uint16` の Base64）を可逆で保存・復元できる（テスト #25）。
- 確認用の補助表示: パレット右上の「マスク表示」をオンにすると、現在レイヤーの素材マスクを素材ごとの別色で表示専用キャンバスへ重ねて確認できる。同色の 2 素材も境界を視覚的に見分けられ、元画像や履歴は変更しない。

## この環境で確認できた範囲と未確認の項目

Ubuntu 24.04 の開発 VM（Python 3.12.3、ブラウザおよび Node.js なし）で通過した検証は次のとおりである。

- `web/` 配下の全 17 経路（`paletteStore.js`、`semanticMask.js`、`palettePanel.js`、`materials.test.js` を含む）が `python3 -m http.server` で HTTP 200 と適切な MIME タイプで応答することを確認した。
- 全 14 本の JavaScript モジュールと HTML 2 件について、構文の括弧対応、ES Modules の `import` / `export` 一致、`CanvasEngine`・`LayerStore`・`PaletteStore`・`SemanticMaskBuffer` のメソッド呼び出し実在を検証した。

Mac と iPad の実機で確認が残っている項目は次のとおりである。

- Chrome と Safari で `python3 -m http.server 4173 --bind 127.0.0.1 --directory web` を起動し、`http://127.0.0.1:4173/tests/` で全 27 件（#3 の 11 件＋#5 の 8 件＋#6 の 8 件）が PASS することを確認する。
- Sidecar で iPad に表示したキャンバスを拡大し、SV パネルと色相スライダーで同色の 2 素材を登録して Apple Pencil で境界をなぞり、100% 倍率へ戻して「マスク表示」で塗った画素と素材マスクの一致を目視確認する。
