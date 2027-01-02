# AssetInk キャンバス起動・動作確認ガイド（Issue #3）

ビルド手順や追加パッケージのインストールなしで、クローン直後から Mac の Chrome または Safari で描画画面を起動できます。GPU サーバーに接続していなくても、プロジェクト作成・描画・消去・ズーム・パン・取り消し・やり直しをすべて Mac 単体で試せます。画面は白基調の Liquid Glass デザインで、UI ラベルは英語表記です。

## 1. 起動手順（クローン直後）

リポジトリのルートで AssetInk の画面サーバーを起動します。Mac では、このサーバーが Sidecar の画面を判別します。

```bash
python3 -m server.web_server --host 127.0.0.1 --port 4173
```

起動後、Mac の Chrome または Safari で次の URL を開きます。

- 描画画面（Main Menu / Project Library）: `http://127.0.0.1:4173/`
- ブラウザ内テストスイート: `http://127.0.0.1:4173/tests/`

## 2. プロジェクト作成と基本操作

1. Main Menu（Project Library）で「New Project」を押します。
2. アスペクト比と向きを選択して作成します。編集時の長辺は 1024 px の透明キャンバス（背景は透過 RGBA）です。既存のプロジェクトはサムネイルから開き直せ、`.assetink.json` の Export / Import もライブラリ画面で行います。編集内容はブラウザに自動保存されます。
   - キャンバスの市松模様は透明領域を示す表示用背景であり、描画データには含まれません。
3. 上部中央ピルにはロゴ（ライブラリへ戻る）・プロジェクト名・Undo / Redo（`←` / `→`）・Rasterize（`✓`）・Regenerate（`↻`）・Pause（`⏸`）・Stop（`□`）・ステータス表示・Help（`?`）が並びます。
4. 左ツールバーまたはショートカットで操作を切り替えます。
   - Brush (`B`): 色・太さ (1〜128 px)・不透明度 (1〜100%) を選んで連続した線を描画します。
   - Eraser (`E`): 通過した部分だけを `destination-out` で透明 (`RGBA=(0,0,0,0)`) にします。選択範囲がある状態で **Eraser** ボタンを押すと、選択範囲内を一括消去できます。
   - Paint Bucket（`G`）で閉じた領域を塗ります。選択範囲を一度に塗るには Palette で「Fill Selection」を押します。選択がないときは「Fill Layer」でレイヤー全体を塗れます。
   - Move / Transform（`V`）で選択範囲やレイヤー全体を移動、拡大縮小、回転できます。15度刻みで回すには、Palette で「Snap rotation to 15°」をオンにします。
   - Shape（`U`）で長方形や楕円を描くときは、対角線を引くようにドラッグします。多角形は頂点を3つ以上置いてから、上の「✓」で確定します。途中でやめるには「×」を押します。
   - Blur (`R`) / Liquify (`W`): 局所的なぼかしや輪郭の変形を行います。
   - Rectangular Marquee (`M`) / Lasso (`L`): 矩形またはフリーハンドで選択範囲を作ります。
   - Place Image: PNG / JPEG / WebP 画像を配置して新しいレイヤーへ追加します。
   - iPad では、拡大したい場所で2本の指を広げます。閉じると縮小します。
   - Mac ではトラックパッドを2本指で上下になぞるか、マウスのホイールを回します。Mac と Sidecar につないだ iPad の画面が同じ解像度で、画面サーバーが両者を区別できない場合は、どちらでもピンチと上下スライドの両方が使えます。
   - ペンだけで操作するには、Palette の「Zoom」を開きます。
     - 拡大と縮小　「＋」と「−」
     - 原寸　「100%」
     - 全体表示　「Fit」
   - 元に戻す / やり直す: 上部中央ピルの `←` / `→` または `⌘Z` / `⇧⌘Z`（Windows/Linux は `Ctrl+Z` / `Ctrl+Y`）で戻します。
5. 画面右端の中央に 5 つのタブ（`Palette`、`Layers`、`Server`、`Global Prompt`、`Export`）が縦に並びます。タブを押すと、その左にパネルが画面の高さの中央にそろって開きます。同じタブをもう一度押すとパネルだけが閉じます。

## 3. Sidecar + iPad Apple Pencil 実機確認手順（Chrome / Safari）

1. Mac で Chrome または Safari に `http://127.0.0.1:4173/` を表示し、プロジェクトを開きます。
2. 右側パネルの `Palette` タブを開き、一番下の「Diagnostics」を押します。
3. macOS の Sidecar でブラウザウインドウを iPad に移動し、診断パネルの DPR（`devicePixelRatio`）や表示サイズが自動追従することを確認します。
4. Apple Pencil で筆圧や傾きを変えながら線を引き、次の項目を確認します。
   - 診断パネルの `pointerType`（`pen` か `mouse` か）
   - `pressure`・`tiltX`・`tiltY` の最小値・最大値と「変化あり／一定」の判定
   - 拡大・パンした状態でのペン先位置と描画／消去の一致
   - 入力が途切れた後（iPad ジェスチャやウインドウ切り替え）に次の一筆とつながらないこと
   - Sidecar 切断後も Mac のマウス／トラックパッドで同じ絵を編集できること
5. 診断パネルの「Copy MD」ボタンで実測表をコピーし、Issue #3 または #16 の記録に貼り付けます。

## 4. 座標・画像・拡張ポイント（#5 / #6 / #10 向け引き継ぎ）

- 座標系: 原点 `(0, 0)` を左上、整数ピクセル `(x, y)` の中心を `(x + 0.5, y + 0.5)` とし、`web/src/canvas/coordinates.js` の `screenToCanvas` と `canvasToScreen` で変換します。
- 透過 PNG 契約: `LayerStore.exportLayerPngBase64()` は `#4` と合意した 8-bit ストレートアルファ RGBA PNG（`data:` プレフィックスなしの標準 Base64）を返します。
- レイヤーIDと編集版: `LayerStore` は不変の `layer_id`（`layer_01` など）と確定操作ごとに増加する `edit_revision` を持ち、`previewCanvas` スロットを描画データと分離しています。
- Undo/Redo とマスク連携: `CanvasEngine.registerStrokeCommitHook()` で一筆確定時の `strokeCanvas` と更新矩形を受け取り、`HistoryManager` の同一コマンドに `#6` の意味マスク用 undo/redo を組み込めます。
- UI マウントスロット: `window.AssetInk.registerPanel(slotName, element)` で `topbarStatus` / `topbar` / `toolRail` / `layers` / `palette` / `generation` / `reference` / `export` の各スロットへパネルを追加できます。
