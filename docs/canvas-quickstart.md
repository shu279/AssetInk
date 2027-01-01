# AssetInk キャンバス起動・動作確認ガイド（Issue #3）

ビルド手順や追加パッケージのインストールなしで、クローン直後から Mac の Chrome または Safari で描画画面を起動できます。GPU サーバーに接続していなくても、描画・消去・ズーム・パン・取り消し・やり直しをすべて Mac 単体で試せます。

## 1. 起動手順（クローン直後）

リポジトリのルートで Python 3 の簡易 HTTP サーバーを起動します。

```bash
python3 -m http.server 4173 --bind 127.0.0.1 --directory web
```

起動後、Mac の Chrome または Safari で次の URL を開きます。

- 描画画面: `http://127.0.0.1:4173/`
- ブラウザ内テストスイート: `http://127.0.0.1:4173/tests/`

## 2. 透明キャンバスの作成と基本操作

1. 画面上部の「新規キャンバス」を開きます。
2. 幅と高さをピクセル単位（64〜4096）で指定し、「作成する」を押します。初期サイズは 512 × 512 px の透明キャンバス（背景は透過 RGBA）です。
   - キャンバスの市松模様は透明領域を示す表示用背景であり、描画データには含まれません。
3. 左ツールバーまたはショートカットで操作を切り替えます。
   - ブラシ (`B`): 色・太さ (1〜128 px)・不透明度 (1〜100%) を選んで連続した線を描画します。
   - 消しゴム (`E`): 通過した部分だけを `destination-out` で透明 (`RGBA=(0,0,0,0)`) にします。
   - 移動 / パン (`H` または `Space` + ドラッグ、中ボタンドラッグ): キャンバスの表示位置を移動します。
   - ホイール、トラックパッドのピンチ、`+` / `-` キーで表示を拡大・縮小します。上部の倍率表示を押すと100%に、「Fit to Screen」を押すと全体表示に戻ります。`1` キーで100%、`0` キーで全体表示に切り替えられます。元画像のピクセル寸法は変わりません。
   - 元に戻す / やり直す: 上部ボタンまたは `⌘Z` / `⇧⌘Z`（Windows/Linux は `Ctrl+Z` / `Ctrl+Y`）で一筆ずつ戻します。

## 3. Sidecar + iPad Apple Pencil 実機確認手順（Chrome / Safari）

1. Mac で Chrome または Safari に `http://127.0.0.1:4173/` を表示します。
2. 右側の「Palette」を開き、一番下の「Diagnostics」を押します。
3. macOS の Sidecar でブラウザウインドウを iPad に移動し、診断パネルの DPR（`devicePixelRatio`）や表示サイズが自動追従することを確認します。
4. Apple Pencil で筆圧や傾きを変えながら線を引き、次の項目を確認します。
   - 診断パネルの `pointerType`（`pen` か `mouse` か）
   - `pressure`・`tiltX`・`tiltY` の最小値・最大値と「変化あり／一定」の判定
   - 拡大・パンした状態でのペン先位置と描画／消去の一致
   - 入力が途切れた後（iPad ジェスチャやウインドウ切り替え）に次の一筆とつながらないこと
   - Sidecar 切断後も Mac のマウス／トラックパッドで同じ絵を編集できること
5. 診断パネルの「MDコピー」ボタンで実測表をコピーし、Issue #3 または #16 の記録に貼り付けます。

## 4. 座標・画像・拡張ポイント（#5 / #6 / #10 向け引き継ぎ）

- 座標系: 原点 `(0, 0)` を左上、整数ピクセル `(x, y)` の中心を `(x + 0.5, y + 0.5)` とし、`web/src/canvas/coordinates.js` の `screenToCanvas` と `canvasToScreen` で変換します。
- 透過 PNG 契約: `LayerStore.exportLayerPngBase64()` は `#4` と合意した 8-bit ストレートアルファ RGBA PNG（`data:` プレフィックスなしの標準 Base64）を返します。
- レイヤーIDと編集版: `LayerStore` は不変の `layer_id`（`layer_01` など）と確定操作ごとに増加する `edit_revision` を持ち、`previewCanvas` スロットを描画データと分離しています。
- Undo/Redo とマスク連携: `CanvasEngine.registerStrokeCommitHook()` で一筆確定時の `strokeCanvas` と更新矩形を受け取り、`HistoryManager` の同一コマンドに `#6` の意味マスク用 undo/redo を組み込めます。
- UI マウントスロット: `window.AssetInk.registerPanel(slotName, element)` で `topbar` / `toolRail` / `layers` / `palette` / `generation` / `storage` の各スロットへパネルを追加できます。
