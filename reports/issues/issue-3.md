# Issue #3 作業報告: ブラウザ単体での描画・消去・Undo/Redo基盤とペン診断画面の実装

GPU サーバーなしで線を描画・消去し、一筆ずつ取り消せるフロントエンド基盤を `web/` に実装した。座標系、透過 RGBA PNG、レイヤーIDと編集版の仕様は Issue #4 の担当（`@api`）と合意し、64 × 64 px の共通サンプル（木と金属、`layer_id="layer_01"`、`edit_revision=1`）と整合させている。ただし、開発用 Ubuntu 24.04 VM にはブラウザも Mac・iPad 実機もない。そのため、ブラウザ内テストの実行と実機での `pointerType`・筆圧・傾きの計測は未確認である。

## 実装した機能と完了条件への対応

追加パッケージやビルド手順を不要にするため、フロントエンドは標準の ES Modules（HTML5 Canvas 2D と CSS）で構成した。クローン直後から Python 3 の簡易 HTTP サーバーだけで起動できる。

| 完了条件（Issue #3） | 実装内容 | 確認状況 |
| --- | --- | --- |
| 新規起動手順と指定寸法の透明キャンバス作成 | `docs/canvas-quickstart.md` に起動手順を記載した。初期サイズ 512 × 512 px の透明キャンバスに加え、64〜4096 px の整数寸法を指定できる作成モーダルを用意した。 | HTTP 配信・静的検証済み、Mac ブラウザ表示は未確認 |
| 色・太さ・不透明度と消しゴムの透過処理 | 進行中のストロークを専用の一時キャンバスへ不透明に描画し、確定時に 1 回だけ合成することで半透明ストロークの重なりムラを防いだ。消しゴムは `destination-out` で通過部分だけを `RGBA=(0,0,0,0)` にする。 | ブラウザ内テスト作成済み、ブラウザ実行は未確認 |
| Apple Pencil・マウス・筆圧一定入力への対応 | `PointerEvent`（`getCoalescedEvents` を含む）で `pen`・`mouse`・`touch` を受け取る。既定では筆圧による太さ変更を無効にし、`pressure=0` や `0.5` の一定入力でも選んだ太さで描けるようにした。 | ブラウザ内テスト作成済み、Sidecar 実機計測は未確認 |
| ズーム・パン・DPR変化時のペン先一致と寸法維持 | `coordinates.js` に `screenToCanvas` と `canvasToScreen` を分離した。`ResizeObserver` と `matchMedia(resolution)` で表示領域と `devicePixelRatio` の変化に追従しつつ、元画像のピクセル寸法は変えない。 | ブラウザ内テスト作成済み、Mac↔iPad 移動は未確認 |
| 入力中断時の分離と Sidecar 切断後の継続編集 | `pointercancel`、`lostpointercapture`、`window.blur`、`visibilitychange` の発生時に進行中のストロークを即座に確定し、次の一筆とつながらないようにした。 | ブラウザ内テスト作成済み、実機切断は未確認 |
| 2本描画→1本消去→順に取り消し・やり直しの画素一致 | 一筆ごとの更新矩形について操作前後の `ImageData` を `HistoryManager` に保持し、取り消しとやり直しで画素単位の状態を復元する。 | ブラウザ内テスト作成済み、ブラウザ実行は未確認 |

Mac の Chrome と Safari で Sidecar 経由の入力仕様を計測しやすくするため、画面右上から開閉できる「ペン診断」パネルを追加した。このパネルは `pointerType` ごとの筆圧（`pressure`）と傾き（`tiltX`・`tiltY`）の最小値・最大値・変化の有無を集計する。あわせて `getCoalescedEvents` の最大結合数、DPR の変化履歴、入力中断イベントも記録し、結果を Markdown の表としてクリップボードへコピーできる。

## Issue #4 と合意した座標・透過画像・マスクの仕様

描画画面（#3・#5・#6）と生成 API（#4・#9・#11）で画像の解釈が食い違わないよう、次の条件を `@api` と統一した。

- 座標系は左上を原点 `(0, 0)` とし、整数ピクセル `(x, y)` の中心を `(x + 0.5, y + 0.5)` とする。ズーム、パン、DPR は表示変換のみに使い、元画像の整数寸法を変えない。
- 画像形式は 8-bit ストレートアルファの RGBA PNG（`color_type=6`）とし、`*_png_base64` には `data:image/png;base64,` を除いた標準 Base64 文字列を使う。透明画素と消去画素は `(0, 0, 0, 0)`、半透明画素はアルファ値を保持する。
- レイヤーには並び順と独立した不変ID（`layer_01` など）と、確定編集ごとに 1 ずつ増える整数 `edit_revision` を割り当てる。未確定のプレビューは `edit_revision` と取り消し履歴へ混ぜない。
- 素材マスクと生成範囲マスクは元画像と同一寸法の 8-bit RGBA PNG とし、マスク内を `(255, 255, 255, 255)`、マスク外を `(0, 0, 0, 0)` とする。

## この環境で確認できた範囲と未確認の項目

開発用 VM（Ubuntu 24.04、Python 3.12.3、ブラウザおよび Node.js なし）で実施できた検証は次のとおりである。

- Python 標準の `http.server` で `web/` 配下の全 11 経路（HTML・CSS・ES Modules・テストページ）が HTTP 200 と適切な MIME タイプ（`.js` は `text/javascript`）で応答することを確認した。
- 全 8 本の JavaScript モジュールについて、構文の括弧対応、全 `import` / `export` シンボルの一致、HTML 側の `id` 参照（`web/index.html` の 49 件、`web/tests/index.html` の 3 件）とタグの対応を検証し、不整合がないことを確認した。
- HTML5 Canvas 2D の乗算済みアルファとストレートアルファの往復変換について、全 32,896 通りの `(Rp, A)` 組み合わせで丸め誤差による不一致が 0 件であることを Python で検算した。

一方で、次の項目は実機ブラウザが必要なため未確認である。完了条件をすべて満たすには、Mac 実機での確認と記録が要る。

- Mac の Chrome と Safari で `http://127.0.0.1:4173/tests/` を開き、ブラウザ内テスト 11 件がすべて PASS することの確認
- Sidecar で Mac から iPad へウインドウを移動した際の DPR 追従、およびズーム・パン時のペン先と描画・消去位置の一致確認
- Mac の Chrome と Safari それぞれにおける Apple Pencil の `pointerType`、`pressure`、`tiltX`、`tiltY` の実測記録
- 描画中の入力中断および Sidecar 切断後に、Mac のマウスまたはトラックパッドで同一キャンバスを継続編集できることの確認

## Mac 実機での再開手順と後続タスクへの引き継ぎ

Mac の端末でリポジトリをクローンまたはチェックアウトした後、次のコマンドを実行してブラウザで確認する。

```bash
python3 -m http.server 4173 --bind 127.0.0.1 --directory web
```

1. Chrome と Safari で `http://127.0.0.1:4173/tests/` を開き、11 件のテスト結果を確認する。
2. `http://127.0.0.1:4173/` を開いて右上の「ペン診断」を有効にし、Sidecar で iPad へ移したウインドウで Apple Pencil の筆圧と傾きを変えながら描画する。
3. 「MDコピー」で出力した実測表を Issue #3 および #16 の記録へ追記する。

後続タスク向けに次の拡張点とファイル構成を用意した。

- `#5`（レイヤー管理）向け: `web/src/canvas/layerStore.js` に不変の `layer_id`、`editRevision`、表示専用の `previewCanvas` スロットを設けた。`web/src/canvas/coordinates.js` の座標変換と `web/src/canvas/history.js` の `layerId` 付きコマンドをそのまま流用できる。
- `#6`（オブジェクトパレットと素材マスク）向け: `CanvasEngine.registerStrokeCommitHook()` から一筆確定時の `strokeCanvas` と更新矩形を受け取り、画素と素材マスクの取り消し・やり直しを同一履歴コマンドへまとめられる。
- `#10`・`#12`・`#13`・`#14`・`#15` 向け: `web/index.html` と `web/src/app.js` に `topbar`、`toolRail`、`layers`、`palette`、`generation`、`storage` のマウントスロットと `window.AssetInk.registerPanel()` を用意した。`LayerStore.exportLayerApiInput()` から `#4` 契約の入力形式を取り出せる。
