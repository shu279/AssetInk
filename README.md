# AssetInk 🎨

細かいアイディアをすぐにスタイライズしてAsset-readyにできるお絵描きツール

画像生成ツールにプロンプトを細かく打ったりアセット別で描かせたりする必要がなくなります

### 主要機能

- ユーザーのスケッチをリアルタイムでスタイライズする
- 固定のプロンプト（リアリスティック・アニメ調・紙芝居など）でスタイルを均一にする
- ラフスケッチは速く低品質で・最終成果物は遅く高精度で仕上げる
- ブラシにラベル（甲冑の金属装飾など）を付与することで効率的に描画する
- レイヤー分けできて透過pngでそれぞれのレイヤーを書き出す
- NVIDIA L4・VRAM 24GBで動かす

### 参考

- **StreamDiffusion（ICCV 2025）**
  - 連続入力を高速に img2img / txt2img へ流し込むための推論基盤。バックエンドの推論エンジンとして採用する。
  - [arXiv](https://arxiv.org/abs/2312.12491) / [公式実装（GitHub）](https://github.com/cumulo-autumn/StreamDiffusion)
- **SemanticDraw（CVPR 2025）**
  - **意味を持ったブラシで描く**方法。複数の領域ごとにプロンプトを分けて保持し**content mixingを減らす**。
  - **通常の描画レイヤー**と**意味レイヤー**を併用する。
  - 論文：[SemanticDraw: Towards Real-Time Interactive Content Creation from Image Diffusion Models](https://openaccess.thecvf.com/content/CVPR2025/html/Lee_SemanticDraw_Towards_Real-Time_Interactive_Content_Creation_from_Image_Diffusion_Models_CVPR_2025_paper.html)
  - [arXiv](https://arxiv.org/abs/2403.09055) / [公式実装・デモの起動方法（GitHub）](https://github.com/ironjr/semantic-draw) / [プロジェクトページ](https://jaerinlee.com/research/semantic-draw)
- **MultiDiffusion（ICML 2023）**
  - マスクなどで指定した領域ごとの生成結果を統合する。意味レイヤーによる領域制御を理解するための基礎資料。
  - 論文：[MultiDiffusion: Fusing Diffusion Paths for Controlled Image Generation](https://arxiv.org/abs/2302.08113)
  - [公式プロジェクトページ・生成例](https://multidiffusion.github.io/)
- **LCM / LCM-LoRA**
  - フェーズ1の採用候補。少ない推論ステップで画像を生成するための高速化手法。
  - 論文：[Latent Consistency Models: Synthesizing High-Resolution Images with Few-Step Inference](https://arxiv.org/abs/2310.04378)
  - 技術レポート：[LCM-LoRA: A Universal Stable-Diffusion Acceleration Module](https://arxiv.org/abs/2311.05556)
  - [公式実装（GitHub）](https://github.com/luosiallen/latent-consistency-model)
- **SD-Turbo**
  - フェーズ1の採用候補。利用方法・推奨設定は[公式モデルカード（Hugging Face）](https://huggingface.co/stabilityai/sd-turbo)を参照。

### 通常描画

- ペン入力による線画描画
- ブラシサイズ変更
- ブラシ不透明度変更
- 消しゴム
- undo / redo
- 塗りつぶし（将来拡張可）

### Semantic Brush

- ブラシごとに意味ラベルを持てる
  - 例: `sky`, `tree`, `character`, `hair`, `clothes`
- ユーザーは意味ラベルを選んで領域を塗る
- 各ラベルは対応するテキストプロンプトを持つ
- 同一ラベルの複数領域を許可する

WebSoket

-

### レイヤー管理

- 最低2系統のレイヤーを持つ
  1. **Visual Layer**（線・色・通常描画）
  2. **Semantic Layer**（意味付きマスク）
- 将来的に以下を追加可能とする
  - Reference Layer
  - Mask Layer
  - Background Lock Layer

### リアルタイムプレビュー

- 一定間隔またはストローク単位で最新キャンバスをサーバーへ送信
- サーバーはAI生成結果を返す
- クライアントは右側プレビューを更新する

### 5.2.2 生成モード

以下の3モードを持つ。

#### A. Stylize Mode

- ユーザーの線や塗りをベースに、指定スタイルでスタイライズする
- 主に StreamDiffusion 型の img2img を用いる

#### B. Semantic Scene Mode

- 意味付き領域を元に、複数領域・複数プロンプトで画像を生成する
- SemanticDraw / StreamMultiDiffusion 型の構成を用いる

#### C. Hybrid Mode

- 線画・色・意味ラベル・全体プロンプトを同時に使用する
- 本アプリの中核モードとする

### 5.2.3 プロンプト制御

- 全体プロンプトを指定可能
- ネガティブプロンプトを指定可能
- Semantic Layer の各ラベルに個別プロンプトを設定可能
- スタイルプロンプトをテンプレート化可能

---

## 5.3 一貫性制御

リアルタイム生成では、少しの変更で絵全体が崩れやすい。そのため以下を要件とする。

### 5.3.1 Preserve Strength

- ユーザー入力をどの程度強く守るかをスライダーで調整
- 値が高いほど元の構図・線を維持
- 値が低いほどAIの創造性を優先

### 5.3.2 Region Lock

- 特定領域を「固定」できる
- 固定領域は再生成時に変化を最小化する

### 5.3.3 Latest-frame-wins

- 古いフレームは処理待ちし続けない
- 常に**最新の入力のみを優先**する
- これにより遅延の蓄積を防ぐ

### 補足

SemanticDraw は論文上、単一GPUで 0.64 秒のサブ秒生成を示しているが、これは研究条件下の数値であり、製品としての end-to-end 遅延は別途設計する必要がある。StreamDiffusion 側も 4090 環境で非常に高い fps を示しているが、実アプリでは通信・エンコード・デコード・UI更新が加わるため、そのまま同等の体感になるわけではない。

## 6.3 拡張性

- 推論モデルの差し替えが可能
- SD1.5 / SDXL / SD3 系への拡張を考慮
- SemanticDraw 系の複数プロンプト生成や editing モードに対応しやすい構造にする。SemanticDraw の公開実装でも SD1.5、SDXL、SD3、カスタム checkpoint をサポートし、512×512 では最低 8GB VRAM、推奨 11GB VRAM としている。

---

## システム構成

```text
[iPad / Client App]
  ├─ Drawing Canvas
  ├─ Semantic Layer Editor
  ├─ Prompt Editor
  ├─ AI Preview Viewer
  └─ WebSocket / WebRTC Client
            ↓
[GCE GPU Server]
  ├─ Session Manager
  ├─ Input Queue / Latest-frame buffer
  ├─ Preprocessor
  ├─ Inference Engine
  │    ├─ StreamDiffusion-based img2img
  │    ├─ SemanticDraw-inspired region generation
  │    └─ Consistency control
  ├─ Postprocessor
  └─ Streaming Response API
```

### クライアント責務

- 描画入力取得
- レイヤー管理
- semantic region 管理
- 画像圧縮・送信
- 生成結果の受信・表示
- UI設定の保持

## 7.3 サーバー

### サーバー責務

- セッション管理
- 最新フレーム管理
- 推論リクエスト制御
- モデルロード
- 推論結果返却

### 配置

- GCE GPU インスタンス
- 1ユーザー1セッションを基本
- 将来的にはマルチセッション対応

---

## 8. 推論パイプライン設計

## 8.1 入力データ

サーバーへ送るデータは以下。

- 現在キャンバスの raster image
- semantic mask（領域ごとのラベル付きマスク）
- 全体プロンプト
- ラベルごとのプロンプト辞書
- スタイル指定
- 各種強度パラメータ
  - preserve strength
  - guidance scale
  - denoise strength
  - seed

## 8.2 処理フロー

```text
1. ユーザーが描画
2. クライアントが dirty state を立てる
3. 一定間隔ごとに最新キャンバスを抽出
4. 古い未送信データを破棄し、最新のみ送信
5. サーバーが前処理
6. 推論エンジンで生成
7. 結果画像をクライアントに返送
8. クライアントがAI Previewを更新
```

## 8.3 キュー戦略

- **latest-frame-only**
- 処理中に新入力が来た場合は上書き保存
- 完了後に最新状態を処理
- 古いフレームは捨てる

これは StreamDiffusion 的な「連続入力の実用的処理」に合っており、リアルタイムアプリとして必須である。

---

## 9. モデル設計

## 9.1 フェーズ1（最優先）

### 目的

**とにかく動くリアルタイム体験を作る**

### 採用候補

- SD1.5 + LCM / LCM-LoRA
- または SD-Turbo
- StreamDiffusion による img2img

## 9.2 フェーズ2

### 目的

**意味付き領域制御を導入する**

### 採用方針

- SemanticDraw / StreamMultiDiffusion の考え方を取り入れる
- region-based prompt control
- prompt separation
- semantic palette

### 実装内容

- 背景・人物・小物などを別領域として保持
- 領域ごとに独立プロンプトを持つ
- 境界 harmonization を考慮

SemanticDraw 論文は、複数の手描き領域それぞれに意味を埋め込み、高速生成と細粒度な領域制御を両立させることを主眼にしている。

## 9.3 フェーズ3

### 目的

**一貫性・品質を上げる**

### 対応候補

- 変更領域外の保持
- latent 再利用
- 局所再生成
- lock 領域
- temporal consistency 向上
- 高解像度再生成

---

## 10. UI仕様

## 10.1 画面レイアウト

```text
┌────────────────────────────────────────────┐
│ Top Bar                                   │
│ Prompt / Style / Strength / Generate      │
├──────────────────────┬─────────────────────┤
│ Drawing Canvas       │ AI Preview          │
│                      │                     │
│ Apple Pencil Input   │ Realtime Result     │
│ Semantic Regions     │                     │
├──────────────────────┴─────────────────────┤
│ Bottom Tool Bar                            │
│ Pen / Eraser / Semantic Brush / Undo / ... │
└────────────────────────────────────────────┘
```

## 10.2 必須UI要素

- ブラシ選択
- semantic brush 選択
- 全体プロンプト入力欄
- style preset
- preserve strength スライダー
- AI ON/OFF
- undo / redo
- save

## 10.3 semantic brush UI

例:

- Sky
- Tree
- Character
- Hair
- Clothes
- Building
- Water
- Light

選択中の semantic brush ごとに短いプロンプトを編集できる。

---

## 11. API仕様（ドラフト）

## 11.1 セッション開始

`POST /session/start`

### Request

- user_id
- device_info
- resolution
- model_name

### Response

- session_id
- websocket_url
- inference_config

## 11.2 フレーム送信

`WS /session/{id}/frame`

### Payload

- canvas_image
- semantic_mask
- prompt
- negative_prompt
- semantic_prompts
- options

## 11.3 生成結果受信

`WS /session/{id}/result`

### Payload

- result_image
- timestamp
- generation_time_ms
- dropped_frame_count
- diagnostics

---

## 12. 技術選定

## 12.1 クライアント

### 推奨

- Swift
- PencilKit
- Metal（必要なら）
- WebSocket / WebRTC

### 代替

- React / Svelte + Canvas（試作用）
- ただし本命は iPad ネイティブ

## 12.2 サーバー

- Python
- FastAPI
- PyTorch
- Diffusers
- StreamDiffusion
- 将来的に TensorRT / xFormers / Flash Attention
-

## 14. 開発フェーズ

## Phase 0: 技術検証

- StreamDiffusion 単体でリアルタイム img2img を確認
- GCE 上で推論APIを立てる
- 単純なキャンバス送信→生成表示を確認

## Phase 1: MVP

- iPad自前キャンバス
- リアルタイムAIプレビュー
- 全体プロンプト
- 1種類の stylize mode
- 低解像度生成

## Phase 2: Semantic Mode

- semantic brush
- 領域ごとの prompt
- prompt separation
- シーン構成型生成

## Phase 3: 品質改善

- consistency向上
- lock領域
- 高解像度出力
- 仕上げ生成
