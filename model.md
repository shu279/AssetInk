## Kohaku V2 / V2.1

- Kohaku BlueLeafが公開した、Stable Diffusion 1.5系のアニメ・イラスト向け画像生成モデル。プロンプトをもとに絵を描く本体にあたる。
- StreamDiffusionの公式デモで使用され、READMEのコード例では `KBlueLeaf/kohaku-v2.1` を読み込む。
- StreamDiffusionではLCM-LoRAを追加して、少ないノイズ除去ステップで生成できるようにする。Kohakuが画像を生成し、LCM-LoRAが少ないステップでの生成を可能にし、StreamDiffusionが連続処理を効率化する。
- [モデル配布元](https://huggingface.co/KBlueLeaf/kohaku-v2.1) / [作者のモデル紹介](https://civitai.com/models/136268/kohaku-v2) / [StreamDiffusionでの使用例](https://github.com/cumulo-autumn/StreamDiffusion#image-to-image)

## SD-Turbo

- Stability AIがStable Diffusion 2.1をもとに開発した、高速な画像生成モデル。SDXL-Turboとは別のモデル。
- 元のモデルの生成能力を少ない処理で再現する「蒸留」という学習によって、1〜4ステップで生成できるようにしている。文章からの生成は1ステップでも可能。
- プロンプトからの画像生成と、入力画像を描き変えるimg2imgに使用できる。512×512を基本とする。
- StreamDiffusionの公式デモ・ベンチマークでも使われている。モデル自体が少ないステップで生成できるため、公式のSD-Turbo構成ではLCM-LoRAによる高速化を必要としない。
- フェーズ1の採用候補。公式の使用方法では `guidance_scale=0.0` とし、ネガティブプロンプトを使わないため、プロンプト制御の要件と合うか検証する。
- [公式モデルカード](https://huggingface.co/stabilityai/sd-turbo) / [StreamDiffusionのベンチマーク](https://github.com/cumulo-autumn/StreamDiffusion#key-features)

## StreamDiffusion

- 画像生成モデルを高速に連続実行するための推論パイプライン。
- 連続入力を高速に img2img / txt2img へ流し込む。バックエンドの推論エンジンとして採用する。
- 使用する画像生成モデル（公式デモ・ベンチマークの例）：
	- Kohaku V2／V2.1＋LCM-LoRA：生成モデルに少ないステップで生成できる追加の重みを適用する。
	- SD-Turbo：Stable Diffusion 2.1をもとに、少ないステップで生成できるよう学習したモデルを使う。
- 高速化の仕組み：
  - Stream Batch：複数フレームの異なるノイズ除去ステップをまとめて処理し、GPUを効率よく使う。
  - 計算の再利用・削減：プロンプトに関する計算の一部を事前に済ませ、Residual CFGで生成を誘導するための追加計算を減らす。
  - 類似画像のフィルタ：入力の変化が小さい場合は処理をスキップする。
  - 追加の高速化：Tiny VAEによる画像の変換や、TensorRTによる推論の最適化を組み合わせる。
- SDXL＋IP-Adapter＋InstantStyle＋ControlNetの検証構成を組み込めるか、必要な速度が出るかは別途確認する。
- [arXiv](https://arxiv.org/abs/2312.12491) / [公式実装（GitHub）](https://github.com/cumulo-autumn/StreamDiffusion) / [SD-Turboの公式モデルカード](https://huggingface.co/stabilityai/sd-turbo)

## SemanticDraw

- **意味を持ったブラシで描く**方法。複数の領域ごとにプロンプトを分けて保持し**content mixingを減らす**。
- **通常の描画レイヤー**と**意味レイヤー**を併用する。
- 論文：[SemanticDraw: Towards Real-Time Interactive Content Creation from Image Diffusion Models](https://openaccess.thecvf.com/content/CVPR2025/html/Lee_SemanticDraw_Towards_Real-Time_Interactive_Content_Creation_from_Image_Diffusion_Models_CVPR_2025_paper.html)
- [arXiv](https://arxiv.org/abs/2403.09055) / [公式実装・デモの起動方法（GitHub）](https://github.com/ironjr/semantic-draw) / [プロジェクトページ](https://jaerinlee.com/research/semantic-draw)

## MultiDiffusion

- マスクなどで指定した領域ごとの生成結果を統合する。意味レイヤーによる領域制御を理解するための基礎資料。
- 論文：[MultiDiffusion: Fusing Diffusion Paths for Controlled Image Generation](https://arxiv.org/abs/2302.08113)
- [公式プロジェクトページ・生成例](https://multidiffusion.github.io/)

## LCM / LCM-LoRA

- フェーズ1の採用候補。少ない推論ステップで画像を生成するための高速化手法。
- 論文：[Latent Consistency Models: Synthesizing High-Resolution Images with Few-Step Inference](https://arxiv.org/abs/2310.04378)
- 技術レポート：[LCM-LoRA: A Universal Stable-Diffusion Acceleration Module](https://arxiv.org/abs/2311.05556)
- [公式実装（GitHub）](https://github.com/luosiallen/latent-consistency-model)

## Workflow

```text
参考画像
  ↓
画像エンコーダー（CLIP Visionなど）
  画像の特徴を取り出す
  ↓
IP-Adapterの変換部分
  特徴を生成モデルが使える形にする
  ↓
IP-Adapterの追加Attention
  生成中に参考画像の特徴を反映する
  ↓
SDXLが画像を生成
```

## SDXL

- 画像生成モデル
- プロンプトや画像の条件をもとに、画像を生成する。
- 入力方法は用途に応じて組み合わせる。
  - txt2img：文章から画像を生成する。
  - img2img：スケッチなどの入力画像と文章を渡して描き変える。`strength` で元の画像を変える度合いを調整する。
  - IP-Adapterを追加すると、参考画像の特徴を生成に伝えられる。
  - ControlNetを追加すると、輪郭などを使って形や配置を指定できる。
- 通常のプロンプトとネガティブプロンプトは、別々の入力として渡す。
  - `prompt`：描きたい対象・画風・雰囲気。例：`a forest, paper cutout style, rough paper texture`
  - `negative_prompt`：避けたい要素。例：`text, watermark, photographic, blurry`
  - 通常の欄に「文字を入れない」と書くことと、ネガティブ欄に `text` と書くことは仕組みが異なる。
- 通常のSDXLでネガティブプロンプトを使う場合は、CFG（プロンプトで生成を誘導する仕組み）を有効にする。Diffusersの通常構成では `guidance_scale > 1` が目安で、CFGを無効にするとネガティブプロンプトは反映されない。
- ネガティブプロンプトは、指定した要素が絶対に出ないことを保証するものではない。高速化モデルや推論方式に変更する場合は、対応条件を再確認する。
- InstantStyleの公式実装に、SDXL・IP-Adapter・ControlNetを組み合わせた例があり、共通の土台で比較しやすい。
- リアルタイム生成に必要な速度を満たすかは別途検証する。
- [公式モデル](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) / [入力パラメータの公式仕様](https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/stable_diffusion_xl) / [img2imgの公式ガイド](https://huggingface.co/docs/diffusers/using-diffusers/img2img)

## IP-Adapter

- 参考画像の特徴を生成モデルに伝える追加モデル
- 参考画像の特徴を、文章のプロンプトと一緒に生成へ反映する。
- 利用者の参考画像ごとの追加学習が不要で、文章だけの場合と画風の反映を比較できる。
- 画風だけでなく、参考画像の人物や物の特徴も混ざる可能性がある。SDXL対応の重みと画像エンコーダーを使う。
- [公式実装](https://github.com/tencent-ailab/IP-Adapter)

## InstantStyle

- 画風と内容を分離するための手法（今回の構成ではIP-Adapterと併用）
- 内容に関する特徴の差し引きや、画風に関係する部分への特徴の注入によって、参考画像の被写体の混入を抑える。
- 「質感や雰囲気を取り込み、元のキャラクターや構図の持ち込みを抑えたい」という目的に合う。
- 画風と内容を完全に分離できる保証はない。どの処理を使うかを記録して比較する。
- [公式実装](https://github.com/instantX-research/InstantStyle)

## ControlNet

- 形や配置を生成モデルに伝える追加モデル
- 自分のスケッチの輪郭などを使い、生成する画像の形や配置を誘導する。
- 各比較条件に同じスケッチの形を与え、参考画像の反映方法による違いを確認しやすくする。
- 必須ではなく、img2imgも代替候補。処理負荷が増え、輪郭だけでは色を伝えられない。採用時はSDXL対応の重みを使う。
- [公式実装](https://github.com/lllyasviel/ControlNet) / [SDXLでの組み合わせ例](https://github.com/instantX-research/InstantStyle/blob/main/infer_style_controlnet.py)
