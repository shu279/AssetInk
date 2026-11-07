### Consistency Model

- ノイズのある状態から、ノイズのない完成形を直接予測する生成モデル
- 同じ生成過程の途中なら、ノイズ量が違う状態からも同じ完成形を予測する
- 通常の拡散モデルがノイズを少しずつ取り除くのに対し、完成形を直接予測することで1回または少ない回数で生成する。複数回の処理で品質を調整することもできる
- 学習方法
	- 蒸留：学習済みの拡散モデルを教師にして、その生成過程を少ない手順で再現するよう学習
	- 直接学習：データにノイズを加え、同じ生成過程の途中の状態から一貫した完成形を予測
- [Consistency Models論文](https://arxiv.org/abs/2303.01469)

### Latent Consistency Model

- 一貫性モデルの考え方を潜在空間での画像生成に応用したモデル。LCM原論文では、学習済みの潜在拡散モデルから蒸留する方法を使う。文章による生成の誘導も含めて、少ない手順で再現できるよう学習する。
- Latent（潜在表現）は、画像を圧縮した数値表現のこと。LCMはこの空間で完成形を予測し、最後にVAEのデコーダーで画像へ戻す。
- 通常モデルの推論ステップを単に減らすのではなく、途中の状態から完成形へ進めるようにモデルを学習し直す。
- 論文では2〜4ステップでの生成を示している。複数ステップでは、予測した潜在表現に次の段階のノイズを加え、再び完成形を予測する。
- 学習済みLCMを利用する場合、利用者が毎回学習する必要はない。
- 蒸留済みLCMの標準パイプラインは、生成を誘導する強さをモデル内部への入力として扱い、通常のCFGとは仕組みが異なる。ネガティブプロンプトは効かない。後述のLCM-LoRAを通常のSD／SDXLで使う場合とは区別する。
- [LCM論文](https://arxiv.org/abs/2310.04378) / [公式実装](https://github.com/luosiallen/latent-consistency-model) / [LCMの生成方法](https://huggingface.co/docs/diffusers/main/en/using-diffusers/inference_with_lcm)

### LCM-LoRA

- LoRAを使ってLCMの蒸留を行い、既存の画像生成モデルを少ないステップで動かす
- モデル全体を更新するより、学習対象のパラメータと追加ファイルを小さくできる。
- LCM-LoRAだけでは画像を生成できない。SDXLやKohakuなどの画像生成モデルに読み込んで使う。モデル本体を小さくするのではなく、主に生成の反復回数を減らす。
- 画風を覚えさせるスタイルLoRAと同じ追加方式を使うが、学習の目的は高速化。対応するスタイルLoRAとの併用も可能。
- 同じベースモデルから作られた派生モデルにも、モデルごとの蒸留をせずに読み込んで使える。
  - SD1.5系のKohaku V2／V2.1には、SD1.5用のLCM-LoRAを使う。
  - SDXLにはSDXL用を使う。異なるモデル系統の重みをそのまま使い回すことはできない。
- [LCM-LoRA技術レポート](https://arxiv.org/abs/2311.05556) / [SD1.5用の重み](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5) / [SDXL用の重み](https://huggingface.co/latent-consistency/lcm-lora-sdxl)

## Kohaku V2 / V2.1

- Kohaku BlueLeafが公開した、Stable Diffusion 1.5系のアニメ・イラスト向け画像生成モデル。プロンプトをもとに絵を生成する。
- StreamDiffusionの公式デモで使用され、READMEのコード例では `KBlueLeaf/kohaku-v2.1` を読み込む。
- StreamDiffusionではLCM-LoRAを追加して、少ないノイズ除去ステップで生成できるようにする。Kohakuが画像を生成し、LCM-LoRAが少ないステップでの生成を可能にし、StreamDiffusionが連続処理を効率化する。
- [モデル配布元](https://huggingface.co/KBlueLeaf/kohaku-v2.1) / [作者のモデル紹介](https://civitai.com/models/136268/kohaku-v2) / [StreamDiffusionでの使用例](https://github.com/cumulo-autumn/StreamDiffusion#image-to-image)

## SD-Turbo

- Stability AIがStable Diffusion 2.1をもとに開発した、高速な画像生成モデル。SDXL-Turboとは別のモデル。
- 元のモデルの生成能力を少ない処理で再現する「蒸留」という学習によって、1〜4ステップで生成できるようにしている。文章からの生成は1ステップでも可能。
- プロンプトからの画像生成と、入力画像を描き変えるimg2imgに使用できる。512×512を基本とする。
- StreamDiffusionの公式デモ・ベンチマークでも使われている。モデル自体が少ないステップで生成できるため、公式のSD-Turbo構成ではLCM-LoRAによる高速化を必要としない。
- 公式の使用方法では `guidance_scale=0.0` に設定する。ネガティブプロンプトは反映されない。
- [公式モデルカード](https://huggingface.co/stabilityai/sd-turbo) / [StreamDiffusionのベンチマーク](https://github.com/cumulo-autumn/StreamDiffusion#key-features)

## SDXL

- プロンプトや入力画像をもとに絵を生成するモデル。
- 文章や画像を、次の方法で入力する。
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
- InstantStyleの公式実装には、SDXLにIP-AdapterとControlNetを追加し、参考画像の画風と入力画像の形を使って生成する例がある。
- AssetInkで使う解像度・GPU・追加モデルを揃えて、生成にかかる時間を測る。
- [公式モデル](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) / [入力パラメータの公式仕様](https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/stable_diffusion_xl) / [img2imgの公式ガイド](https://huggingface.co/docs/diffusers/using-diffusers/img2img)

### LCM-LoRAを使う場合（通常のDiffusers構成）

- SDXL本体にSDXL用のLCM-LoRAを読み込み、ノイズ量と更新手順を管理するスケジューラーを `LCMScheduler` に替える。SD1.5系でも、対応する重みを使って同じ考え方で構成する。
- 公式ガイドでは、まず4〜8ステップ、`guidance_scale` は1〜2程度に設定して生成する。LCM論文の2〜4ステップという結果とは、モデル・構成が異なる。
- txt2imgのほか、img2imgやControlNetとの組み合わせにも適用できる。
- `guidance_scale=1.0` では通常のCFGが無効になり、ネガティブプロンプトも反映されない。
- CFGを有効にするとネガティブプロンプトを使えるが、追加計算が発生する。高い `guidance_scale` は画像の乱れを招くことがあるため、通常のSDXLと同じ値をそのまま使わない。
- [LCM-LoRAの公式利用ガイド](https://huggingface.co/docs/diffusers/main/en/using-diffusers/inference_with_lcm_lora)

## StreamDiffusion

- 画像生成モデルを繰り返し実行し、連続した画像の生成を高速化する仕組み。
- 次々に届く画像やプロンプトを処理し、img2img / txt2imgの結果を返す。AssetInkではサーバー側の連続生成処理に使う。
- 使用する画像生成モデル（公式デモ・ベンチマークの例）：
  - Kohaku V2／V2.1＋LCM-LoRA：生成モデルに少ないステップで生成できる追加の重みを適用する。
  - SD-Turbo：Stable Diffusion 2.1をもとに、少ないステップで生成できるよう学習したモデルを使う。
- 高速化の仕組み：
  - Stream Batch：複数フレームの異なるノイズ除去ステップをまとめて処理し、GPUを効率よく使う。
  - 計算の再利用・削減：プロンプトに関する計算の一部を事前に済ませ、Residual CFGで生成を誘導するための追加計算を減らす。
  - 類似画像のフィルタ：入力の変化が小さい場合は処理をスキップする。
  - 追加の高速化：Tiny VAEによる画像の変換や、TensorRTによる推論の最適化を組み合わせる。
- [arXiv](https://arxiv.org/abs/2312.12491) / [公式実装（GitHub）](https://github.com/cumulo-autumn/StreamDiffusion) / [SD-Turboの公式モデルカード](https://huggingface.co/stabilityai/sd-turbo)

### LCM-LoRAとの組み合わせ・生成設定

- Kohakuなどの生成モデルが絵を描き、LCM-LoRAが必要なステップ数を減らし、StreamDiffusionが連続処理を効率化する。LCM-LoRAはStreamDiffusionなしでも使える。
- 公式のKohaku使用例では、生成モデルを読み込んでStreamDiffusionに渡し、LCM-LoRAを読み込んでモデルの重みに統合する。使用するノイズ除去の段階は `t_index_list` で指定する。
- StreamDiffusionでは `cfg_type` でCFGの方式を選ぶ。
  - `full`：通常のCFG。
  - `initialize`：ネガティブプロンプトを指定できるRCFG Onetime-Negative。
  - `self`：ユーザー指定のネガティブプロンプトを使わないRCFG Self-Negative。
  - `none`：CFGなし。
- SD-Turboは公式の使い方に合わせ、CFGやネガティブプロンプトを使わない構成とする。
- [StreamDiffusionの使用例](https://github.com/cumulo-autumn/StreamDiffusion#image-to-image) / [CFGの設定](https://github.com/cumulo-autumn/StreamDiffusion#residual-cfg-rcfg)

### AssetInkでの検証

- 同じスケッチで「文章のみ」「IP-Adapter」「InstantStyle」を比較する。その後LCM-LoRAを追加し、生成時間と見た目の変化を測る。
- ステップ数を減らした際に、紙や布の質感、スケッチの形、プロンプトへの追従がどの程度変わるか確認する。同じseedでも通常生成と同じ絵になるとは限らない。
- プレビューと仕上げの切り替え方は、まだ検証していない。ステップ数の変更、LCM-LoRAの有効・無効、スケジューラーの切り替えを試し、速度と見た目の差を比べる。
- ステップ数の削減率が、そのままアプリ全体の高速化率になるわけではない。画像の変換・参考画像の処理・通信なども含めて測定する。
- SDXL＋IP-Adapter＋InstantStyle＋ControlNetをStreamDiffusionで実行できるか確認し、生成時間を測る。

## SemanticDraw

- ブラシで塗った領域ごとに「木」「空」などの意味とプロンプトを指定し、画像を生成する技法。領域ごとの内容が混ざる現象（content mixing）を減らす。
- AssetInkでは、見える線や色を保存する描画データと、「どの範囲が何を表すか」を保存する意味付きマスクを分けて持つ。
- 論文：[SemanticDraw: Towards Real-Time Interactive Content Creation from Image Diffusion Models](https://openaccess.thecvf.com/content/CVPR2025/html/Lee_SemanticDraw_Towards_Real-Time_Interactive_Content_Creation_from_Image_Diffusion_Models_CVPR_2025_paper.html)
- [arXiv](https://arxiv.org/abs/2403.09055) / [公式実装・デモの起動方法（GitHub）](https://github.com/ironjr/semantic-draw) / [プロジェクトページ](https://jaerinlee.com/research/semantic-draw)

## MultiDiffusion

- マスクなどで指定した複数の領域について、それぞれの生成処理を共通の画像に統合する技法。領域ごとに異なるプロンプトを指定できる。
- 論文：[MultiDiffusion: Fusing Diffusion Paths for Controlled Image Generation](https://arxiv.org/abs/2302.08113)
- [公式プロジェクトページ・生成例](https://multidiffusion.github.io/)

## IP-Adapter

- 参考画像の特徴を画像生成モデルに伝え、文章のプロンプトと一緒に反映する追加モデル。
- 参考画像を画像エンコーダーで読み取り、その特徴を生成処理へ渡す。画像を替えるたびに追加学習する必要はない。
- 通常のIP-Adapterは、画像と文章を併用できるが、「参考画像の色だけを使う」といった参照方法の指示を解釈するために学習したモデルではない。描きたい内容のプロンプトと、画像のどの要素を参考にするかの指示は区別する。
- 画風だけでなく、参考画像の人物や物の特徴も混ざる可能性がある。SDXL対応の重みと画像エンコーダーを使う。
- [公式実装](https://github.com/tencent-ailab/IP-Adapter)

### 参考画像を反映する流れ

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

## InstantStyle

- 参考画像の画風と描かれている物を分け、画風を中心に生成へ反映する技法。今回の構成ではIP-Adapterと組み合わせる。
- 画像の特徴から被写体に関する特徴を差し引いたり、生成モデルの画風に関係する部分だけに特徴を渡したりして、参考画像の被写体が生成結果に混ざるのを抑える。
- 色・素材感・雰囲気を反映しながら、元のキャラクターや構図の影響を抑える。
- 画風と内容を完全に分離できる保証はない。どの処理を使うかを記録して比較する。
- 画風と内容の分離は、特徴の処理やモデル内部への渡し方で制御する。「この部分の質感だけ使う」などの自由な文章による参照指示を解釈する仕組みとは異なる。
- [公式実装](https://github.com/instantX-research/InstantStyle)

## IP-Adapter-Instruct

- IP-Adapter-Plusを拡張し、参考画像と「画像の何を使うか」という指示を一緒に受け取る追加モデル。
- 生成する内容のプロンプトとは別に、参考画像の扱い方を指定する。
    - 例：`use the style`（画風を使う）、`use the colour`（色を使う）、`use the composition`（構図を使う）。
- 公式実装にはSD1.5・SDXL・SD3用の例がある。対応する重みを使い、学習済みの指示の種類もモデルごとに確認する。
- 「画風だけ参考にしたい」「色だけ使いたい」という操作の検証候補。任意の細かな指示や、日本語の指示への追従、参考画像の内容が混ざる程度は実際に確認する。
- 通常のIP-AdapterやInstantStyleとは別の比較候補として扱う。StreamDiffusionとの併用や生成速度は未検証。
- [公式実装・対応する指示](https://github.com/unity-research/IP-Adapter-Instruct) / [論文](https://arxiv.org/abs/2408.03209) / [モデル配布元](https://huggingface.co/CiaraRowles/IP-Adapter-Instruct)

## FLUX.2

- Black Forest Labsの画像生成・編集モデル群。複数の参考画像と文章を入力し、それぞれの画像をどう使うか指定できる。公式には、画像1を画像2の画風へ変える例がある。
- AssetInkで試す指示の例：「画像1のスケッチの形と配置を維持し、画像2の紙の質感と切り絵風の表現を取り入れる。色はスケッチに合わせる」。
- 画像生成モデル本体なので、SDXLに追加するIP-Adapterとは異なる構成になる。複数画像への指示を使う、別の生成経路として比較する。
- 自分のGPUサーバーで動かせる公開重みのモデルもある。採用する版を決め、必要なGPUメモリ・生成速度・指示への追従を確認する。
- 指示した要素だけを完全に取り込める保証はない。スケッチの形の保持、参考画像の被写体の混入、質感の反映を評価する。
- [公式紹介・生成例](https://bfl.ai/models/flux-2) / [公開モデルの公式実装](https://github.com/black-forest-labs/flux2)

## 参考画像の扱い方の比較

- 文章に変換する方法：参考画像から画風・色・質感などを文章にし、確認・編集して全体プロンプトへ渡す。文章に表せなかった視覚情報は生成モデルに伝わらない。
- 画像と参照指示を渡す方法：参考画像を保持し、「画風を使う」「色を使う」などの指示を、対応するモデルに渡す。IP-Adapter-InstructやFLUX.2を候補として検証する。
- AssetInkでは「参考画像・参考にする要素・補足指示」を保存する案とする。画像から作った説明文も編集できるようにし、元の画像を文章へ置き換えて捨てる必要はない。
- 参照する要素の選択肢や指示の自由度は、使うモデルが対応する範囲に合わせる。

## ControlNet

- 輪郭・深度・ポーズなどを画像生成モデルに伝え、生成する絵の形や配置を制御する追加モデル。AssetInkでは自分のスケッチの輪郭などを入力する。
- 比較では、各手法に同じスケッチの輪郭を渡し、参考画像の反映方法による見た目の違いを確認する。
- スケッチを生成に使う方法には、画像自体を描き変えるimg2imgもある。
- 追加の計算が必要で、輪郭だけを入力する場合は色を伝えられない。SDXLと組み合わせるときは、SDXL対応の重みを使う。
- [公式実装](https://github.com/lllyasviel/ControlNet) / [SDXLでの組み合わせ例](https://github.com/instantX-research/InstantStyle/blob/main/infer_style_controlnet.py)
