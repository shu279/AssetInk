# ベタ塗りから素材の細部を描き起こす生成モデルの比較計画と候補一覧

Issue #78（親 #72）で現行の SDXL を調整して使い続けるか、別の生成モデルへ切り替えるかを判断するため、公開重みの候補一覧と目隠し比較の手順をまとめた。

現時点では生成モデルを切り替えず、同色対照と3つの条件付けトラックを分けた目隠し評価を A100 または H100 の実機で実施してから採否を決めるのがよい。

1. 現行の SDXL 構成は A100（40 GB、bf16、1024×1024）でプレビュー 673.9 ms・仕上げ 1715.8 ms の速度と潜在空間 MultiDiffusion による境界連続性（同色境界 L1 0.4）を確認済みである（#7・#8・#47〜#49）。
2. 一方、#72 の 512×512 の3素材ベタ塗り（木・金属・淡いピンク `#FFD4D4` の花柄レース）では、日本語の素材説明だけを渡した自動プレビュー（実効3ステップ）で花柄や網目をほとんど見分けられなかった。
3. 現行設定の調整で改善する範囲とモデル変更で改善する範囲を分けるため、11候補を同じ入力・同じ3シード（42、101、202）で目隠し比較する CLI（`experiments/compare_material_models.py`）を用意した。全候補の #78 条件での画質・遅延・VRAM は【要確認】（A100 / H100 未実測）である。

## 現行 SDXL で確認済みの実測値と未確認の範囲

現行の SDXL 構成には A100 実機で得た速度・VRAM・境界連続性の基準値があるが、#72 と同じ 512×512 のベタ塗りから模様を描き起こす力は各候補とも未実測である。以下の実測値は `experiments/presets/mvp_inference_presets.json`（2026年12月31日、NVIDIA A100-SXM4-40GB、`a2-highgpu-1g`、ドライバー `580.196.11`、CUDA `12.4`、`bf16`、`1024×1024`、`stabilityai/stable-diffusion-xl-base-1.0` 版 `462165984030d82259a11f4367a4eed129e94a7b`）にもとづく。

| 項目 | 現行 SDXL の確認済み事実 | #78 における位置づけ |
| --- | --- | --- |
| 初回モデル読み込み | 本体 `7861.8 ms`、LCM-LoRA `13233.4 ms`（A100 実測） | 各代替候補の初回読み込み時間は【要確認】 |
| プレビュー推論 | `673.9 ms`・VRAM ピーク `7515.3 MiB`（TAESDXL 併用、6 steps・実効 3 steps、CFG 1.5）。4 steps CFG 1.5 は `477.6 ms` | 512×512 ベタ塗りでの細部描写は【要確認】 |
| 仕上げ推論 | `1715.8 ms`・Edge IoU `0.873`（DPM++ 2M Karras、25 steps・実効 13 steps、CFG 7.5） | `strength` 引上げや候補モデルとの画質差は【要確認】 |
| 参考画像の反映 | InstantStyle（`style_only`、scale `0.8`）で `2083.4 ms`・VRAM `13657.0 MiB`、被写体混入なし（#7・#49） | `with_reference` トラックで別評価する |
| 隣接素材の境界 | 潜在空間 MultiDiffusion で同色境界 L1 `0.4`（ピクセル合成は `3.6`）、2 素材 `3602.3 ms`（#48） | 3 素材ベタ塗りでの花柄混入有無は【要確認】 |
| #72 再現時の現象 | 版 `e5b5377` の `512×512`（`layer_01`、`rev 37`）で淡いピンク `#FFD4D4` の帯に陰影のみが付き、花柄と網目が弱かった | 現行基準（`sdxl_baseline`）として比較の起点に置く |

`sdxl_tuned` は `sdxl_baseline` と同じ SDXL 1.0 の重みを使い、ステップ数、`strength`、プレビュー時の VAE、素材向けプロンプトの扱いを調整した対照条件である。まず `sdxl_tuned` と `sdxl_baseline` の差を測り、モデル変更が本当に必要かどうかを切り分ける。

## 候補モデル 11 構成の利用条件と AssetInk 機能への対応

商用利用の可否と VRAM の上限を踏まえると、A100（40 GB）でそのまま本番候補にできるのは 7 構成である。SDXL 派生 3 種、Apache-2.0 の `FLUX.1 [schnell]` と `FLUX.2 [klein] 4B`、売上条件付きの SD3.5 の 2 種が該当する。`FLUX.1 [dev]` と `FLUX.2 [dev]` は非商用ライセンスであり、そのまま商用製品へ組み込めないため、品質上限を測る参照候補として位置づける。

以下の表で最小 VRAM（GB）は `bf16` での非量子化推論を前提とした公開仕様上の目安である。AssetInk の入力条件における実測 VRAM ピークは、すべての候補で A100 / H100 による確認が要る（【要確認】）。モデルの版（コミット SHA）は `sdxl_baseline` と `sdxl_tuned` のみ検証済み SHA を固定した。その他の候補は実機実行時に `resolve_hf_commit_hash` で確定値を記録する。

| candidate_id | モデル ID | ライセンスと商用条件 | 最小 VRAM（bf16 目安） | 素材マスク | 参考画像 | 投げ縄マスク | ネガティブ | #78 実機状態 |
| --- | --- | --- | ---: | --- | --- | --- | --- | --- |
| `sdxl_baseline` | `stabilityai/stable-diffusion-xl-base-1.0` | CreativeML Open RAIL++-M（商用可） | 10.0 GB | 対応（潜在 MultiDiffusion） | 対応（InstantStyle） | 対応 | 対応 | 基準値あり・#78 条件は未実測 |
| `sdxl_tuned` | `stabilityai/stable-diffusion-xl-base-1.0` | CreativeML Open RAIL++-M（商用可） | 10.0 GB | 対応（潜在 MultiDiffusion） | 対応（InstantStyle） | 対応 | 対応 | 未実測 |
| `animagine_xl_4` | `cagliostrolab/animagine-xl-4.0` | CreativeML Open RAIL++-M（商用可） | 10.0 GB | 対応（SDXL 互換） | 対応（SDXL 互換・要検証） | 対応 | 対応 | 未実測 |
| `illustrious_xl` | `OnomaAIResearch/Illustrious-xl-early-release-v0` | Fair AI Public License 1.0-SD（商用可・版ごとに要確認） | 10.0 GB | 対応（SDXL 互換） | 対応（SDXL 互換・要検証） | 対応 | 対応 | 未実測 |
| `kohaku_xl_zeta` | `KBlueLeaf/Kohaku-XL-Zeta` | Fair AI Public License 1.0-SD（商用可） | 10.0 GB | 対応（SDXL 互換） | 対応（SDXL 互換・要検証） | 対応 | 対応 | 未実測 |
| `sd35_medium` | `stabilityai/stable-diffusion-3.5-medium` | Stability AI Community License（年商 100 万ドル未満無料・要申請） | 14.0 GB | 領域合成で対応 | 未対応（未統合） | 対応 | 対応 | 未実測 |
| `sd35_large` | `stabilityai/stable-diffusion-3.5-large` | Stability AI Community License（年商 100 万ドル未満無料・要申請） | 24.0 GB | 領域合成で対応 | 未対応（未統合） | 対応 | 対応 | 未実測 |
| `flux1_schnell` | `black-forest-labs/FLUX.1-schnell` | Apache-2.0（商用可） | 24.0 GB | 領域合成で対応 | 未対応（未統合） | 対応 | 非対応 | 未実測 |
| `flux1_dev` | `black-forest-labs/FLUX.1-dev` | FLUX.1 [dev] Non-Commercial（非商用のみ・要申請） | 24.0 GB | 領域合成で対応 | 未対応（未統合） | 対応 | 非対応 | 未実測 |
| `flux2_klein_4b` | `black-forest-labs/FLUX.2-klein-4B` | Apache-2.0（商用可） | 14.0 GB | 領域合成で対応 | 対応（複数画像入力・要検証） | 対応 | 非対応 | 未実測 |
| `flux2_dev` | `black-forest-labs/FLUX.2-dev` | FLUX Non-Commercial（非商用のみ・要申請） | 64.0 GB | 領域合成で対応 | 対応（複数画像入力・要検証） | 対応 | 非対応 | 未実測（H100 80 GB 推奨） |

SDXL 派生の 3 候補（`animagine_xl_4`、`illustrious_xl`、`kohaku_xl_zeta`）は SDXL の UNet と VAE を共有する。境界の段差を抑えて複数素材を同時に統合する潜在空間 MultiDiffusion や、InstantStyle の実装をそのまま流用しやすい。ただし LCM-LoRA との相性や日本語プロンプトへの反応は実機で確認する必要がある。

SD3.5（2.5B・8B）と FLUX.1（12B）はテキストエンコーダーに T5-XXL を備え、長い素材説明を扱いやすい可能性がある。一方で AssetInk の潜在空間 MultiDiffusion や参考画像アダプターは未整備である。現時点の比較スクリプトでは素材マスクを領域ごとのマスク合成で動かし、参考画像トラック（`with_reference`）は `skipped_unsupported` として明示的に除外する。また FLUX.1 と FLUX.2 の蒸留系構成では標準の CFG によるネガティブプロンプトが使えないため、全体ネガティブプロンプト要件（`plan.md`）との兼ね合いも確認対象になる。

FLUX.2 は `model.md` に挙げた複数画像入力の候補である。`FLUX.2 [klein] 4B` は Apache-2.0 かつ 14 GB 級の構成で A100（40 GB）に収まる見込みがあるが、Diffusers 側の対応版と日本語指示への追従は未確認である。`FLUX.2 [dev]`（32B）は非量子化 `bf16` で A100（40 GB）を超えるため、H100（80 GB）での計測または量子化条件の切り分けが必要になる。

## 同色対照と3トラック分離による目隠し評価プロトコル

単純な色面から素材の特徴を描き起こせるかを公平に測るため、入力画素を完全に一致させた同色対照ペアを用意し、条件付けの3トラックと目隠し出力を分離して実行する。基準解像度は #72 と同じ `512×512` の透過 RGBA PNG とし、各条件を3つの乱数シード（`42`、`101`、`202`）で反復する。

| 対照ペア ID | 共通の塗色（厳密一致） | 細部を描き起こす対象 | 平らな対照（コントロール） |
| --- | --- | --- | --- |
| `lace_vs_plain_cloth` | `#FFD4D4` | 美しいふんわりしたレース。装飾感のある花柄がある。 | 無地のピンクの布。模様や刺繍のない平らな生地。 |
| `wood_vs_brown_resin` | `#8B5A2B` | 彫刻と木目のある天然木。繊維の流れと自然な色むらがある。 | 滑らかな茶色の樹脂。木目や彫刻のない均一でつるっとした表面。 |
| `metal_vs_matte_gray` | `#B0B8C1` | 磨かれたヘアライン仕上げの銀色の金属。光沢と縁のハイライトがある。 | 平らでマットな灰色の板。光沢や反射のない均一なつや消し面。 |

レイアウトは単一素材と隣接 3 素材の 2 種類を用意する。単一素材は中央 384×384 の単色矩形である。隣接 3 素材は木・金属・レースの 3 帯が隙間ゼロで接する 384×384 のパネルで、3 つの素材マスクは 1 画素も重ならない。隣接 3 素材では同じシードで次の 5 条件を比べる。

| 条件 ID | 入力とプロンプトの設定 | 確かめること |
| --- | --- | --- |
| `adjacent_3mat_detailed` | 全 3 帯に細部を描き起こすプロンプトを与える | 隣接した状態での模様と質感の再現 |
| `adjacent_3mat_control` | 全 3 帯に平らな対照プロンプトを与える | 同一 RGB 入力に対する細部表現の差 |
| `adjacent_3mat_lace_swap` | ピンク帯だけを無地の布へ入れ替える | 隣の木と金属への花柄の混入有無 |
| `adjacent_3mat_stroke_added` | 木の帯の内部に小さな線を 1 本足す | 触れていない金属とレースの安定性 |
| `adjacent_3mat_lasso_lace` | ピンク帯だけに投げ縄マスクをかける | 選択外が 0 画素改変であること |

条件付けは次の 3 トラックに厳密に分け、異なるトラックの出力や集計値を混ぜない。

1. `jp_only`（主基準）: 日本語の素材説明のみを渡す。全体プロンプト、ネガティブプロンプト、参考画像は空にする。
2. `en_equivalent`: `jp_only` と同じ意味の英語プロンプトを渡す。参考画像は使わない。
3. `with_reference`: 日本語の素材説明に加えて共通の参考画像を渡す。`supports_reference_image` が `false` の候補は黙って処理せず、`skipped_unsupported` と理由を `manifest.json` に残す。

評価者の先入観を除くため、生成画像とコンタクトシートは `blinded/candidate_A`、`blinded/candidate_B` のように匿名化した名前だけで保存する。モデル名との対応表は実行ディレクトリ直下の `blind_key.json` に分離し、決定論的なシード（既定 `7801`）で順序を固定する。採点者は `blind_key.json` を開く前に、`blinded/blind_rubric.json` の 4 項目を目視で採点する。

- 同色対照での模様と質感の識別
- 隣接する素材間での混入の抑制
- 構図と基調色の保持
- 描き足し前後の安定性

処理時間と GPU メモリは次の 4 区分に分けて `manifest.json` と `summary.md` に記録する。

- 初回モデル読み込み時間（`cold_model_load_ms`）
- 初回推論時間（`first_inference_ms`）
- ウォームアップ後の推論時間（個別値・中央値・95 パーセンタイル）
- VRAM ピーク使用量（`max_memory_allocated`・`max_memory_reserved`）

`summary.md` では `sdxl_tuned - sdxl_baseline`（設定調整の効果）と各代替候補の対 `sdxl_baseline`・対 `sdxl_tuned` の差分を別の表で示す。

## 次にすべきこと

採否を決める前に行う検証は次のとおりである。

- NVIDIA A100（`a2-highgpu-1g`、`bf16`、`512×512`）で、`sdxl_baseline`、`sdxl_tuned`、SDXL 派生 3 候補、SD3.5、FLUX.1、`FLUX.2 [klein] 4B` を `experiments/compare_material_models.py --backend diffusers --device cuda` で一括実行し、出力・`manifest.json`・`summary.md` を回収する。
- `blind_key.json` を開く前に、`blinded/contact_sheet_*.png` を目視採点して `blinded/blind_rubric.json` へ記入する。`FLUX.2 [dev]` を参照比較する場合は、H100（80 GB）での計測条件を A100 の表と混ぜずに別枠で残す。

A100 での目隠し評価を終えたあとに選ぶ選択肢と判断条件を下表に整理する。

| 選択肢 | 支える根拠（確認項目） | 選ぶ条件 |
| --- | --- | --- |
| 現行 SDXL の設定調整（`sdxl_tuned`）を採用する | `sdxl_tuned - sdxl_baseline` の同色対照差、既存の速度・VRAM 実績（#47〜#49） | `jp_only` または日本語翻訳併用の調整だけで 3 素材の細部と境界分離が合格し、プレビュー遅延も許容範囲に収まるとき |
| SDXL 派生モデル（Animagine / Illustrious / Kohaku-XL）へ切り替える | 潜在空間 MultiDiffusion・InstantStyle の互換性と、対 `sdxl_tuned` の画質上乗せ | `sdxl_tuned` を上回る細部描写を同等の VRAM・速度で達成し、LCM-LoRA プレビューと利用条件にも問題がないとき |
| 別系統モデル（SD3.5 / FLUX.1 / FLUX.2）を仕上げ専用または全面導入する | 対 `sdxl_tuned` の大幅な細部向上、A100 実測の遅延・VRAM、商用ライセンス条件 | SDXL 系統ではベタ塗りからの模様生成が不十分で、商用可能なモデルが追加実装コスト（参考画像・領域統合・ネガティブ制約）を上回る差を示したとき |
| モデル変更を見送り、前処理やプロンプト翻訳・参考画像機能（#73〜#79）を優先する | `jp_only` と `en_equivalent`・`with_reference` の差 | 候補モデル間の差より日本語入力や生成強度・小領域拡大の影響が大きいと判明したとき |

## データの限界

- CPU 環境の `--dry-run` と `--backend stub` は CLI 引数、同色対照フィクスチャの不変条件、目隠し鍵の決定性、マニフェスト集計だけを確かめる模擬実行であり、`real_gpu_verified: false` を記録する。模擬実行の画素差分や処理時間は実機の画質・速度・VRAM を代表しない。
- 本書のライセンス種別と最小 VRAM（GB）は各モデルの公開モデルカードにもとづく整理であり、版更新によって変わり得る。実機導入前に Hugging Face 上の該当リビジョンでライセンス本文とゲート条件を再確認する。
- SD3.5・FLUX.1・FLUX.2 では AssetInk 向けの潜在空間 MultiDiffusion が未実装のため、隣接 3 素材の境界自然さはマスク付き領域合成での計測値になる。本格採用を検討する場合は、境界統合方式の追加検証が必要である。

## 実行手順

CPU での模擬検証と単体テストは次のコマンドで実行できる（追加パッケージ不要、`experiments/runs/` 配下は Git 管理対象外）。

```sh
# 候補一覧の JSON 確認
python3 experiments/compare_material_models.py --list-candidates

# CPU での模擬実行（512x512、全3トラック、プレビューと仕上げ、3シード）
python3 experiments/compare_material_models.py --dry-run \
  --output-dir experiments/runs/issue78-dryrun \
  --candidates sdxl_baseline sdxl_tuned animagine_xl_4 flux1_schnell flux2_klein_4b

# CPU スタブ実行
python3 experiments/compare_material_models.py --backend stub \
  --output-dir experiments/runs/issue78-stub \
  --candidates sdxl_baseline sdxl_tuned

# 単体テスト
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest \
  tests/experiments/test_material_model_comparison.py -v
```

NVIDIA A100（`a2-highgpu-1g`）または H100（`a3-highgpu-1g`）実機での計測コマンドは次のとおりである（VM の手配と回収は `experiments/gpu_plan.md` に従う）。

```sh
.venv-gpu/bin/python experiments/compare_material_models.py \
  --backend diffusers \
  --device cuda \
  --dtype bf16 \
  --size 512 \
  --seeds 42 101 202 \
  --tracks jp_only en_equivalent with_reference \
  --modes preview finish \
  --candidates sdxl_baseline sdxl_tuned animagine_xl_4 illustrious_xl kohaku_xl_zeta \
               sd35_medium sd35_large flux1_schnell flux2_klein_4b \
  --continue-on-error \
  --output-dir experiments/runs/issue78-a100
```
