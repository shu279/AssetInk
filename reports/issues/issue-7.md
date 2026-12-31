# Issue #7 進捗報告: 参考画像の画風比較ツールと評価手順

Issue #7 で参考画像の画風を取り入れたときの輪郭保持と被写体混入を比べるため、権利上の制約がない合成参考画像と比較実行用の CLI を作成した。

CPU 上の模擬実行と単体テスト 27 件はすべて成功した。一方、現在の開発用 VM には NVIDIA GPU も Compute Engine の一覧取得権限もない。そのため A100 または H100 実機での画質比較と方式の採否決定は未完了であり、Issue #7 は開いたまま残す。

1. 紙と布の質感に無関係な被写体（ティーカップ）を組み合わせた 1024×1024 の合成参考画像を作成し、被写体混入を目視で切り分けられる入力を整えた。
2. 文章のみ、IP-Adapter、InstantStyle の 3 条件と ControlNet 併用の別トラックを同一条件で実行し、横並びの比較画像と評価シートを自動生成する `experiments/compare_reference_style.py` を実装した。
3. 実機での検証結果に応じて、参考画像を採用する経路と文章のみで進める経路の両方を Issue #8 へそのまま渡せる引き継ぎテンプレートを用意した。

## CPU での模擬検証で確認できた範囲

基準スケッチ（`experiments/assets/baseline_sketch_wooden_handle_metal_ornament.png`）に対し、新たに合成参考画像 `experiments/assets/reference_style_paper_cutout_teacup.png`（1024×1024 RGBA、SHA-256: `645886d3d7ca49dfe397446e66a5cc55c9037a3e39b79ddc678a3626c80ff8f3`）を用意した。

この参考画像は、粗い手漉き紙と織り布の質感を持つ切り絵調で描いた。木の柄や金属の飾りとは無関係なティーカップと受け皿に加え、湯気や葉も配置している。IP-Adapter や InstantStyle で生成した画像にこれらの形が混入した場合、目視ですぐに判別できる構成とした。画像は `experiments/generate_test_assets.py --asset all` で同一ハッシュのまま再生成でき、外部の著作物は含まない。

比較ランナー `experiments/compare_reference_style.py` では、全条件の入力と生成条件を揃える。具体的には同じ基準スケッチ（1024×1024）に対し、乱数シード `42` と元絵を変える強さ `strength=0.55` を共通に使う。CPU 上の模擬実行とモック CUDA テストで確認した項目は次のとおりである。

| 確認項目 | 確認方法 | 結果 |
| --- | --- | --- |
| 3 条件の同一入力比較 | `text_only`、`ip_adapter`、`instantstyle` を `--dry-run` とモック CUDA で実行 | 全条件が元寸法のまま別画像を出力し、InstantStyle では `up.block_0.1` のみへの注入設定を記録した |
| ControlNet の別トラック比較 | `--with-controlnet` を指定して別実行トラックで検証 | 基準スケッチから 1 枚の共通輪郭マップ `shared_contour.png` を生成し、同一 SHA-256 を全 3 条件へ渡した |
| 横並び比較と評価シート | 出力された `contact_sheet.png`、`comparison.html`、`evaluation_rubric.json` を検証 | 入力、参考画像、共通輪郭、各条件の出力を 1 枚に並べ、輪郭と配置、色と質感、被写体混入を別々に採点する枠を生成した |
| 失敗例の記録と異常終了 | `--simulate-failure-condition` とモック CUDA OOM で検証 | 失敗条件の原因と段階を結果と失敗一覧へ記録し、残りの条件を完了したうえで非ゼロ終了コード `6` を返した |
| GPU 統一と機種制限 | モック CUDA で A100、H100、T4 と順序変更（`instantstyle` → `text_only`）を検証 | T4 は終了コード `5` で拒否し、順序変更時は `unload_ip_adapter()` の呼び出しを確認した |

注記: 表にある模擬実行の画像、処理時間、および自動代理指標（エッジ重なり率と色ヒストグラム類似度）は CPU スタブによる動作確認である。SDXL と各アダプターの実際の画質、被写体混入の度合い、VRAM（GPU メモリ）使用量を示すものではない。

## A100 / H100 実機で未確認の項目と完了条件の達成状況

開発用 VM の `assetink` における GPU 不在と `gcloud` 権限の制約は Issue #2 の報告（`reports/issues/issue-2.md`）と同じである。Issue #7 の完了条件に対する現在の達成状況は次のとおりである。

| Issue #7 の完了条件 | CPU 模擬確認 | A100 / H100 実機確認 |
| --- | --- | --- |
| 同一入力の結果を横に並べ、輪郭と配置、色と質感、被写体混入を別々に判断できる | `contact_sheet.png`、`comparison.html`、`evaluation_rubric.json` の自動生成を完了 | 実機出力の目視比較と 3 観点の採点が未実施 |
| 反映強度と追加モデルの版を記録し、A100 か H100 に揃えて処理時間と VRAM を比べる | 各版・強度・`torch.cuda.Event`・`max_memory_allocated` の記録とモック検証を完了 | 実機での重み確定版、推論時間、VRAM ピークの実測が未実施 |
| 採用する方法と理由、失敗した例を残す（効果不明なら文章のみも記録） | 失敗記録、採否記入欄、参考画像採用と文章のみの 2 経路テンプレートを完了 | 実機結果にもとづく最終的な採否判断が未実施 |

## 次にすべきこと

### A100 / H100 実機での再開手順（Session A 後半）

`experiments/gpu_plan.md` の Session A に従い、Issue #2 と同じ一時 VM（A100 `a2-highgpu-1g` または H100 `a3-highgpu-1g` のどちらかに統一）上で次の 2 トラックを順に実行する。

```sh
# トラック 1: img2img のみ（基準比較）
.venv-gpu/bin/python experiments/compare_reference_style.py \
  --backend diffusers --device cuda --dtype bf16 \
  --input experiments/assets/baseline_sketch_wooden_handle_metal_ornament.png \
  --reference-image experiments/assets/reference_style_paper_cutout_teacup.png \
  --output-dir experiments/runs/issue7-img2img \
  --strength 0.55 --seed 42 --num-inference-steps 30 --guidance-scale 7.5 \
  --scheduler euler --ip-adapter-scale 0.6 \
  --instantstyle-mode style_only --instantstyle-scale 0.8 \
  --repeats 3

# トラック 2: ControlNet 併用（同一輪郭マップを全 3 条件へ渡す別比較）
.venv-gpu/bin/python experiments/compare_reference_style.py \
  --backend diffusers --device cuda --dtype bf16 --with-controlnet \
  --input experiments/assets/baseline_sketch_wooden_handle_metal_ornament.png \
  --reference-image experiments/assets/reference_style_paper_cutout_teacup.png \
  --output-dir experiments/runs/issue7-controlnet \
  --strength 0.55 --seed 42 --num-inference-steps 30 --guidance-scale 7.5 \
  --scheduler euler --ip-adapter-scale 0.6 \
  --instantstyle-mode style_only --instantstyle-scale 0.8 \
  --controlnet-scale 0.5 --repeats 3
```

必要に応じて `--ip-adapter-scale` と `--instantstyle-scale` の調整、および `--instantstyle-mode style_blocks_plus_content_sub` の追加比較を行い、出力一式を手元へ回収してから VM を削除する。

### 採否の判断基準と Issue #8 への引き継ぎ

回収した `contact_sheet.png` と `comparison.html` を目視で比べ、次の条件で仕上げ方式を決めて `evaluation_rubric.json` へ記録する。

- 参考画像採用の経路: InstantStyle または IP-Adapter が文章のみより紙と布の質感を自然に伝え、かつ木の柄と金属の飾りの輪郭を保ちながらティーカップの混入を抑えられた場合。`issue_8_handoff_templates.reference_image_adopted` の設定と反映強度、追加モデルの版を Issue #8 へ渡す。
- 文章のみで進める経路: 参考画像を使う効果を確認できない場合、または被写体混入や VRAM 超過が許容できない場合。`issue_8_handoff_templates.text_only_fallback` の再現設定と不採用の理由・失敗例を Issue #8 へ渡す。

## 検証の限界と方法

本報告の実行確認は、CPU 上の `--dry-run` スタブとモック CUDA モジュールによる単体テストに限られる。IP-Adapter と InstantStyle による質感の反映と被写体混入の抑止効果は、A100 または H100 実機で出力を比べるまで判断できない。ControlNet 併用時の VRAM 増分と推論時間も実測が要る。

単体テストは次のコマンドで再実行できる。Python 3.12 の標準ライブラリのみで Issue #2 の 18 件と Issue #7 の 9 件、合計 27 件すべて成功することを確認した。

```sh
python3 -m unittest discover -s tests/experiments -v
```
