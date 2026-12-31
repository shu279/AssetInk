# Issue #8 進捗報告: プレビューと仕上げの推論比較ツールと暫定プリセット

Issue #8 で描画中のプレビュー設定と仕上げ設定を同じ描画履歴で比べるため、7 フレームの描画履歴データと比較ベンチマーク CLI を作成した。あわせて `#11` と `#16` 向けの暫定プリセットを用意した。

CPU 上の模擬実行と単体テスト 34 件はすべて成功した。一方、現在の開発用 VM には NVIDIA GPU も Compute Engine の一覧取得権限もない。そのため A100 または H100 実機での処理時間と VRAM（GPU メモリ）の計測、および画質確認は未完了であり、Issue #8 は開いたまま残す。

1. 基準スケッチを 7 段階の筆順へ分解した合成描画履歴（`experiments/assets/stroke_history_wood_metal.json`）を作成し、微小な描き足しフレーム 6 と 7 の画素変化とコサイン類似度を定量化した。
2. 通常 SDXL と SDXL 用 LCM-LoRA の静止画比較、7 フレーム描画履歴の再生比較、`preview -> finish -> preview` の切り替え計測を行う `experiments/compare_preview_finish.py` を実装した。
3. `#11` の推論サーバーと `#16` の実機検証へそのまま渡せる暫定設定と非対応組み合わせの一覧を `experiments/presets/mvp_inference_presets.json` にまとめた。

## CPU での模擬検証と描画履歴解析で確認できた範囲

`experiments/generate_test_assets.py` を使い、木の柄と金属の飾りを 7 フレームで順に描き進める合成描画履歴を定義した。フレーム 6 は Issue #2・#7 の基準スケッチとバイト単位で一致し、直前のフレーム 5 に対して金属飾り内部の細い彫り線 2 本（変化画素率 `0.26%`）だけを加えている。フレーム 7 はガード上部の小さなハイライト線 1 本（変化画素率 `0.085%`）だけを加える構成とした。

1024×1024 の白背景上で連続フレーム間のコサイン類似度を計算したところ、背景画素が全体の約 88% を占めるため高い値になった。大きなパーツ追加であるフレーム 4（変化画素率 `3.90%`）でも `0.995269` に達し、微小な描き足しのフレーム 6 は `0.999905`、フレーム 7 は `0.999942` であった。この結果から、StreamDiffusion 既定の類似画像フィルタ（閾値 `0.98`）を有効にすると、模擬実行では 7 フレーム中 6 フレームが省かれることが分かった。省かれた 6 フレームには微小な描き足し 2 件も含まれる。

| 確認項目 | 確認方法 | 結果 |
| --- | --- | --- |
| 静止画 5 条件の比較 | 通常 SDXL（30 ステップ・CFG 7.5）と LCM-LoRA 4 条件（4〜8 ステップ・CFG 1.0〜2.0）を検証 | 全条件の有効ステップ数、中央値・95 パーセンタイル、細線再現代理指標、横並び比較画像を出力した |
| 微小な描き足しの欠落判定 | 7 フレーム描画履歴で StreamDiffusion なし、類似フィルタ有効（`0.98`）、類似フィルタ無効を比較 | フィルタ有効時は微小な描き足し 2 件が省かれ、フィルタ無効時と Diffusers 逐次実行では 7 件すべて処理した |
| `preview -> finish -> preview` 切り替え | 単一常駐 UNet 上の `disable_lora()`・`enable_lora()` とスケジューラー切替をモック CUDA で検証 | ベース重みと LoRA 重みの再読み込みなしで往復でき、遷移中のピーク VRAM と切り替え時間を記録した |
| 機能対応表と異常系 | CFG 1.0 でのネガティブプロンプト無効化、LCM-LoRA＋IP-Adapter 疎通、非対象 GPU（L4）、切替時 OOM を検証 | L4 は終了コード `5`、切替時 OOM は `empty_cache()` 後に終了コード `6` で異常終了した |

注記: 表にある模擬実行とモック CUDA の処理時間、VRAM 数値、および細線再現・質感の代理指標は動作確認用である。A100 または H100 実機での実際の推論時間、メモリ使用量、描画品質を示すものではない。

## A100 / H100 実機で未確認の項目と完了条件の達成状況

開発用 VM の GPU 不在と `gcloud` 権限の制約は Issue #2 の報告（`reports/issues/issue-2.md`）と同じである。Issue #8 の完了条件に対する現在の達成状況は次のとおりである。

| Issue #8 の完了条件 | CPU 模擬確認 | A100 / H100 実機確認 |
| --- | --- | --- |
| 入力・解像度を揃え、ステップ数・スケジューラー・CFG 方式と強さを記録する | 5 条件のマニフェスト記録とモック検証を完了 | 実機での 1024×1024 計測が未実施 |
| 初回と読み込み後を分け、時間・VRAM ピーク・細線欠落・質感変化・微小描き足し省略を調べる | 類似フィルタによる微小描き足し省略の数理検証と計測枠を完了 | 実機での時間・VRAM ピーク・細線と質感の目視比較が未実施 |
| プレビュー→仕上げ→プレビューの切り替え時間と重み再読み込み有無を記録する | 単一 UNet の LoRA 切替実装とモック検証を完了 | 実機での切り替えミリ秒数と遷移ピーク VRAM の実測が未実施 |
| 参考画像とネガティブプロンプトの可否、動かない組み合わせと原因を残す | 対応表と暫定プリセット（`mvp_inference_presets.json`）を作成済み | 実機での LCM-LoRA＋参考画像・ControlNet・StreamDiffusion の動作可否確認が未実施 |

## 次にすべきこと

### A100 / H100 実機での再開手順（Session B）

`experiments/gpu_plan.md` の Session B に従い、Issue #7 と同じ GPU 機種（A100 `a2-highgpu-1g` または H100 `a3-highgpu-1g`）で次のコマンドを実行する。実行前に `experiments/requirements-gpu.txt`（`peft>=0.13.0` を含む）を導入しておく。

```sh
.venv-gpu/bin/python experiments/compare_preview_finish.py \
  --backend diffusers --device cuda --dtype bf16 \
  --size 1024 --strength 0.55 --seed 42 --repeats 3 \
  --output-dir experiments/runs/issue8-preview-finish
```

出力された `contact_sheet_static.png`、`contact_sheet_replay.png`、`comparison.html`、`manifest.json` を回収したうえで、`experiments/presets/mvp_inference_presets.json` の暫定ステータスと推奨値を実測結果へ更新する。

### #11 と #16 への引き継ぎ

- 暫定プリセット: `experiments/presets/mvp_inference_presets.json`（`verification_status: "provisional_cpu_dry_run_pending_a100_h100"`）
- プレビュー暫定設定（`modes.preview`）: SDXL＋LCM-LoRA（`latent-consistency/lcm-lora-sdxl`）、`LCMScheduler`、6 ステップ（有効 3 ステップ）、`guidance_scale=1.5`（ネガティブプロンプト有効）。最速案の 4 ステップ・`guidance_scale=1.0` を選ぶ場合は `GET /capabilities` の `supports_negative_prompt` を `false` に設定する。
- 仕上げ暫定設定（`modes.finish`）: 通常 SDXL（LoRA 無効）、`EulerDiscreteScheduler`、30 ステップ、`guidance_scale=7.5`。参考画像方式は Issue #7 の実機結果に従い InstantStyle または文章のみを選択する。
- 切り替え方式（`switch_strategy`）: 単一常駐 SDXL UNet に LCM-LoRA を非融合で読み込み、`disable_lora()`・`enable_lora()` とスケジューラー切替だけで往復する（ベース重みの再読み込みなし）。
- 非対応組み合わせと注意点: `guidance_scale <= 1.0` でのネガティブプロンプトは無効となる。孤立レイヤー描画では StreamDiffusion 既定の類似画像フィルタ（`0.98`）が微小な描き足しを省くため、更新判定は `#5`・`#12` の `edit_revision` で行う。上流の StreamDiffusion と SDXL＋IP-Adapter＋ControlNet の併用は未対応として扱う。
- `#16` 向け再生データ: `experiments/assets/stroke_history_wood_metal.json`（フレーム PNG の生成コマンドは同ファイル内の `render_command` に記載）。

## 検証の限界と方法

本報告で確認した内容は、CPU 上の `--dry-run` スタブと画素の類似度解析、およびモック CUDA モジュールによる単体テストに限られる。A100 または H100 実機での LCM-LoRA の画質変化とモード切り替え時間は実測が要る。参考画像と LCM-LoRA を同時適用したときの安定性も、実機で確かめる必要がある。

単体テストは次のコマンドで再実行できる。Python 3.12 の標準ライブラリのみで全 34 件（Issue #2 が 18 件・Issue #7 が 9 件・Issue #8 が 7 件）すべて成功することを確認した。

```sh
python3 -m unittest discover -s tests/experiments -v
```
