# Issue #11 報告: 素材別条件付け・生成範囲保護・プレビューと仕上げ切り替え・参考画像分離の実装

Issue #8 の推論プリセットと Issue #6 の素材マスク仕様を常駐型 GPU 推論サーバー（`server/gpu_server.py`、`server/inference/`）へ統合した。単一 UNet 上での `preview` と `finish` 切り替え、複数素材の領域別条件付け、投げ縄範囲外と透過境界の厳密な保護、および参考画像のゼロ漏洩分離を実装した。CPU スタブとモック CUDA による API テスト全 35 件、および起動済み `gpu_server` への `#4` 共通適合テストが通過した。実機 A100 / H100 での視覚的な混ざり確認と実測時間は GPU VM がないため未実施であり、再開手順を末尾に残した。

## 実装した機能と構成

| ファイル | 追加・変更内容 |
| --- | --- |
| `server/inference/presets.py` | `experiments/presets/mvp_inference_presets.json` を読み込み、`GET /capabilities` へモード別既定値、ネガティブプロンプト対応可否、参考画像方式、機能フラグを動的反映 |
| `server/inference/regional.py` | `materials[]` と `region_mask_png_base64` を分離した `RegionalConditioningPlan`、共通の `global_prompt` を保ちながら素材別に生成して 1 px フェザー合成する MultiDiffusion 方式、`analyze_material_swap()` 診断 |
| `server/inference/swap_diagnostic.py` | 隣り合う木・金属の入れ替え診断 CLI（ローカルスタブおよび起動済み GPU サーバーの両方へ実行可能） |
| `server/inference/diffusers_engine.py` | SDXL 本体と LCM-LoRA を 1 回だけ読み込み、`enable_lora()`/`disable_lora()` と `LCMScheduler`/`EulerDiscreteScheduler` の切り替えで重みを再読み込みせず `preview`・`finish` を往復。`try/finally` で `unload_ip_adapter()` を実行し参考画像の残留を防止 |
| `server/inference/stub_engine.py` | 同一のプリセット・領域計画・ステートレス参考画像処理を用いて GPU なしで素材入れ替えと範囲保護を再現 |
| `server/gpu_server.py` | `--presets-path`、`--preview-no-cfg`、`--reference-image-mode`、`--regional-feather-radius` 引数を追加 |
| `tests/api/test_material_inference.py` | プリセット反映、木・金属入れ替え、同色素材、投げ縄範囲保護、単一 UNet 切り替え、CFG 無効警告、参考画像分離と OOM 後クリーンアップ、複数領域キャンセルの自動テスト |

## 完了条件の確認結果

開発環境（Ubuntu 24.04、Python 3.12.3、CPU のみ）で以下を実行した。

- API 単体・統合テスト一式（`python3 -B -m unittest discover -s tests/api -v`）: 35 件すべて通過。
- 起動済み `server.gpu_server --backend stub` への `#4` 共通適合テスト: 対象 9 件すべて通過（障害注入 3 件は自動スキップ）。
- 木・金属入れ替え診断（`python3 -B -m server.inference.swap_diagnostic`）: 3 ケースすべてで範囲外・透明背景・アルファの不一致 0 画素を確認。

完了条件ごとの確認状況は次のとおりである。

1. 合成画像入力・範囲外と別レイヤーの保護・透過と半透明境界の維持: `compose_output_rgba()` で投げ縄範囲外の画素を入力と完全一致させ、完全透明画素 `(0, 0, 0, 0)` と半透明境界（木左端 `A=128`、金属右端 `A=160`）をそのまま維持する。診断と自動テストで `outside_region_changed_pixels == 0`、`transparent_bg_changed_pixels == 0`、`alpha_mismatched_pixels == 0` を確認した。
2. 木と金属を隣り合わせた作例の入れ替え比較と混ざり箇所の記録: 64x64 共通サンプルで木（`x=8..31`、768 画素）と金属（`x=32..55`、768 画素）の指定を入れ替えた。別色条件では木内部 736 画素の平均 L1 RGB 差 33.622、金属内部 736 画素で 33.451、同色（`#8B5A2B`）のプロンプトのみ入れ替えでも木内部 16.685、金属内部 18.620 の明確な領域変化を得た。混ざりが生じる箇所は境界 2 列（`x=31, 32`、`y=16..47`、64 画素）に限定され、フェザー幅 1 px の合成範囲と一致する。実機 A100 / H100 上での SDXL 視覚評価は未実施である。
3. 画風固定での `preview` と `finish` 切り替えとネガティブプロンプト非対応表示: モック CUDA 環境で `preview -> finish -> preview` を実行し、`model_load_count == 1`、`lora_load_count == 1`、`weights_reloaded == False` のまま `LCMScheduler` と `EulerDiscreteScheduler`、および LCM-LoRA の有効・無効が切り替わることを確認した。`--preview-no-cfg` または `guidance_scale <= 1.0` では `GET /capabilities` の `supports_negative_prompt` を `false` にし、応答の `negative_prompt_applied: false` と警告文を返す。
4. 参考画像の選択・変更・解除と文章のみ生成: モック CUDA 環境で「文章のみ → 参考画像 A（InstantStyle `{"up": {"block_0": [0.0, 0.6, 0.0]}}`）→ 参考画像 B → 参考画像 A での OOM 失敗 → 文章のみ」の順に実行した。`finally` 節の `unload_ip_adapter()` が正常時と OOM 時の双方で呼ばれ、最後の文章のみ出力が最初の文章のみ出力と 1 バイトの差もなく一致することを確認した。`--reference-image-mode disabled` での文章のみ運用も確認した。

## 後続作業への引き継ぎと実機確認の再開手順

`#12` と `#13` では、ローカルの `python3 -m server.gpu_server --host 127.0.0.1 --port 18000 --backend stub --wait-ready` へ接続することで、プレビューと仕上げの切り替えや素材マスク付き生成を即時に検証できる。

実機 A100 / H100（Session C）での未確認項目は次のとおりである。

- 実 SDXL + LCM-LoRA + InstantStyle での `preview <-> finish` 切り替え遅延と最大 VRAM の実測
- 木・金属を隣り合わせた 1024x1024 作例での実画像比較と、境界付近の視覚的な混ざり確認
- `#12`・`#13` の画面と接続したプレビューおよび投げ縄確定後の素材位置照合

一時 VM 確保後の再開コマンドを次に示す。

```sh
# 1) A100 / H100 VM で推論サーバーを起動
.venv-gpu/bin/python -m server.gpu_server \
  --host 127.0.0.1 --port 8000 --backend diffusers --dtype bf16 \
  --presets-path experiments/presets/mvp_inference_presets.json

# 2) 手元 Mac で SSH ポート転送後、適合テストと木・金属入れ替え診断を実行
ASSETINK_API_URL=http://127.0.0.1:18000 python3 -B -m unittest tests/api/test_conformance.py -v
python3 -B -m server.inference.swap_diagnostic --base-url http://127.0.0.1:18000
```
