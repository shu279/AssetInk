# Issue #2 進捗報告: SDXL の再現実行環境と A100 / H100 手配計画

Issue #2 で SDXL の画像変換（img2img）を比較の基準にするため、再現実行用の CLI と基準スケッチを作成した。あわせて NVIDIA A100 と H100 の一時 VM 手配計画をまとめた。

CPU 上の模擬実行と単体テスト 18 件はすべて成功した。一方、現在の開発用 VM には NVIDIA GPU も Compute Engine の一覧取得権限もない。そのため A100 または H100 実機での推論と計測は未完了であり、Issue #2 は開いたまま残す。

1. 再現実行 CLI（`experiments/sdxl_baseline.py`）と 1024×1024 透過 PNG の基準スケッチを用意し、単体テスト 18 件をすべて確認した。
2. NVIDIA A100（`a2-highgpu-1g`）と H100（`a3-highgpu-1g`）の作成コマンドを `plan_gpu_vm.py` で生成し、#2・#7・#8・#9・#11・#16 間の利用調整を `experiments/gpu_plan.md` にまとめた。
3. 実機確認は、権限を持つ端末で費用見積もりと承認を終えてから一時 VM を起動し、同じコマンドで再開する必要がある。

## CPU での模擬検証で確認できた範囲

追加パッケージを持たない Python 3.12 環境で、入力検証と寸法維持の動作を確認した。異常系の診断と計測記録の形式も単体テストで検証した。`--dry-run` モードでは実行結果の JSON マニフェストへ `execution_mode: "dry_run"` と `real_gpu_verified: false` を明記し、実機計測と混同しない設計とした。

基準スケッチには、Issue #1 の題材に沿った「木の柄と金属の飾り」をプログラムで描いた 1024×1024 の透過 RGBA PNG（`experiments/assets/baseline_sketch_wooden_handle_metal_ornament.png`）を用意した。SHA-256 は `b53498313c9d5f460955e5971697856294b5b14dfb2e23b3080f741f6a796dad` である。外部の著作物や未公開の作例は含まず、`experiments/generate_test_assets.py` で同一ハッシュの画像を再生成できる。モデルの重みや実行出力は `experiments/.gitignore` で除外した。

| 確認項目 | 確認方法 | 結果 |
| --- | --- | --- |
| 入力と同じ寸法での保存 | 1024×1024、128×96、8 の倍数でない 130×110 の各 PNG で検証 | 8 の倍数でない入力もパディング後に切り戻し、元寸法と完全一致した |
| 透過チャンネルの保持 | `--alpha-mode preserve` で straight alpha の入出力を比較 | 透過チャンネルがビット単位で一致し、完全透過画素は `(0, 0, 0, 0)` に揃えた |
| `strength` スイープと再現性 | `0.35`、`0.55`、`0.75` を同一シード `42` で 2 回実行 | 条件ごとに異なる PNG を出力し、同一条件の再実行で SHA-256 が一致した |
| 計測構造の分離 | マニフェスト JSON とモック CUDA バックエンドで検証 | 初回読み込み、初回推論、ウォーム推論の中央値と 95 パーセンタイルを分離記録した |
| GPU 制限と異常系終了コード | 欠損・破損 PNG、寸法超過、L4 などの非対象 GPU、模擬およびモック OOM を実行 | 終了コード 2〜6 で異常終了し、原因と対処を JSON へ記録した |

注記: 表にある模擬実行の時間と画像は CPU スタブによるものである。SDXL の実際の画質や推論時間、VRAM（GPU メモリ）の実使用量を示すものではない。

## A100 / H100 実機で未確認の項目と権限上の制約

開発用 VM の `assetink`（Ubuntu 24.04、Python 3.12.3）には NVIDIA GPU がない。現在の `gcloud` 認証アカウント `761793285222-compute@developer.gserviceaccount.com` でプロジェクト `gcp-samples-ic0` の VM 一覧取得を試したところ、`Required 'compute.instances.list' permission for 'projects/gcp-samples-ic0'` となった。したがって、この VM から直接 GCE の一時 VM を作成・削除できない。

Issue #2 の完了条件に対する現在の達成状況は次のとおりである。

| Issue #2 の完了条件 | CPU 模擬確認 | A100 / H100 実機確認 |
| --- | --- | --- |
| 依存関係の手順化と元寸法での出力保存 | `requirements-gpu.txt`、`README.md`、CLI の寸法検証を完了 | 実機での環境構築と SDXL 出力の保存が未実施 |
| 同一コマンドでの再実行と条件・出力の対応付け | マニフェスト JSON と再実行コマンド出力を完了 | 実機でのモデル確定版ハッシュと生成結果の対応付けが未実施 |
| 初回読み込みと読み込み後推論の分離計測、GPU 型と VRAM ピーク記録 | `torch.cuda.Event` と `max_memory_allocated` の実装とモック検証を完了 | A100 または H100 実機での処理時間と VRAM ピーク実測が未実施 |
| 読込不可やメモリ不足の原因提示、重みと未公開作例の Git 除外 | 異常系診断、終了コード、`experiments/.gitignore` を完了 | 実機での CUDA OOM 再現と目視品質確認（線と色の残り方）が未実施 |

## GPU 手配と重複起動を防ぐ利用計画

AssetInk の方針に従い、画像生成に使う機種は NVIDIA A100 40 GB（`a2-highgpu-1g`）または NVIDIA H100 80 GB（`a3-highgpu-1g`）に限定する。`sdxl_baseline.py` 側でも CUDA デバイス名を検査し、A100 と H100 以外の GPU では終了コード 5 で停止する。

`plan_gpu_vm.py` を使い、A100 向け 3 方式（`standard`・`flex-start`・`spot`）と H100 向け gVNIC 付き 2 方式（`flex-start`・`spot`）の作成コマンドを生成した。必要な IAM 権限、Google Cloud Pricing Calculator の見積もり項目、および削除手順とあわせて `experiments/gpu_plan.md` に記録した。

一時 VM の重複起動を防ぐため、起動前に必ず `labels.app=assetink` の既存 VM が 0 台であることを確認する。対象 Issue 間の利用は次の 4 セッションに分けて共用する計画とした。

- Session A（#2 → #7、担当 `@model`）: A100 で #2 の基準スイープを計測し、同じ VM と SDXL 重みを使って #7 の画風比較を進める。
- Session B（#8、担当 `@model`）: Session A と同じ GPU 機種を使い、LCM-LoRA と StreamDiffusion の有無、およびプレビューと仕上げの切り替え時間を測る。
- Session C（#9 → #11、担当 `@api`）: 推論サーバーをループバックで起動し、SSH ポート転送越しに共通適合テストと素材・範囲指定の反映を確認する。
- Session D（#16、担当 `@verifier`）: 東京リージョン（`asia-northeast1`）の GPU VM へ接続し、Mac ブラウザと Sidecar から透過 PNG 書き出しまでの実測を行う。

## 次にすべきこと

### 実機確認を再開する手順

権限を持つ運用者端末で課金対象のプロジェクトと費用見積もりを確認・承認したうえで、次の順に実行する。

1. `experiments/gpu_plan.md` の手順で既存 VM が 0 台であることを確認し、`plan_gpu_vm.py` で生成した A100（`a2-highgpu-1g`）または H100（`a3-highgpu-1g`）の一時 VM を起動する。
2. GPU VM へ SSH 接続して `nvidia-smi` を確認し、未導入なら NVIDIA ドライバーを入れる。その後 `experiments/README.md` に従い `.venv-gpu`、PyTorch（CUDA 12.4）、`experiments/requirements-gpu.txt` を導入する。
3. 次の基準コマンドを実行し、`manifest.json`・`summary.md`・生成 PNG 3 枚を手元または永続ストレージへ回収したうえで、一時 VM を削除する。

```sh
.venv-gpu/bin/python experiments/sdxl_baseline.py \
  --backend diffusers \
  --device cuda \
  --dtype bf16 \
  --input experiments/assets/baseline_sketch_wooden_handle_metal_ornament.png \
  --output-dir experiments/runs/issue2-baseline \
  --strengths 0.35 0.55 0.75 \
  --seed 42 \
  --num-inference-steps 30 \
  --guidance-scale 7.5 \
  --scheduler euler \
  --repeats 3
```

### #7 と #9 への引き継ぎ

- 基準スケッチ: `experiments/assets/baseline_sketch_wooden_handle_metal_ornament.png`（1024×1024 の 8-bit RGBA straight alpha、メタデータは同名 `.json`）
- 基準設定: モデル `stabilityai/stable-diffusion-xl-base-1.0`、精度 `bf16`、スケジューラー `euler`、ステップ数 `30`、CFG（プロンプト誘導の強さ）`7.5`、乱数シード `42`、`strength` `0.35` / `0.55` / `0.75`
- #9 向け透過保持コマンド: 上記コマンドに `--alpha-mode preserve --strengths 0.55 --repeats 1` を指定して単発動作確認を行う。

## 検証の限界と方法

本報告で確認した動作は、CPU 上の `--dry-run` スタブとモック CUDA モジュールによる単体テストに限られる。SDXL の読み込み時間や推論の遅延、VRAM の実使用量は実機で測るまで分からない。`strength` を変えたときの線と色の残り方も、A100 または H100 で出力画像を並べて確認する必要がある。

単体テストは次のコマンドで再実行できる。Python 3.12 の標準ライブラリのみで 18 件すべて成功することを確認した。

```sh
python3 -m unittest discover -s tests/experiments -v
```
