# Issue #1 総括報告: AssetInk MVP の実装完了状況と実機検証の残項目

AssetInk MVP（親 Issue `#1`）に紐づく全 15 件の子 Issue（`#2`〜`#16`）の実装と検証結果をまとめ、現時点で動かせる機能と実機確認後に確定すべき項目を整理した。

全 15 件の子 Issue のコードと自動テスト、および手順書を `main` に統合した。CPU 開発環境で実行できる Python 自動テスト 71 件と Web 静的・HTTP 検査はすべて通過した。一方、実機での確認と GitHub 操作として次の 3 点が未実施である。

- NVIDIA A100 / H100 実機での推論速度・VRAM・画質の計測
- Mac の Chrome・Safari と Sidecar＋Apple Pencil での実機操作
- GitHub 上での各 Issue への結果投稿とクローズ

親 Issue `#1` の完了規則に従い、関連 Issue はすべて開いたまま残す。実機セッションの結果を反映したうえで最終確定するのが妥当である。

1. 描画キャンバス、最大 10 レイヤー、オブジェクトパレット、画像生成 API、常駐 GPU 推論サーバー、接続管理 UI、素材別領域推論、5 秒自動プレビュー、投げ縄手動仕上げ、`.assetink.json` 保存・読込、レイヤー別透過 PNG 書き出し、統合 E2E 検証のすべてを `main` へ統合した。
2. 統合検証（`#16`）で検出した 10 レイヤー同時送信時の約 1 秒遅延（TCP 待ち行列上限不足）と投げ縄ツール表示の不具合を修正し、Python 自動テスト 71 件（API・サーバー 36 件、実験系 34 件、統合 E2E 1 件）が全件通過した。
3. モデル構成は、単一常駐 SDXL UNet 上で LCM-LoRA の有効・無効とスケジューラーを切り替える暫定プリセット（`experiments/presets/mvp_inference_presets.json`）を採用し、推論サーバーと統合した。最終的な画質と速度の確定は A100 / H100 実機での計測待ちである。
4. 本作業全体で起動した GCE 一時 GPU VM は `0` 台、残存 VM・残存ディスクもともに `0` 件であり、追加の GPU 課金は発生していない。

## 子 Issue（`#2`〜`#16`）の統合状況と未確認項目

各子 Issue の `main` 統合コミット、開発環境で確認済みの自動検証、および実機で残る確認項目を下表に示す。各 Issue の詳細記録は `reports/issues/issue-<番号>.md` に保存している。

| Issue | 担当機能 | `main` コミット | 開発環境で確認済み | 実機で未確認の項目 |
| --- | --- | --- | --- | --- |
| `#2` | SDXL img2img 基準 CLI・素材・GPU 手配計画 | `c0dcac6` | 単体テスト 18 件、CPU `--dry-run`、モック CUDA、A100/H100 限定検査 | A100 / H100 実機での基準スイープ・画質・VRAM 計測 |
| `#3` | ブラウザ描画・消しゴム・Undo/Redo・Sidecar 診断 | `29f2ab9` | ブラウザテスト 11 件の静的・HTTP 確認 | Mac Chrome / Safari、Sidecar＋Apple Pencil 実操作 |
| `#4` | 画像生成 API 仕様・PNG コーデック・テスト用サーバー | `59ab738` | 適合テスト・単体テスト計 19 件（修正後 20 件） | 実ブラウザからの CORS・Keep-Alive 実確認 |
| `#5` | 最大 10 レイヤーと描画・確定・仮プレビューの 3 層分離 | `ee19435` | ブラウザテスト 8 件の静的・HTTP 確認 | Mac 実機での多層操作・視覚確認 |
| `#6` | オブジェクトパレット・SV＋Hue 色選択・画素単位素材マスク | `500f0a6` | ブラウザテスト 8 件の静的・HTTP 確認 | Sidecar 拡大描画での境界精度の実確認 |
| `#7` | 画風参考画像の比較 CLI（文章のみ / IP-Adapter / InstantStyle） | `01afb48` | 単体テスト 9 件、CPU 模擬比較・モック CUDA | A100 / H100 実機での被写体混入・画風反映の目視比較 |
| `#8` | プレビューと仕上げの比較 CLI・7 フレーム履歴・暫定プリセット | `86a4102` | 単体テスト 7 件、類似フィルタ数理検証、モック切替検証 | A100 / H100 実機での速度・VRAM・細線欠落・切替時間計測 |
| `#9` | 常駐 GPU 推論サーバー・モジュール化推論エンジン | `1ef2199` | サーバーテスト 7 件（CPU スタブ・モック CUDA キャンセル/OOM） | A100 / H100 実機常駐起動・SSH ポート転送疎通 |
| `#10` | GPU サーバー接続 UI・状態表示・停止・セッション世代隔離 | `4e120dd` | ブラウザテスト 9 件の静的・HTTP 確認 | Mac ブラウザからの実サーバー接続・切断復旧操作 |
| `#11` | 素材別領域推論・`#8` プリセット連動・参考画像分離 | `fef2689` | 推論テスト 6 件、木・金属入れ替え・投げ縄・残留 0 検証 | A100 / H100 実機での素材反映・境界品質の目視確認 |
| `#12` | 5 秒自動プレビュー制御・間引き・単調時計計測ログ | `bd5fefe` | ブラウザテスト 7 件の静的・HTTP 確認 | Mac＋Sidecar 連続描画中の体感応答と計測ログ回収 |
| `#13` | 投げ縄ツール・手動仕上げ・候補比較・1 回 Undo 確定 | `f1d588d`, `9165950` | ブラウザテスト 7 件（ズーム時ツール表示修正含む）の静的・HTTP 確認 | Mac＋Sidecar での投げ縄輪郭一致と確定操作確認 |
| `#14` | `.assetink.json` プロジェクト保存・読込・破損保護 | `8654672` | ブラウザテスト 6 件の静的・HTTP 確認 | Chrome / Safari でのファイル保存・再起動後読込確認 |
| `#15` | レイヤー別透過 PNG 書き出し・再生成確定フロー | `aec1235` | ブラウザテスト 7 件の静的・HTTP 確認 | Mac 100% 表示と Sidecar 拡大表示の PNG 一致・Safari 保存確認 |
| `#16` | 統合 E2E 検証・1/3/10 枚計測・クイックスタート整備 | `fa9dbe9`, `9165950`＋本成果物 | 統合 E2E テスト・全 Python 71 件通過、10 枚遅延修正再計測 | Mac Chrome / Safari＋Sidecar と A100 / H100 の通し実測 |

ブラウザ内テストは `web/tests/` の 9 スイート計 66 件（`127.0.0.1:18000` 起動時のライブ連携 1 件を含めると 67 件）で構成される。開発用 VM にブラウザと Node.js が入っていないため、実ブラウザでの自動テスト実行は行っていない。全 33 本の JS ファイルと 3 本の CSS ファイルの静的整合、および全 38 ルートの HTTP 配信のみを確認済みである。

## 暫定モデル構成と推論方針は単一 UNet 切替を採用した

Issue `#8` と `#11` の成果として、`experiments/presets/mvp_inference_presets.json`（ステータス: `provisional_cpu_dry_run_pending_a100_h100`）に MVP の暫定推論構成をまとめた。実機 A100 / H100 の計測結果が出るまで、この設定を暫定基準として扱う。

| 項目 | プレビュー暫定設定（`modes.preview`） | 仕上げ暫定設定（`modes.finish`） |
| --- | --- | --- |
| ベースモデル | `stabilityai/stable-diffusion-xl-base-1.0`（`bf16`） | 同左（単一常駐 UNet を共有） |
| 追加重み | `latent-consistency/lcm-lora-sdxl`（PEFT 非融合で有効化） | LoRA 無効（`disable_lora()`） |
| スケジューラー | `LCMScheduler` | `EulerDiscreteScheduler` |
| 既定ステップ / 有効ステップ | `6` / `3`（`strength=0.55`） | `30` / `16`（`strength=0.55`） |
| `guidance_scale` / ネガティブプロンプト | `1.5` / 有効（最速代替 `4` ステップ・`1.0` 時は無効と申告） | `7.5` / 有効 |
| 参考画像方式 | 暫定有効（Session B で LCM-LoRA 併用時の画質・VRAM を要確認） | 第一候補: InstantStyle（`up.block_0 = [0.0, 0.8, 0.0]`）、代替: 文章のみ |

切り替え方式は、起動時にベース重みと LCM-LoRA を 1 回だけ読み込み、`disable_lora()`・`enable_lora()` とスケジューラー切替のみで `preview` と `finish` を往復する設計とした。統合 E2E テストでも `weights_reloaded = false`（ベース重み・LoRA ともに読み込み回数 `1`）で往復できることを確認している。

一方、StreamDiffusion 既定の類似画像フィルタ（閾値 `0.98`）は白背景が大半を占める孤立レイヤー描画に適さない。Issue `#8` の解析ではフレーム間のコサイン類似度が `0.995`〜`0.9999` に達し、7 フレーム中 6 フレーム（微小な描き足し 2 件を含む）が省略された。また、上流の StreamDiffusion は SD1.5 / SD-Turbo 向けであり、SDXL＋IP-Adapter＋ControlNet の動作実績が未確認である。そのため MVP では既定無効とし、更新有無の判定には `#5`・`#12` の `edit_revision` を使う方針にした。

## Mac・Sidecar での起動と接続手順を 1 本のガイドにまとめた

初めて使う利用者向けの起動・接続・描画・保存・透過 PNG 書き出し手順は `docs/quickstart.md` に集約した。ビルド工程や追加のフロントエンド依存は不要であり、リポジトリ直下で Python 3 標準ライブラリのみを使って起動できる。

```sh
# 1) 画面サーバー（オフライン描画・保存・直接 PNG 書き出しはこれだけで動作）
python3 -m server.web_server --host 127.0.0.1 --port 4173

# 2) 画像生成サーバー（別端末で用途に応じていずれか 1 つを実行）
python3 -m server.mock_server --host 127.0.0.1 --port 18000
# または CPU スタブ:
# python3 -m server.gpu_server --host 127.0.0.1 --port 18000 --backend stub --wait-ready
# または A100/H100 実機 VM への SSH トンネル:
# gcloud compute ssh "$VM" --project="$PROJECT" --zone="$ZONE" -- \
#   -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18000:127.0.0.1:8000
```

起動後に Mac の Chrome または Safari で `http://127.0.0.1:4173/tests/` を開くと全ブラウザテストを確認でき、`http://127.0.0.1:4173/` から描画画面を利用できる。GPU サーバーの接続先には `http://127.0.0.1:18000` を選ぶ。

## 統合検証の主な結果と GPU リソース状況

Issue `#16` の統合検証（`reports/issues/issue-16.md` および `reports/verification/issue-16-metrics.json`）では、10 レイヤー同時更新時の TCP 待ち行列不足による約 1 秒の遅延を修正した。修正後の 10 枚同時バッチ最大時間は、`gpu_server --backend stub` で `1089.389 ms` から `278.447 ms` へ、`mock_server` で `1076.187 ms` から `117.224 ms` へ改善した。投げ縄ツール有効中のズーム・パンでツールボタン表示が二重に強調される不具合も修正し、回帰テストを加えた。

GPU リソースについては、`AGENTS.md` と `.agents/skills/manage-gpu-resources/SKILL.md` の方針に従い、画像生成の対象機種を NVIDIA A100（`a2-highgpu-1g`）と H100（`a3-highgpu-1g`）の 2 機種に厳格に限定した。コード側でも非対象 GPU（L4 / T4 / V100 など）を拒否する検査を組み込んでいる。開発用 VM（`assetink`）の `gcloud` アカウントには `compute.instances.list` 権限がないため、一時 GPU VM は 1 台も起動しておらず、残存 VM と残存ディスクはともに `0` 件である。

## 次にすべきこと（Issue を開いたまま残す理由と完了までの順序）

親 Issue `#1` の規則では、実機検証とシミュレーションを厳格に区別し、未検証項目がある Issue を閉じないことになっている。加えて、開発用 VM には `gh` CLI と GitHub 書き込みトークンが設定されていない。そのため Issue `#1`〜`#16` はすべて開いたまま維持する。完了までの実行順序は次のとおりである。

1. Mac 実機の Chrome と Safari で `docs/quickstart.md` と `reports/issues/issue-16.md` の確認表を実行し、`http://127.0.0.1:4173/tests/` の全 67 件と Sidecar＋Apple Pencil 操作、`.assetink.json` 保存再開、透過 PNG 画素一致を記録する。
2. Compute Engine 権限のある端末から `experiments/gpu_plan.md` の Sessions A〜D に沿って A100（`a2-highgpu-1g`）または H100（`a3-highgpu-1g`）一時 VM を順に起動し、`#2`・`#7`・`#8`・`#9`・`#11`・`#16` の実測値と作例画像を回収したうえで VM とディスクを削除確認する。
3. 実測結果で `experiments/presets/mvp_inference_presets.json` の暫定ステータスと各 Issue レポートを更新し、問題がなければ GitHub 上で各子 Issue と親 Issue `#1` へ報告を投稿してクローズする。

## データの限界と再現コマンド

本総括で「確認済み」とした検証範囲は、CPU のみ Ubuntu 24.04（Python `3.12.3`）上の次の項目に限られる。

- Python 自動テスト（モック CUDA 単体テストを含む）
- CPU スタブおよびテスト用サーバーでの統合計測
- Web ファイルの静的整合検査と HTTP 配信確認

実機 GPU の推論速度・VRAM ピーク・出力画質と、Mac Chrome / Safari・iPad Sidecar・Apple Pencil の実機動作は含まれない。

リポジトリ直下で次のコマンドを実行すると、全 71 件の Python 自動テストと Issue `#16` の計測 JSON を再現できる。

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -t . -v
PYTHONDONTWRITEBYTECODE=1 python3 -B -m tests.e2e.test_mvp_integration \
  --rounds 3 --replay-size 256 \
  --write-metrics reports/verification/issue-16-metrics.json
```
