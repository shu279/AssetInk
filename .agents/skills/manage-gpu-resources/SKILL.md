---
name: manage-gpu-resources
description: GPU の空き・費用の確認、利用、一時 VM の起動・監視・回収に使う。
---

# GPU の利用

空きや費用の照会だけでは起動しない。承認された予算と割り当てを守り、認証情報をイメージ、引数、ログに残さない。他人の処理は止めず、共有・常設 VM は明示的な指示なしに停止・削除しない。

## AssetInk の実行先

- 開発用の `assetink` は CPU のまま使う。推論は A100 または H100 のみ。継続運用に自動削除付きの VM は使わない。
- [Issue #2](https://github.com/shu279/AssetInk/issues/2) と [GPU 利用計画](../../../experiments/gpu_plan.md)で調整し、起動待ちを含め原則1台。課金先、割り当て、`labels.app=assetink` の既存 VM を確認する。照会失敗時は空きとみなさない。
- [plan_gpu_vm.py](scripts/plan_gpu_vm.py) は作成コマンドを表示するだけ。期限と VM・起動ディスクの自動削除を確認する。H100 は Flex-start か Spot。Spot は再開可能な処理に限り、通常料金へ自動で切り替えない。
- Mac の [Studio](../../../docs/api/studio.md) で利用者がモデルの保管を選んだ場合は、専用の A100 を停止し、再利用する。対象は `temporary=false` の `assetink-gpu-studio-a100` だけ。起動前に時間上限と停止後の保管料を示し、終了時は `TERMINATED` と残ったディスクを確認する。一時 VM の回収時にこのディスクを削除しない。

## 実行と終了

- プロジェクト、ゾーン、VM 名・ID、ラベル、GPU、期限、回収先を担当 Issue に残す。`nvidia-smi` と [PyTorch](../../../experiments/README.md) で実機を確認する。
- [推論サーバー](../../../docs/api/gpu-server.md)は GPU 側のループバックで `--backend diffusers` を起動し、Mac から SSH 転送する。
- GPU 使用量と期限を監視する。失敗・中断時も期限前に[実験記録](../plan-and-run-experiments/references/project.md)とログを退避し、読み戻す。
- 全員の利用終了と回収を確認し、自分の推論処理と SSH 転送を止める。作成時の ID・ラベルと照合し、今回作成した一時 VM だけを削除する。残った VM・ディスクと課金を確認し、回収漏れや課金の継続はすぐ報告する。
