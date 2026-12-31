---
name: manage-gpu-resources
description: AssetInk の画像生成で A100 または H100 の空き・費用を確認するとき、推論サーバーへの接続、一時 VM の作成・監視、結果の回収と解放に使う。見積もりや接続先の確認だけなら VM を起動しない。
---

# 画像生成用の GPU を用意する

## 実行先を選ぶ

- [画像生成](../../../README.md)には NVIDIA A100 または H100 だけを使う。開発用 SSH 接続先 `assetink` は CPU のまま使い、推論サーバーとは分ける。空きがなければゾーンや時間帯を調整する。
- 既存サーバーを利用する場合は、割り当て、実際の GPU、空きメモリを確認する。他の人の処理を終了しない。継続運用に自動削除付きの一時 VM は使わない。
- MVP の手配は [Issue #2](https://github.com/shu279/AssetInk/issues/2) と [GPU の利用計画](../../../experiments/gpu_plan.md) で調整する。起動待ちも含めて原則1台。速度や VRAM を比べるときは、同じ GPU 機種、精度、バッチサイズ、計測区間でそろえる。

## 一時 VM の起動前

権限のある端末で認証アカウントと課金先を確認する。[利用計画](../../../experiments/gpu_plan.md)に沿って `labels.app=assetink` の VM を一覧し、重複や割り当て上限を調べる。照会に失敗したら空きとみなさない。起動、モデル取得、計測、回収までの時間と費用を見積もり、承認済みの範囲で進める。

リポジトリ直下で [plan_gpu_vm.py](scripts/plan_gpu_vm.py) を使う。次は A100 の作成コマンドを表示する例。ゾーン、起動方式、時間、ディスク容量は計画に合わせる。

```sh
PROJECT="$(gcloud config get-value project)"
ZONE=asia-northeast1-c
VM="assetink-gpu-$(date -u +%Y%m%d-%H%M%S)"
python3 .agents/skills/manage-gpu-resources/scripts/plan_gpu_vm.py \
  --project "$PROJECT" --zone "$ZONE" --name "$VM" \
  --gpu a100 --provisioning standard --minutes 90 --disk-gb 100
```

| GPU 1枚 | マシンタイプ | スクリプトの指定 | 起動方式 |
| --- | --- | --- | --- |
| A100 40 GB | `a2-highgpu-1g` | `--gpu a100` | `standard`、`flex-start`、`spot` |
| H100 80 GB | `a3-highgpu-1g` | `--gpu h100` | `flex-start`、`spot` |

- スクリプトはコマンドを表示するだけ。起動前にプロジェクト、ゾーン、マシンタイプ、ラベル、稼働期限、期限時の VM と起動ディスクの自動削除を確認する。作成に失敗したら同名の VM が残っていないか調べてから再試行する。
- サブネットは `--subnet` で指定する。外部 IP を付けないときは `--no-address` を付け、SSH 経路とモデル取得用の外向き通信を確認する。Spot は中断後に再開できる比較に使い、通常料金へ自動で切り替えない。

## 接続と監視

1. プロジェクト、VM 名と ID、ゾーン、ラベル、GPU、終了予定、結果の回収先を[担当 Issue](../manage-github-issues/SKILL.md#作業中の更新)に記録する。認証情報はコード、引数、ログに残さない。
2. [ドライバーの導入手順](../../../experiments/gpu_plan.md)に沿って `nvidia-smi` で機種と空きメモリを確認し、[実験環境](../../../experiments/README.md)で PyTorch が GPU を認識するか確かめる。
3. ブラウザで試すときは[推論サーバーの起動手順](../../../docs/api/gpu-server.md)に従う。GPU 側のループバックで `--backend diffusers` を起動し、Mac から SSH で転送する。`/health` が `ready` になったら `/capabilities` を確認し、画像1枚の往復、停止、再接続を試す。
4. [推論の比較](../plan-and-run-diffusion-experiments/SKILL.md)では進捗、GPU 使用量、残り時間を監視する。長い処理では途中結果と再開位置を定期的に永続ストレージへ退避する。

## 結果を回収して終了する

成否や中断にかかわらず、期限前に `experiments/runs/` の実行記録とログを永続ストレージに移す。許可された画像や再開に必要な設定も含め、転送後に読み戻す。[W&B の同期状況](../track-experiments-in-wandb/SKILL.md#wb-に同期する)を確認し、未同期のデータも回収する。

1. トンネルと自分の推論プロセスを終了する。共有・常設 VM は明示的な指示なしに停止・削除しない。
2. 今回作成した一時 VM のプロジェクト、ゾーン、名前、ID、ラベルを作成時の記録と照合する。回収と他の担当者の利用終了を確認してから[削除手順](../../../experiments/gpu_plan.md)に従う。
3. 残った VM とディスクを調べ、回収漏れや課金の継続があれば対象と期限をすぐに報告する。
