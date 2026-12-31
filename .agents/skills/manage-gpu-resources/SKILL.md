---
name: manage-gpu-resources
description: AssetInk の画像生成に使う GPU を選ぶとき、空きや費用を調べるとき、GCE で一時 VM を作成して推論サーバーに接続し、結果を回収して終了するときに使う。見積もりや接続先の確認だけなら VM は起動しない。
---

# 画像生成用の GPU を用意する

[機能の計画](../../../plan.md) では利用者が GPU サーバーを選べる。まず、作業が既存サーバーへの接続、一時的な比較実験、継続運用のどれかを確認する。開発用の SSH 接続先 `assetink` はそのまま使う。

## 実行先を選ぶ

- 手元や既存の GPU で試せる場合は、利用できるデバイス、空きメモリ、実行環境を確認する。共有サーバーでは割り当てを守り、ほかの人の処理を終了しない。
- [README](../../../README.md) の「A100・VRAM 24GB」は GCE では別の条件になる。24 GB の機器で動くかを試すなら L4 1 枚（`g2-standard-8`）、A100 で測るなら 40 GB 1 枚（`a2-highgpu-1g`）が候補。どちらを使うかは検証の目的と予算で決める。[GPU の仕様](https://docs.cloud.google.com/compute/docs/gpus)
- [モデルの候補](../../../model.md) から、解像度、精度、同時に読み込む重みを確認する。プレビューと仕上げを切り替える瞬間も VRAM を測る。モデルを常駐させた状態での遅延と、読み込みを含む初回の遅延を分ける。
- 描画中の対話や遅延の測定には、利用者に近いゾーンの通常 VM が候補。中断後に再開できる一括比較には Spot も使える。中断時に通常料金へ自動で切り替えない。

## 一時 VM の起動前

権限のある端末でアカウントと課金先を確認する。以下はリポジトリ直下で実行する例。ゾーン、機種、サブネット、時間、ディスク容量は作業に合わせる。起動とモデル取得、計測、結果の転送にかかる時間を見込む。

```sh
gcloud auth list --filter=status:ACTIVE
PROJECT="$(gcloud config get-value project)"
ZONE=asia-northeast1-a
VM="assetink-gpu-$(date -u +%Y%m%d-%H%M%S)"
gcloud compute instances list --project="$PROJECT" --filter='labels.app=assetink'
gcloud compute machine-types describe g2-standard-8 --project="$PROJECT" --zone="$ZONE"
gcloud compute regions describe "${ZONE%-*}" --project="$PROJECT" --format='yaml(quotas)'
python3 .agents/skills/manage-gpu-resources/scripts/plan_gpu_vm.py \
  --project "$PROJECT" --zone "$ZONE" --name "$VM" \
  --gpu l4 --provisioning standard --minutes 90 --disk-gb 100
```

A100 では機種の照会に `a2-highgpu-1g`、コマンド生成に `--gpu a100` を使う。起動中の VM も数え、該当する GPU の割り当て上限と使用量、[料金](https://cloud.google.com/products/calculator)を確認する。一覧に機種があっても、その時点で確保できるとは限らない。

[スクリプト](scripts/plan_gpu_vm.py) は作成コマンドを表示するだけ。標準の Ubuntu 24.04 に GPU を 1 枚付け、サービスアカウントを割り当てずに起動する構成を出す。サブネットは `--subnet` で指定できる。外部 IP を使わない環境では `--no-address` を付ける。SSH の経路と、パッケージや重みの取得に必要な外向き通信を先に確かめる。

一時 VM の起動を依頼された範囲で、表示されたコマンドを確認して実行する。[実行時間の上限](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime) に達すると、VM と起動ディスクが自動で削除される。継続運用にはこの一時 VM 用の設定を使わず、データの保存場所、稼働時間、停止方法を決める。作成に失敗したときは、同じ名前の VM が残っていないか調べてから再試行する。

## GPU と接続を確認する

作成直後に VM の ID、ゾーン、ラベル、終了予定を控える。SSH は接続権限のある端末から行う。外部 IP がない場合は、以下の接続とポート転送の両方で `gcloud compute ssh` に接続経路を指定する。内部 IP に直接届く端末では `--internal-ip`、IAP 経由なら `--tunnel-through-iap` を `--zone="$ZONE"` の直後に加える。

```sh
gcloud compute instances describe "$VM" --project="$PROJECT" --zone="$ZONE" \
  --format='yaml(id,name,status,labels,guestAccelerators,scheduling,disks[].autoDelete)'
gcloud compute ssh "$VM" --project="$PROJECT" --zone="$ZONE"
```

推論用 VM で `nvidia-smi` を確認する。新しい Ubuntu にドライバーがなければ [Google の手順](https://docs.cloud.google.com/compute/docs/gpus/install-drivers-gpu) に沿って導入する。インストール中に再起動した場合は再接続し、同じコマンドで続ける。

```sh
curl -fsSL https://storage.googleapis.com/compute-gpu-installation-us/installer/latest/cuda_installer.pyz -o cuda_installer.pyz
sudo python3 cuda_installer.pyz install_driver --installation-branch=prod
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
```

推論コードの版に合う Python 環境を作る。PyTorch を使う場合は、その環境で次のコマンドを実行する。GPU を認識したら、実際に使うモデルで小さな入力を 1 枚生成してから計測する。

```sh
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

推論プロセスは GPU 側のループバックで待ち受け、描画クライアントが動く端末から SSH で転送する。次は推論 API を 8000 番で起動した場合の例。実装のポートに合わせ、手元で空いている番号を使う。

```sh
gcloud compute ssh "$VM" --project="$PROJECT" --zone="$ZONE" -- \
  -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18000:127.0.0.1:8000
```

クライアントの接続先はこの例では `http://127.0.0.1:18000`。実際の API で画像 1 枚の往復、停止、再接続を確かめる。認証情報を起動引数やログに残さない。

## 結果を回収して終了する

[推論の比較手順](../plan-and-run-diffusion-experiments/SKILL.md) に沿って、入力条件、出力画像、計測値、再開に必要な設定を期限前に永続ストレージへ移す。転送後に読み戻す。失敗や中断も記録する。

トンネルと自分が起動した推論プロセスを終了する。今回作った一時 VM に限り、作成時のプロジェクト、ゾーン、名前、ID、ラベルを再照合する。回収済みなら期限を待たずに解放し、残った VM とディスクを確認する。

```sh
gcloud compute instances describe "$VM" --project="$PROJECT" --zone="$ZONE" --format='yaml(id,name,labels,disks)'
# 上記を作成時の記録と照合してから、今回の一時 VM だけを削除する。
gcloud compute instances delete "$VM" --project="$PROJECT" --zone="$ZONE"
gcloud compute instances list --project="$PROJECT" --filter="name=$VM"
gcloud compute disks list --project="$PROJECT" --filter="name=$VM"
```

共有・常設 VM は明示的な指示なしに停止・削除しない。回収漏れや課金の継続があれば、対象と期限を伝える。
