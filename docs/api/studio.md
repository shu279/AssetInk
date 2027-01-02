# Mac から専用の A100 を管理する

[画面の起動とボタンの使い方](../quickstart.md#mac-の画面から-a100-を起動する場合有料)を参照してください。ここでは運用と障害時の確認手順を説明します。

## 接続と課金の範囲

- Mac の画面サーバーは `--gpu-project` を指定したときだけ、同じオリジンからの起動・停止操作を受け付けます。ホストは `127.0.0.1` に限定します。プロジェクト、ゾーン、コマンドをブラウザから変更することはできません。Mac の `gcloud` に、請求設定と割り当ての照会、VM の作成・起動・停止・スケジュール変更、SSH 接続に必要な権限を用意します。
- `asia-northeast1-c` に標準の `a2-highgpu-1g` を1台だけ作成します。専用 VM の名前は `assetink-gpu-studio-a100` です。ほかの AssetInk 用 VM が見つかった場合や、保存した ID と所有者ラベルが一致しない場合は起動しません。
- Mac の `~/.local/state/assetink/<project>.json` に VM の ID と所有者の識別子、稼働状況を記録します。Web サーバーの再起動で稼働中の記録を検出すると、対象を照合して停止します。状態ファイルを消してもクラウドの課金は止まりません。
- 停止を確認したら、手動停止（`manual`）、無操作（`idle`）、時間上限（`limit`）のどれに当たるかを `stop_reason` に記録します。プロジェクト一覧と編集画面は同じ停止理由を使います。古い記録に理由がなければ、手動停止とは表示しません。
- 初回は Ubuntu 24.04 にカーネルと一致する署名済みの NVIDIA 580 系モジュールを導入し、再起動します。依存パッケージとモデルは 100 GiB の `pd-balanced` 起動ディスクに保存します。起動時に推論コードを転送し、モデルが読み込まれるまで待ちます。
- [推論サーバー](gpu-server.md) は `127.0.0.1:8000` で動作します。Mac は SSH で `127.0.0.1:18008` に転送し、実機の応答を確認してからキャンバスを接続します。手動接続とモック用のポート `18000` は占有しません。準備スクリプト（`server/studio/prepare.sh`）は Wave 6 の起動オプション（`--preload-ip-adapter background`、`--preview-preset nonlcm_karras_fast`、`--enable-texture-prior`）を指定して起動します。バックグラウンドでの IP-Adapter 重みプリロード（ウォームアップ）中も `/health` はブロックされず（HTTP 200 `status: "ready"`、`ip_adapter_preload_state: "loading"`）、起動遅延なしに即座に通常推論へ接続できます。準備中に描いた内容も含め、プレビューに必要な画像と設定を送信します。
- 「Connect AI」の確認画面には起動からの時間上限と概算額を表示します。料金の目安は [session.py](../../server/studio/session.py) の定数を使い、請求データは取得しません。停止中に表示する時間と金額は前回分です。ディスク料金は別にかかります。

## 停止の確認

Mac と VM の両方で無操作の時間を監視します。VM の `assetink-idle.timer` は起動時に設定します。準備が完了した時点で更新し、その後は入力があった場合だけ更新します。通信が途切れても、VM 側のタイマーと Compute Engine の稼働時間上限は有効です。短い間隔の入力はまとめて通知するため、実際の停止時刻には多少の差があります。

停止の確認が取れないときは、起動に使ったプロジェクトを指定して調べます。

```sh
gcloud compute instances describe assetink-gpu-studio-a100 \
  --project=YOUR_PROJECT_ID --zone=asia-northeast1-c \
  --format='yaml(id,status,labels,scheduling,disks.source,disks.autoDelete)'
```

`RUNNING` なら課金が続いています。Mac の記録と VM の ID、ラベルを照合し、利用中の人がいないことを確認してから「Stop GPU」を押します。画面を使えない場合は Google Cloud コンソールで対象を停止し、`TERMINATED` まで確認します。

## モデルの保管を終了する

ディスクの料金を止めるには、利用者が保管の終了を希望していることを確認してください。必要なログと成果物を退避し、画面サーバーを終了します。対象の ID と起動ディスクの `autoDelete` を確認し、Google Cloud コンソールで専用 VM とその起動ディスクを削除します。モデルと VM 上のログは失われます。VM とディスクの一覧から対象が消えたことを確認した後で、対応する Mac の状態ファイルを別名で保管します。次に「Connect AI」で起動すると新しいディスクを作成します。

[一時 VM の手順](../../experiments/gpu_plan.md)では引き続き自動削除を使います。停止済みの専用 VM とディスクは一時 VM の削除対象に含めません。
