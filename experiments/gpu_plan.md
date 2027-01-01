# GPU Provisioning & Shared Coordination Plan (A100 / H100)

NVIDIA A100 / H100（1 基・2 基）一時 VM の手配・費用見積もり手順と、Issue `#2`・`#7`・`#8`・`#9`・`#11`・`#16`・`#159` の共有スケジュール。`AGENTS.md` と `.agents/skills/manage-gpu-resources/SKILL.md` に準拠する。

## 1. 方針と現在のブロッカー

- **対象 GPU の厳格な限定**: AssetInk の画像生成には **NVIDIA A100 40 GB × 1（`a2-highgpu-1g`）**、**NVIDIA H100 80 GB × 1（`a3-highgpu-1g`）**、または **NVIDIA H100 80 GB × 2（`a3-highgpu-2g`、Issue `#159` の FLUX 3 並列比較向け）** のみを使用する。空きがない場合でも L4 / T4 / V100 などの別 GPU に代替せず、利用可能なゾーンや時間帯を調整する。
- **開発用 VM と推論用 GPU VM の分離**: 開発用 SSH 接続先 `assetink`（CPU のみ）は変更せず、推論用の GCE 一時 VM を別途作成・回収・削除する。
- **Studio 用 A100 の保護**: Mac の Studio が再利用する常設停止型 VM（`assetink-gpu-studio-a100`、`temporary=false`）と保存済みブートディスクは、一時 VM の手配・回収対象から切り離し、H100 2 基対応でも変更しない。`plan_gpu_vm.py` は `--studio-owner` なしの一時 VM に `assetink-gpu-studio-a100` の名前を付けさせない。
- **現在の開発用 VM（`assetink`）で確認したブロッカー**:
  - 実行環境: Ubuntu 24.04（CPU のみ、NVIDIA GPU なし、Python 3.12.3）
  - 現在の `gcloud` 認証アカウント: `761793285222-compute@developer.gserviceaccount.com`
  - 現在の設定プロジェクト: `gcp-samples-ic0`
  - 読み取り確認コマンド `gcloud compute instances list --project=gcp-samples-ic0 --filter='labels.app=assetink'` の実測結果:
    ```text
    WARNING: Some requests did not succeed.
     - Required 'compute.instances.list' permission for 'projects/gcp-samples-ic0'
    ```
  - このため、現在の開発用 VM のデフォルトサービスアカウントからは一時 VM の一覧取得・作成・削除を実行できない。**権限を持つ運用者端末でユーザーアカウントまたは専用サービスアカウントへ切り替えたうえで実行する**必要がある。

## 2. 起動前の前提条件（認証・IAM 権限・割り当て・費用見積もり）

### 2.1 認証とプロジェクト設定

権限のある端末でアカウントと課金先プロジェクトを確認・設定する。

```sh
gcloud auth login
gcloud auth list --filter=status:ACTIVE
gcloud config set project "<PROJECT_ID>"
PROJECT="$(gcloud config get-value project)"
ZONE="asia-northeast1-c"
```

### 2.2 必要な IAM 権限

一時 VM の作成コマンド（`plan_gpu_vm.py` 出力）は GPU VM 自体にサービスアカウントを付けない（`--no-service-account --no-scopes`）ため、起動側アカウントには次の Compute Engine 権限があれば足りる（代表ロール例: `roles/compute.instanceAdmin.v1`）。

- `compute.instances.list` / `compute.instances.get` / `compute.instances.create` / `compute.instances.delete`
- `compute.disks.list` / `compute.disks.create` / `compute.disks.delete`
- `compute.machineTypes.get` / `compute.regions.get`
- `compute.subnetworks.use`（外部 IP を使う場合は `compute.subnetworks.useExternalIp`、外部 IP なし `--no-address` で IAP 経由 SSH を使う場合は `roles/iap.tunnelResourceAccessor`）

### 2.3 重複起動チェックとマシン・クォータ確認

VM を作る前に、必ず既存の `labels.app=assetink` VM が動いていないこと（起動待ちを含む）と、対象ゾーンのマシンタイプ・リージョンの GPU クォータを確認する。

```sh
gcloud compute instances list --project="$PROJECT" --filter='labels.app=assetink'
gcloud compute machine-types describe a2-highgpu-1g --project="$PROJECT" --zone="$ZONE"
# H100 1 基を使う場合:
# gcloud compute machine-types describe a3-highgpu-1g --project="$PROJECT" --zone="$ZONE"
# H100 2 基を使う場合（Issue #159）:
# gcloud compute machine-types describe a3-highgpu-2g --project="$PROJECT" --zone="$ZONE"
gcloud compute regions describe "${ZONE%-*}" --project="$PROJECT" --format='yaml(quotas)'
```

リージョンの一覧に GPU の割り当て上限が出ない場合は、Google Cloud コンソールの「IAM と管理 → 割り当てとシステム上限」で `NVIDIA_A100_GPUS`（または `NVIDIA_H100_GPUS` / Preemptible 枠）の使用量と上限を確認する。H100 2 基の `a3-highgpu-2g` を使う場合は、対象リージョンで Flex-start または Spot 向けの H100 割り当て残数が 2 基以上あることを確認する。

### 2.4 費用見積もりと承認チェックリスト

実際の単価はリージョン・起動方式・契約条件により変動するため、起動前に [Google Cloud Pricing Calculator](https://cloud.google.com/products/calculator) へ以下の条件を入力して見積もりを取り、承認を得てから起動する。

| 入力項目 | A100 推奨構成（基準・比較向け） | H100 1 基構成（VRAM 余裕・高速比較向け） | H100 2 基構成（Issue #159 並列比較向け） |
| --- | --- | --- | --- |
| マシンタイプ | `a2-highgpu-1g`（NVIDIA A100 40 GB × 1） | `a3-highgpu-1g`（NVIDIA H100 80 GB × 1） | `a3-highgpu-2g`（NVIDIA H100 80 GB × 2、52 vCPU、468 GB メモリ、50 Gbps gVNIC） |
| リージョン / ゾーン | `asia-northeast1`（例: `asia-northeast1-c`、Mac/Sidecar 低遅延向け） | `asia-northeast1` または H100 空きゾーン | `asia-northeast1` または `a3-highgpu-2g` 空きゾーン |
| 起動方式 | `standard`（即試用向け）/ `flex-start` / `spot`（再開可能な比較向け） | `flex-start` または `spot`（H100 は `standard` 不可） | `flex-start` または `spot`（`standard` 不可。通常料金へ自動で切り替えない） |
| ブートディスク | `100 GB` `pd-balanced`（自動削除有効） | `100 GB` `pd-balanced`（自動削除有効） | `100 GB`〜`200 GB` `pd-balanced`（自動削除有効。複数モデルを同時に置く場合は `--disk-gb` で増量） |
| 想定稼働時間（`--max-run-duration`） | 1 セッション `90m`〜`120m`（起動・重み取得・計測・結果回収を含む） | 1 セッション `90m`〜`120m`（Flex-start は 10 分〜7 日の範囲） | 1 セッション `90m`〜`120m`（Flex-start は 10 分〜7 日の範囲） |

起動前承認チェックリスト:
- [ ] `labels.app=assetink` の既存 VM が 0 台であることを確認した
- [ ] 必要な GPU 割り当て残数（1 基構成は 1 以上、`a3-highgpu-2g` は 2 以上）を確認した
- [ ] 課金先プロジェクト・リージョン・起動方式・想定稼働時間の見積もり金額を確認・承認した
- [ ] 結果の回収先（手元マシンまたは永続ストレージ）と回収手順を確認した
- [ ] 今回の手配と回収の対象が一時 VM（`temporary=true`）のみで、Studio 用 A100（`assetink-gpu-studio-a100`、`temporary=false`）と保存済みディスクに触れないことを確認した
- [ ] 外部 IP の有無（`--no-address` の要否）と Hugging Face への外向き通信経路を確認した

## 3. `plan_gpu_vm.py` で生成した GCE 一時 VM 作成コマンド

一時 VM の作成コマンドは必ず `.agents/skills/manage-gpu-resources/scripts/plan_gpu_vm.py` で生成し、内容を確認してから実行する。このスクリプトは作成コマンドを標準出力に表示するだけで、VM の起動や Google Cloud への通信は行わない。稼働時間上限（`--max-run-duration`）に達すると VM とブートディスクが自動削除される。

### 3.1 コマンド生成テンプレート

```sh
PROJECT="$(gcloud config get-value project)"
ZONE="asia-northeast1-c"
VM="assetink-gpu-$(date -u +%Y%m%d-%H%M%S)"

# A100 (standard)
python3 .agents/skills/manage-gpu-resources/scripts/plan_gpu_vm.py \
  --project "$PROJECT" --zone "$ZONE" --name "$VM" \
  --gpu a100 --provisioning standard --minutes 90 --disk-gb 100

# H100 1 基 (flex-start; gVNIC と 90 秒待機設定を自動付与)
python3 .agents/skills/manage-gpu-resources/scripts/plan_gpu_vm.py \
  --project "$PROJECT" --zone "$ZONE" --name "$VM" \
  --gpu h100 --provisioning flex-start --minutes 90 --disk-gb 100

# H100 2 基 (flex-start; --gpu h100 --gpu-count 2 と --profile h100-2g は同じ出力)
python3 .agents/skills/manage-gpu-resources/scripts/plan_gpu_vm.py \
  --project "$PROJECT" --zone "$ZONE" --name "$VM" \
  --gpu h100 --gpu-count 2 --provisioning flex-start --minutes 90 --disk-gb 100

# H100 2 基 (spot; 中断後に再開可能な比較向け、通常料金へ自動切替なし)
python3 .agents/skills/manage-gpu-resources/scripts/plan_gpu_vm.py \
  --project "$PROJECT" --zone "$ZONE" --name "$VM" \
  --profile h100-2g --provisioning spot --minutes 90 --disk-gb 100
```

外部 IP を付けない環境では `--no-address` を追加し、サブネット名が `default` 以外なら `--subnet <SUBNET>` を指定する。H100 の 1 基・2 基はいずれも `--provisioning standard` を拒否する。SDXL と FLUX 3 の重みを同じブートディスクに置く場合は `--disk-gb 200` などに増やす。

### 3.2 `plan_gpu_vm.py` の出力例（レビュー用）

以下は `--project gcp-samples-ic0 --zone asia-northeast1-c --minutes 90 --disk-gb 100` で実際に `plan_gpu_vm.py` を実行して得た作成コマンド（実行時は `<PROJECT_ID>` と一意なタイムスタンプ付き VM 名に置き換える）。

#### A100 40 GB（`a2-highgpu-1g` / `standard`）
```sh
gcloud compute instances create assetink-gpu-issue2-a100 --project=gcp-samples-ic0 --zone=asia-northeast1-c --machine-type=a2-highgpu-1g --image-project=ubuntu-os-cloud --image-family=ubuntu-2404-lts-amd64 --boot-disk-type=pd-balanced --boot-disk-size=100GB --boot-disk-auto-delete --no-service-account --no-scopes --maintenance-policy=TERMINATE --no-restart-on-failure --provisioning-model=STANDARD --max-run-duration=90m --instance-termination-action=DELETE --labels=app=assetink,role=diffusion,temporary=true --subnet=default
```

#### A100 40 GB（`a2-highgpu-1g` / `flex-start`）
```sh
gcloud compute instances create assetink-gpu-issue2-a100-flex --project=gcp-samples-ic0 --zone=asia-northeast1-c --machine-type=a2-highgpu-1g --image-project=ubuntu-os-cloud --image-family=ubuntu-2404-lts-amd64 --boot-disk-type=pd-balanced --boot-disk-size=100GB --boot-disk-auto-delete --no-service-account --no-scopes --maintenance-policy=TERMINATE --no-restart-on-failure --provisioning-model=FLEX_START --max-run-duration=90m --instance-termination-action=DELETE --labels=app=assetink,role=diffusion,temporary=true --request-valid-for-duration=90s --reservation-affinity=none --subnet=default
```

#### A100 40 GB（`a2-highgpu-1g` / `spot` — 中断後に再開可能な比較向け、通常料金へ自動切替なし）
```sh
gcloud compute instances create assetink-gpu-issue2-a100-spot --project=gcp-samples-ic0 --zone=asia-northeast1-c --machine-type=a2-highgpu-1g --image-project=ubuntu-os-cloud --image-family=ubuntu-2404-lts-amd64 --boot-disk-type=pd-balanced --boot-disk-size=100GB --boot-disk-auto-delete --no-service-account --no-scopes --maintenance-policy=TERMINATE --no-restart-on-failure --provisioning-model=SPOT --max-run-duration=90m --instance-termination-action=DELETE --labels=app=assetink,role=diffusion,temporary=true --subnet=default
```

#### H100 80 GB（`a3-highgpu-1g` / `flex-start` — gVNIC 指定済み）
```sh
gcloud compute instances create assetink-gpu-issue2-h100-flex --project=gcp-samples-ic0 --zone=asia-northeast1-c --machine-type=a3-highgpu-1g --image-project=ubuntu-os-cloud --image-family=ubuntu-2404-lts-amd64 --boot-disk-type=pd-balanced --boot-disk-size=100GB --boot-disk-auto-delete --no-service-account --no-scopes --maintenance-policy=TERMINATE --no-restart-on-failure --provisioning-model=FLEX_START --max-run-duration=90m --instance-termination-action=DELETE --labels=app=assetink,role=diffusion,temporary=true --request-valid-for-duration=90s --reservation-affinity=none --network-interface=subnet=default,nic-type=GVNIC
```

#### H100 80 GB（`a3-highgpu-1g` / `spot` — gVNIC 指定済み）
```sh
gcloud compute instances create assetink-gpu-issue2-h100-spot --project=gcp-samples-ic0 --zone=asia-northeast1-c --machine-type=a3-highgpu-1g --image-project=ubuntu-os-cloud --image-family=ubuntu-2404-lts-amd64 --boot-disk-type=pd-balanced --boot-disk-size=100GB --boot-disk-auto-delete --no-service-account --no-scopes --maintenance-policy=TERMINATE --no-restart-on-failure --provisioning-model=SPOT --max-run-duration=90m --instance-termination-action=DELETE --labels=app=assetink,role=diffusion,temporary=true --network-interface=subnet=default,nic-type=GVNIC
```

#### H100 80 GB × 2（`a3-highgpu-2g` / `flex-start` — gVNIC 指定済み、Issue `#159` 向け）
```sh
gcloud compute instances create assetink-gpu-issue159-h100-2g-flex --project=gcp-samples-ic0 --zone=asia-northeast1-c --machine-type=a3-highgpu-2g --image-project=ubuntu-os-cloud --image-family=ubuntu-2404-lts-amd64 --boot-disk-type=pd-balanced --boot-disk-size=100GB --boot-disk-auto-delete --no-service-account --no-scopes --maintenance-policy=TERMINATE --no-restart-on-failure --provisioning-model=FLEX_START --max-run-duration=90m --instance-termination-action=DELETE --labels=app=assetink,role=diffusion,temporary=true --request-valid-for-duration=90s --reservation-affinity=none --network-interface=subnet=default,nic-type=GVNIC
```

#### H100 80 GB × 2（`a3-highgpu-2g` / `spot` — gVNIC 指定済み、通常料金へ自動切替なし）
```sh
gcloud compute instances create assetink-gpu-issue159-h100-2g-spot --project=gcp-samples-ic0 --zone=asia-northeast1-c --machine-type=a3-highgpu-2g --image-project=ubuntu-os-cloud --image-family=ubuntu-2404-lts-amd64 --boot-disk-type=pd-balanced --boot-disk-size=100GB --boot-disk-auto-delete --no-service-account --no-scopes --maintenance-policy=TERMINATE --no-restart-on-failure --provisioning-model=SPOT --max-run-duration=90m --instance-termination-action=DELETE --labels=app=assetink,role=diffusion,temporary=true --network-interface=subnet=default,nic-type=GVNIC
```

## 4. Issue 間の GPU 利用調整スケジュール（重複起動防止）

Issue #2 の担当（`@model`）が窓口となり、GPU を使う全 Issue（`#2`、`#7`、`#8`、`#9`、`#11`、`#16`、`#159`）の起動順序と機種統一を管理する。

### 重複起動を防ぐ運用ルール
1. **同時稼働は原則 1 台まで**: `a3-highgpu-2g` も 1 台の VM として扱い、起動前に `gcloud compute instances list --project="$PROJECT" --filter='labels.app=assetink'` を必ず実行して稼働中の担当・VM 名・ゾーン・終了予定時刻を共有する。
2. **比較実験は同一 GPU 機種に統一**: `#2`・`#7`・`#8` の時間・VRAM 比較は、A100（`a2-highgpu-1g`）または H100 1 基（`a3-highgpu-1g`）のどちらかに揃えて実施する。`#159` では、H100 1 基（`a3-highgpu-1g`）での SDXL 対 FLUX 3 比較と、H100 2 基（`a3-highgpu-2g`）での 1 基対 2 基並列比較を順に実施する。
3. **重みダウンロードとセットアップをセッション内で再利用**: 近接した Issue は可能な範囲で 1 セッションにまとめ、結果回収後に即座に削除する。

### 予定セッション計画

| セッション | 対象 Issue | 担当 | 推奨機種 / 時間目安 | 主な作業と成果物回収 |
| --- | --- | --- | --- | --- |
| Session A | `#2` → `#7` | `@model` | A100 `a2-highgpu-1g` / 90〜120 分 | `#2` SDXL img2img 基準スイープ（`strength=0.35, 0.55, 0.75`）、異常系/VRAM 計測。同一 VM で SDXL 重みを再利用し `#7`（文章のみ / IP-Adapter / InstantStyle ± ControlNet）を比較 |
| Session B | `#8` | `@model` | Session A と同機種 / 90〜120 分 | SDXL 通常 vs LCM-LoRA、同一描画履歴での StreamDiffusion 有無、プレビュー↔仕上げ切り替え時間と VRAM ピーク計測 |
| Session C | `#9` → `#11` | `@api`（調整: `@model`） | A100 または H100 / 60〜90 分 | 推論サーバーを `127.0.0.1:8000` で起動し SSH ポート転送（`127.0.0.1:18000`）。`#4` 共通適合テスト実行、`#10` 接続確認、`#11` 素材・生成範囲・画風設定の反映確認 |
| Session D | `#16` | `@verifier`（調整: `@model`, `@api`） | 東京リージョン（`asia-northeast1`）A100 / 60〜90 分 | Mac ブラウザ + iPad Sidecar からのエンドツーエンド検証とプレビュー待ち時間・切り替え遅延の実測 |
| Session E | `#159` | `@model` / `@api` | H100 1 基（`a3-highgpu-1g`）→ H100 2 基（`a3-highgpu-2g`）/ 各 90〜120 分 | 同一 H100 1 基で SDXL と FLUX 3 を比較後、`a3-highgpu-2g`（Flex-start または Spot）1 台で FLUX 3 の 1 基対 2 基並列（プレビュー＋仕上げ同時処理・物体分割）を計測し、成果物を回収後に削除 |

## 5. 接続・ドライバー導入・ポート転送・回収と削除

### 5.1 作成直後の記録と SSH 接続

```sh
gcloud compute instances describe "$VM" --project="$PROJECT" --zone="$ZONE" \
  --format='yaml(id,name,status,labels,guestAccelerators,scheduling,disks[].autoDelete)'
gcloud compute ssh "$VM" --project="$PROJECT" --zone="$ZONE"
```

外部 IP なしの VM に接続する場合は `--zone="$ZONE"` の直後に `--internal-ip` または `--tunnel-through-iap` を付ける。

### 5.2 NVIDIA ドライバー導入（未導入時のみ）

Ubuntu 24.04（カーネル `7.0.0-1022-gcp`）の A100（`a2-highgpu-1g`）実機では、`cuda_installer.pyz --installation-branch=prod` が導入する `nvidia-driver-open`（620 系）で CUDA 初期化時に `nvidia_uvm` が停止する事象を確認した。回避策として Canonical の署名済みパッケージ（580-server 系）を導入する。

```sh
sudo apt-get update
sudo apt-get install -y \
  "linux-modules-nvidia-580-server-$(uname -r)" \
  nvidia-headless-no-dkms-580-server \
  nvidia-utils-580-server
sudo depmod -a
sudo modprobe nvidia nvidia_uvm
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
```

従来の `cuda_installer.pyz` を使う場合は、導入後に `torch.zeros(4, device="cuda")` が完了することを確認する。H100 2 基（`a3-highgpu-2g`）では、あわせて `nvidia-smi` で 2 基が認識されていることと、`python3 -c 'import torch; print(torch.cuda.device_count())'` が `2` を返すことを確認する。

```sh
curl -fsSL https://storage.googleapis.com/compute-gpu-installation-us/installer/latest/cuda_installer.pyz -o cuda_installer.pyz
sudo python3 cuda_installer.pyz install_driver --installation-branch=prod
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
```

### 5.3 推論サーバー接続用 SSH トンネル（`#9` / `#11` / `#16`）

推論プロセスは GPU VM 側のループバック（`127.0.0.1:8000`）で待ち受け、描画クライアント側の端末からポート転送する。

```sh
gcloud compute ssh "$VM" --project="$PROJECT" --zone="$ZONE" -- \
  -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18000:127.0.0.1:8000
```

クライアント接続先は `http://127.0.0.1:18000`。認証情報は起動引数やログに残さない。

### 5.4 結果回収と一時 VM の確実な削除

期限前に `manifest.json`・`summary.md`・出力 PNG を永続ストレージまたは手元へ回収し、読み戻して破損がないことを確認してから削除する。

```sh
# 結果回収の例（手元端末から実行）
gcloud compute scp --recurse --project="$PROJECT" --zone="$ZONE" \
  "$VM:~/AssetInk/experiments/runs/issue2-baseline" ./collected-runs/

# 作成時の記録（id, name, labels, disks）と照合してから今回の一時 VM のみ削除
gcloud compute instances describe "$VM" --project="$PROJECT" --zone="$ZONE" \
  --format='yaml(id,name,labels,disks)'
gcloud compute instances delete "$VM" --project="$PROJECT" --zone="$ZONE"

# 残存 VM と残存ディスクが 0 件であることを確認
gcloud compute instances list --project="$PROJECT" --filter="name=$VM"
gcloud compute disks list --project="$PROJECT" --filter="name=$VM"
```

削除前には作成時の `id`・`name`・`labels.temporary=true`・`disks` を照合し、今回作成した一時 VM だけを削除する。Studio 用 A100（`assetink-gpu-studio-a100`、`temporary=false`）とその保存済みディスク、および共有・常設 VM は明示的な指示なしに停止・削除しない。
