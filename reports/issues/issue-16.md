# Issue #16 検証報告: AssetInk MVP の統合動作と待ち時間計測

AssetInk MVP の統合動作とプレビューの待ち時間を確認するため、Issue `#2`〜`#15` を統合した `main`（コミット `9165950`）でエンドツーエンド検証を実施した。あわせて Mac 実機と NVIDIA A100 / H100 実機で残る確認項目を整理した。

CPU のみの開発環境で動かせる静的検査、HTTP 配信検査、および Python 自動テスト 71 件はすべて通過した。検証中に見つけた 10 レイヤー同時送信時の約 1 秒遅延と、投げ縄ツール有効時の表示不具合も修正して再計測を終えた。一方、NVIDIA A100 / H100 実機での推論計測と、Mac の Chrome・Safari および Sidecar＋Apple Pencil の操作確認は未完了である。そのため Issue `#16` は開いたまま残し、実機セッションの結果を反映してから閉じるのが妥当である。

1. 統合テストと単体テスト全 71 件（API・サーバー 36 件、実験系 34 件、統合 E2E 1 件）が通過し、`web/` 配下の全 38 ルートの配信とブラウザテスト 66 件（ライブ連携含め 67 件）のモジュール整合を確認した。
2. 10 レイヤー同時送信で起きていた最大 `1089.389 ms` の遅延は、各 HTTP サーバーの TCP 接続待ち行列上限（`request_queue_size`）を `5` から `64` へ引き上げて解消した。修正後の 10 枚同時バッチ時間は、スタブ推論サーバーで最大 `278.447 ms`、テスト用サーバーで最大 `117.224 ms` となった。
3. 7 フレーム描画履歴の再生（微小な描き足し 2 件の欠落 0 件）、単一 UNet での `preview -> finish -> preview` 往復（重み再読み込みなし）、木の柄と金属飾りの素材入れ替え、投げ縄範囲外と透過アルファの保持（変化 0 画素）、参考画像の残留なし、停止・逆順応答・OOM・切断からの復旧、保存と透過 PNG 書き出しの全画素一致を確認した。
4. 開発用 VM には NVIDIA GPU も Mac / Sidecar 環境も存在せず、一時 GPU VM は 0 台起動・0 台残存である。実機 GPU の推論時間・VRAM ピーク・画質と、Mac 実機ブラウザ＋Sidecar の操作感・実測時間は未確認項目として切り分けている。

## 統合検証で見つけた 2 件の不具合を修正し、10 レイヤー同時送信の 1 秒遅延を解消した

修正前のコミット `aec1235` で上限 10 レイヤーの同時更新を 3 ラウンド実行したところ、テスト用サーバーとスタブ推論サーバーの双方で約 1,000 ms の突発遅延が発生した。原因を調べると、`AssetInkMockServer`（`server/mock_server.py`）、`AssetInkGpuServer`（`server/gpu_server.py`）、および `server/web_server.py` が Python 標準 `ThreadingHTTPServer` の既定値 `request_queue_size = 5` をそのまま引き継いでいた。10 本の接続要求が同時に届くと Linux カーネルが 6 本目以降の TCP SYN パケットを破棄し、クライアント側で約 1 秒の再送待ちが生じていた。

3 つのサーバーすべてに `request_queue_size = 64` を設定し（コミット `fa9dbe9`）、単体テスト（`tests/api/test_conformance.py`）に `request_queue_size >= 32` の検査を追加した。修正後のコミット `9165950` で同じ 10 レイヤー同時送信を 3 ラウンド再計測したところ、約 1 秒の遅延は一度も起きなくなった。

注記: 下表は CPU のみ Ubuntu 24.04 環境で動かした模擬サーバーと CPU スタブ推論の計測値である。クライアント側 `time.monotonic()` で送信開始から応答受信までを測っており、5,000 ms の自動更新待ち時間は含まない。A100 / H100 実機での推論時間やブラウザ描画時間ではない。各条件 3 ラウンド（計 30 リクエスト）のため、バッチ全体の 3 回の個別値も併記する。

| 対象サーバー（10 枚同時・`preview`・3 ラウンド） | 指標 | 修正前（`aec1235`, backlog=5） | 修正後（`9165950`, backlog=64） |
| --- | --- | --- | --- |
| `mock_server` | バッチ全体 中央値 / p95 | `129.608 ms` / `981.529 ms` | `114.807 ms` / `116.982 ms` |
| `mock_server` | バッチ全体 3 回の個別値 | `125.474`, `129.608`, `1076.187 ms` | `117.224`, `111.469`, `114.807 ms` |
| `mock_server` | クライアント個別 中央値 / p95 / 最大 | `65.608` / `89.594` / `1054.829 ms` | `70.763` / `93.076` / `97.420 ms` |
| `gpu_server --backend stub` | バッチ全体 中央値 / p95 | `1041.873 ms` / `1084.637 ms` | `274.064 ms` / `278.009 ms` |
| `gpu_server --backend stub` | バッチ全体 3 回の個別値 | `285.352`, `1041.873`, `1089.389 ms` | `265.949`, `278.447`, `274.064 ms` |
| `gpu_server --backend stub` | クライアント個別 中央値 / p95 / 最大 | `183.211` / `684.653` / `1053.223 ms` | `168.969` / `226.798` / `247.993 ms` |

もう 1 件の不具合は、投げ縄ツール（`#tool-lasso`）の選択表示に関するものだった。投げ縄が有効な状態でズームやパンを操作すると、`CanvasEngine` の `state` イベントを受けた `web/src/app.js` の `updateUI` が元のブラシボタンへ `.is-active` を付け直し、2 つのボタンが同時に選択状態に見えていた。`web/src/editor/lassoTool.js` の `mountLassoToolButton` で `state` イベントを購読して投げ縄ボタンの排他選択を維持するよう修正し（コミット `9165950`）、`web/tests/manualFinish.test.js` にズーム・パン後の回帰確認を追加した。

## 1 枚・3 枚・10 枚の待ち時間は直列キューの増加傾向を示した

修正後のコミット `9165950` で、`mock_server`（`preview`）と `gpu_server --backend stub`（`preview` および `finish`）に対し、初回読み込み直後の 1 件とウォームアップ後の 1 枚・3 枚・10 枚同時送信を分けて計測した。入力は共通フィクスチャ `fixtures/api/request_whole_no_ref.json` を使い、サーバー側の内訳（`queue_ms`、`preprocess_ms`、`gpu_ms`、`encode_ms`、`total_ms`）は `request_id` で対応付けた。異なるプロセスの時計どうしを引き算してはいない。全条件で適用成功率は 100%、失敗・キャンセル・古い応答の破棄はいずれも `0` 件だった。

注記: ここに示す数値も CPU 上のスタブ・模擬応答であり、A100 / H100 実機での画像生成速度を示すものではない。1 枚条件は 3 件の少数試行のため、中央値とあわせて個別 3 値を表の下に記す。

### 初回読み込み直後の 1 件（モデル常駐完了後の最初のリクエスト）

| サーバー・モード | `request_id` | クライアント往復 | サーバー `queue` | サーバー `preprocess` | サーバー `gpu` | サーバー `encode` | サーバー `total` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `mock_server` (`preview`) | `i16-mock_server-preview-cold-first` | `10.115 ms` | `0.027 ms` | `3.521 ms` | `4.658 ms` | `0.462 ms` | `8.677 ms` |
| `gpu_server stub` (`preview`) | `i16-gpu_server_stub-preview-cold-first` | `27.707 ms` | `0.185 ms` | `3.873 ms` | `17.908 ms` | `0.359 ms` | `25.081 ms` |
| `gpu_server stub` (`finish`) | `i16-gpu_server_stub-finish-cold-first` | `24.401 ms` | `0.114 ms` | `3.514 ms` | `16.357 ms` | `0.349 ms` | `22.697 ms` |

### ウォームアップ後の 1 枚・3 枚・10 枚同時送信（各 3 ラウンド）

| サーバー・モード | レイヤー数（件数） | クライアント中央値 / p95 | バッチ全体中央値 / 最大 | サーバー `queue` 中央値 / p95 | サーバー `gpu` 中央値 | サーバー `total` 中央値 | 失敗 / 破棄 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `mock_server` (`preview`) | 1 枚（3 件） | `9.993` / `10.143 ms` | `10.706` / `10.897 ms` | `0.020` / `0.022 ms` | `4.268 ms` | `8.058 ms` | `0` / `0` |
| `mock_server` (`preview`) | 3 枚（9 件） | `22.696` / `33.196 ms` | `34.012` / `35.108 ms` | `0.019` / `0.024 ms` | `4.839 ms` | `15.976 ms` | `0` / `0` |
| `mock_server` (`preview`) | 10 枚（30 件） | `70.763` / `93.076 ms` | `114.807` / `117.224 ms` | `0.019` / `0.024 ms` | `6.346 ms` | `18.636 ms` | `0` / `0` |
| `gpu_server stub` (`preview`) | 1 枚（3 件） | `24.156` / `25.387 ms` | `24.860` / `26.328 ms` | `0.169` / `0.418 ms` | `15.801 ms` | `22.243 ms` | `0` / `0` |
| `gpu_server stub` (`preview`) | 3 枚（9 件） | `71.466` / `75.498 ms` | `77.597` / `78.643 ms` | `19.491` / `27.253 ms` | `18.723 ms` | `50.997 ms` | `0` / `0` |
| `gpu_server stub` (`preview`) | 10 枚（30 件） | `168.969` / `226.798 ms` | `274.064` / `278.447 ms` | `50.965` / `127.150 ms` | `20.030 ms` | `85.619 ms` | `0` / `0` |
| `gpu_server stub` (`finish`) | 1 枚（3 件） | `25.128` / `25.250 ms` | `26.138` / `26.521 ms` | `0.121` / `0.228 ms` | `17.000 ms` | `22.808 ms` | `0` / `0` |
| `gpu_server stub` (`finish`) | 3 枚（9 件） | `75.147` / `77.650 ms` | `78.146` / `79.313 ms` | `7.634` / `24.762 ms` | `18.891 ms` | `34.635 ms` | `0` / `0` |
| `gpu_server stub` (`finish`) | 10 枚（30 件） | `178.537` / `243.627 ms` | `267.612` / `269.699 ms` | `35.201` / `117.825 ms` | `18.915 ms` | `75.376 ms` | `0` / `0` |

1 枚条件のクライアント往復 3 件の個別値は、`mock_server`（`preview`）が `9.665`, `10.160`, `9.993 ms`、`gpu_server stub`（`preview`）が `25.524`, `23.989`, `24.156 ms`、`gpu_server stub`（`finish`）が `24.870`, `25.128`, `25.264 ms` であった。

考察として、`gpu_server` は 1 台の GPU を直列キューで共有する構造である。TCP 待ち行列の詰まりを解消した後も、10 枚同時送信時の `queue_ms` 中央値は 1 枚の `0.169 ms` から `50.965 ms`（p95 `127.150 ms`）まで増加した。実機の A100 / H100 では 1 枚あたりの推論自体が数百ミリ秒から数秒かかる見込みであり、10 枚すべてを同時に送ると待ち行列がさらに伸びると考えられる。したがって、Issue `#12` で実装した変更レイヤーのみの送信、自動更新オンの個別切替、および 5 秒超過時の最新編集への間引きが実運用での応答維持に必要になる。

## 描画履歴再生、モード切替、素材・投げ縄、異常系、保存と書き出しが仕様どおりに動作した

レイヤー数の計測に加えて、Issue `#8` の 7 フレーム描画履歴（`experiments/assets/stroke_history_wood_metal.json`）を `256×256` で `gpu_server --backend stub` へ連続送信し、続けて `preview -> finish -> preview` の往復切替と素材・異常系・保存契約を検証した。7 フレームは連続した描画履歴であり、独立した 7 作例としては数えない。

7 フレームの再生では、微小な描き足しを含むフレーム 6 とフレーム 7 を含め全 7 件が省略されずに処理された。クライアント往復時間の中央値は `87.040 ms`（p95 `87.737 ms`、個別 7 値は `87.557`, `85.874`, `85.032`, `87.814`, `87.114`, `87.040`, `85.956 ms`）、サーバー `gpu_ms` の中央値は `49.136 ms`（p95 `51.021 ms`）であった。続く `preview -> finish -> preview` の 3 連続切替では、スケジューラーが `lcm -> euler -> lcm`、LoRA 有効状態が `true -> false -> true` へ切り替わり、3 回とも `weights_reloaded = false`・`model_load_count = 1`・`lora_load_count = 1`・切替処理 `0.001 ms` で往復した。クライアント往復時間は `87.715 ms`、`90.458 ms`、`89.981 ms` であった。

その他の統合検証項目もすべて合格した。結果を一覧にまとめる。

| 検証領域 | 確認した内容 | 実測結果 |
| --- | --- | --- |
| 素材マスク入れ替え（`#11`） | 隣接する木の柄と金属飾りを色別条件および同色テキストのみ条件で入れ替え | 色別の平均 L1 RGB 差は素材 0 が `33.622`、素材 1 が `33.451`、境界が `12.469`。同色条件は `16.685` / `18.620` / `5.000`。透過背景とアルファ不一致はともに `0` 画素 |
| 投げ縄部分生成（`#11`・`#13`） | 金属側のみを囲む二値マスク（`region_mask_png_base64`）を送信 | 範囲外の変化 `0` 画素、透明背景の変化 `0` 画素、アルファ不一致 `0` 画素、マスク内の平均 L1 RGB 差 `62.272` |
| 参考画像の分離（`#11`） | 参考画像の選択→変更→解除を連続実行し、解除後に前画像の影響がないか照合 | 解除後出力と未使用出力が完全一致（`reference_image_zero_leakage: true`） |
| 逆順応答・停止・障害復旧（`#4`・`#9`・`#10`・`#12`） | 同一レイヤー逆順到着（rev `2`→`1`）、`oom`（HTTP 503）、`drop_connection`、実行中と待機中の `POST /jobs/{id}/cancel` | 表示版 `2` を維持し旧応答 `1` 件を破棄。OOM・切断・キャンセル後の `/health` は `ready`、直後の通常生成は HTTP `200` で復旧 |
| 保存と透過 PNG 一致（`#14`・`#15`） | `.assetink.json` 往復、禁止キー混入検査、半透明画素（`alpha=180`）と保存前後の PNG 照合 | `schema_version = 1`、禁止キー `0` 件、半透明アルファ `180` 保持、保存前と再読込後の PNG バイト列が完全一致 |
| Web 静的検査と HTTP 配信（`#3`〜`#16`） | 全 ES Module の `import`/`export`、必須 DOM スロット 6 件、CSS 構文、`AssetInkWebServer` 配信 | JS 33 本・CSS 3 本・全 38 ルートが HTTP 200 と正常 MIME で一致。`editor/` と `storage/` の `console.log` は `0` 件 |
| ブラウザ E2E スイート整備（`#16`） | `web/tests/e2e.test.js`（`E2E-1`〜`E2E-3`＋`Live-E2E-1`）を `web/tests/index.html` へ組み込み | 静的整合と HTTP 配信は通過。実ブラウザ実行は Mac 実機確認待ち |

## 一時 GPU VM は起動しておらず、残存リソースは 0 件である

本検証を通じて、GCE の一時 GPU VM は 1 台も起動していない。残存 VM は `0` 台、残存ディスクも `0` 件である。開発用 VM（`assetink`）に設定されている既定アカウント `761793285222-compute@developer.gserviceaccount.com`（プロジェクト `gcp-samples-ic0`）には `compute.instances.list` 権限がないため、VM の一覧取得・作成・削除はいずれも実行していない。実機セッションを行う際は、`AGENTS.md` と `experiments/gpu_plan.md` に従い、権限を持つ端末から NVIDIA A100（`a2-highgpu-1g`）または H100（`a3-highgpu-1g`）のみを手配する。空きがない場合でも L4 / T4 / V100 などの別 GPU へ代替しない。

## 次にすべきこと

Issue `#16` を閉じる前に、次の 2 つの実機検証を順に実施する。

### 1. Mac 実機（Chrome・Safari）＋iPad Sidecar＋Apple Pencil での確認

Mac 側で画面サーバーと画像生成サーバーを起動し、`docs/quickstart.md` の手順で Chrome と Safari の双方から確認する。

```sh
python3 -m server.web_server --host 127.0.0.1 --port 4173
# オフライン以外の連携確認を行う場合（実機 GPU 接続時は SSH トンネルで 18000 番へ転送）
python3 -m server.gpu_server --host 127.0.0.1 --port 18000 --backend stub --wait-ready
```

| 確認項目 | 確認内容 | 期待結果 | Chrome 記録 | Safari 記録 |
| --- | --- | --- | --- | --- |
| ブラウザ自動テスト全件 | `http://127.0.0.1:4173/tests/` を開く | オフライン 66 件＋ライブ 1 件（計 67 件、`E2E-1`〜`E2E-3` と `Live-E2E-1` を含む）がすべて `PASS` | 未実施 | 未実施 |
| Sidecar＋Apple Pencil 座標 | iPad へウインドウを移し、ズーム・パン・DPR 変化下で描画・消去・投げ縄を操作 | ペン先位置と描かれる位置、投げ縄輪郭がずれず、一定筆圧（`0` / `0.5`）でも線が細切れにならない | 未実施 | 未実施 |
| Sidecar 切断後の継続編集 | Sidecar を解除して Mac のマウス・トラックパッドで続きを描く | 描画内容と履歴を失わず編集を続けられる | 未実施 | 未実施 |
| 1 枚・複数枚・10 枚プレビュー計測 | 自動更新オンで連続描画しながら `プレビュー計測ログ` の「MDコピー」を保存 | 描画が途切れず、編集→表示と送信→表示の 2 区間、および失敗・破棄件数が記録される | 未実施 | 未実施 |
| 投げ縄・保存・PNG 書き出し一致 | 投げ縄キャンセル→確定→Undo→`.assetink.json` 保存→再起動後読込→PNG 書き出し | 再読込直後の自動生成が `0` 件。Mac 100% 表示と Sidecar 拡大表示の PNG が `compareLayerToExportedPng` で全画素一致 | 未実施 | 未実施 |

注記: ブラウザ内の `performance.now()` で測れる範囲は、Mac 上のブラウザ画面にプレビューが描画された時点までである。Sidecar 経由で映像が iPad へ転送・表示されるまでの遅延はブラウザから取得できないため、実測報告では測定区間を明記し、画面上の体感差は別途記述する。

### 2. NVIDIA A100 / H100 実機セッション（Sessions A〜D）

権限のある端末から `experiments/gpu_plan.md` の手順で `plan_gpu_vm.py` を使い、A100（`a2-highgpu-1g`）または H100（`a3-highgpu-1g`）の一時 VM を 1 台ずつ手配して以下を実施する。

- Session A（`#2`・`#7`）: `experiments/sdxl_baseline.py` と `experiments/compare_reference_style.py` で基準品質・参考画像方式（InstantStyle 対 文章のみ）を確定する。
- Session B（`#8`）: `experiments/compare_preview_finish.py` でプレビューと仕上げの速度・VRAM・画質・`preview <-> finish` 切替時間を実測し、`experiments/presets/mvp_inference_presets.json` の暫定値を確定値へ更新する。
- Session C（`#9`・`#11`）: 実機 GPU 上で `server.gpu_server --backend diffusers --dtype bf16` を起動し、`tests/api/test_conformance.py --base-url http://127.0.0.1:18000` と素材入れ替え・投げ縄・参考画像の画質を確認する。
- Session D（`#16`）: 東京リージョン（`asia-northeast1`）の A100 VM へ Mac から SSH ポート転送（`-L 127.0.0.1:18000:127.0.0.1:8000`）で接続し、上の Mac＋Sidecar 確認表を実機推論に対して再計測する。結果回収後、作成時の ID・名前・ラベルを照合して一時 VM を削除し、`gcloud compute instances list` と `gcloud compute disks list` で残存 `0` 件を確認する。

### 完了判断の選択肢

| 選択肢 | 選ぶ条件 | 根拠 |
| --- | --- | --- |
| Issue `#16` と親 Issue `#1` を完了として閉じる | Mac Chrome / Safari＋Sidecar 確認表の全項目が通過し、A100 / H100 Sessions A〜D の画質・遅延・VRAM が許容範囲に収まったとき | CPU 上の統合ロジック・テスト 71 件・修正済み不具合 2 件は確認済みのため |
| 該当 Issue を再オープンして修正後に再計測する | 実機で Safari の描画・ダウンロード不具合、Sidecar 座標ずれ、A100 / H100 での画質劣化・VRAM 超過・遅延超過が見つかったとき | CPU スタブ計測からは実機の画質やブラウザ固有挙動を保証できないため |

## データの限界

本報告の計測値と検証結果には、次の限界がある。

- すべての待ち時間数値は CPU のみ Ubuntu 24.04 環境上の `mock_server` および `gpu_server --backend stub` で得た値であり、NVIDIA A100 / H100 のモデル読み込み時間、GPU 推論時間、VRAM ピーク、生成画質を代替しない。
- 開発用 VM にブラウザと Node.js が入っていないため、`web/tests/` の 66〜67 件のテストは静的検証と HTTP 配信検査にとどまり、実ブラウザの Canvas 2D 描画・`PointerEvent`・ダウンロード動作は未実行である。
- 1 枚条件のウォームアップ後計測は 3 件の小標本であり、分布の広がりを統計的に評価するには実機での反復回数を増やす必要がある。

## 検証方法

第三者が同じ条件で再検証するための環境とコマンドを以下に示す。

- コード版: `main` ブランチ（コミット `9165950` に Issue `#16` 成果物 `tests/e2e/test_mvp_integration.py`、`web/tests/e2e.test.js`、`web/tests/index.html`、`docs/quickstart.md` を統合）
- 実行環境: Ubuntu 24.04（`Linux-7.0.0-1022-gcp-x86_64-with-glibc2.39`、CPU のみ）、Python `3.12.3`
- 計測データ保存先: `reports/verification/issue-16-metrics.json`

```sh
# 1) Issue #16 統合 E2E と 1/3/10 枚待ち時間ベンチマークの実行と JSON 出力
PYTHONDONTWRITEBYTECODE=1 python3 -B -m tests.e2e.test_mvp_integration \
  --rounds 3 --replay-size 256 \
  --write-metrics reports/verification/issue-16-metrics.json

# 2) 全 Python テストスイート（API・サーバー 36 件＋実験系 34 件＋統合 E2E 1 件＝計 71 件）
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -t . -v
```
