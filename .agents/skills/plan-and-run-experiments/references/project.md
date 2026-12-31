# スケッチの形と画風を保ちながら待ち時間を測る

[機能の計画](../../../../plan.md) と [モデルの候補](../../../../model.md) を実装と照合する。自動プレビューと手動生成を分け、モデル読み込み、初回生成、ウォームアップ後の差を示す。

## 比較方法を選ぶ

[実験の実行例](../../../../experiments/README.md)から目的に合うものを選ぶ。同じスケッチ、マスク、プロンプト、解像度、シードを使い、調べる条件だけを変える。推論方式が異なれば、同じシードでも絵は変わり得る。

| 調べること | 実行するスクリプト | 確認すること |
| --- | --- | --- |
| 元絵をどこまで変えるか | [SDXL の基準実験](../../../../experiments/sdxl_baseline.py) | `strength` ごとの輪郭、色、透過の変化 |
| 参考画像の効果 | [画風の比較](../../../../experiments/compare_reference_style.py) | 文章のみ、IP-Adapter、InstantStyle で質感や被写体の混入を比べる。ControlNet の効果は別に調べる |
| プレビューと仕上げの切り替え | [推論設定の比較](../../../../experiments/compare_preview_finish.py) | 通常の SDXL と LCM-LoRA を静止画で比べ、[同じ描画履歴](../../../../experiments/assets/stroke_history_wood_metal.json)で細い描き足しの欠落、切り替え時間、VRAM のピークを確認する |

`--dry-run` とスタブで確かめられるのは入出力や制御の動作まで。画質と GPU 性能の判断には実機の結果を使う。実験用 CLI の記録では `execution_mode`、`real_gpu_verified` と実行の成否を確認する。

[暫定設定](../../../../experiments/presets/mvp_inference_presets.json)や StreamDiffusion の利用可否・類似度の検査だけでは、実際の連続推論を確認したことにならない。

## 描画から表示までを測る

- [プレビュー計測ログ](../../../../web/src/editor/autoPreviewScheduler.js)を「MDコピー」で保存する。`request_id`、`layer_id`、`edit_revision`、`settings_version` で編集と応答を対応付ける。
- ブラウザ内の同じ単調時計で、編集から表示まで（`edit_to_display_ms`）と送信から表示まで（`send_to_display_ms`）を測る。前者には更新待ちを含む。計画の5秒は変更を確認する間隔。Sidecar で iPad に届くまでの遅延は含めない。
- [API 応答](../../../../docs/api/spec.md)の `applied_settings` で実際の設定を確認する。`timings` はキュー、前処理、GPU、画像の圧縮、サーバー全体に分けて読む。送信から応答受信まで（`send_to_response_ms`）と GPU の処理時間だけでは、画面の待ち時間は分からない。異なるマシンの時刻を直接引き算しない。
- レイヤー1枚から始め、複数枚と上限の10枚でも試す。応答の逆転、停止、切断、手動生成への切り替えで、古い結果が新しい絵を上書きしないか確認する。
- 手動生成では全体と投げ縄内を分ける。選択範囲外、透過部分、他のレイヤーを照合し、確定前やキャンセル後に元の絵が変わらないか確かめる。

## 比較結果の読み方

- 条件ごとに件数、待ち時間の中央値と95パーセンタイル、VRAM のピークを示す。少数なら個々の値を載せる。連続フレームを独立した作例として数えない。
- 古い応答の破棄、キャンセル、失敗、メモリ不足を別に数える。未表示の応答を待ち時間ゼロに含めない。
- 画質と速度の両方から採用・見送りの理由を示す。

## 実験記録

設計前と実行直前に担当 Issue と過去の `manifest.json` を確認する。実行記録は `experiments/runs/` に保存する。Git の同期対象外なので、別の端末で再開する場合は保存場所と読み出し方法を[担当 Issue の実験欄](../../manage-github-issues/assets/development.md#実験結果と判断)に残す。

[AGENTS.md](../../../../AGENTS.md) に `track-experiments-in-wandb` がある場合は、その手順に従って過去の Run を調べ、測定値を記録・同期する。送信先を確認できない場合は手元に保管し、未同期の理由と再開条件を残す。
