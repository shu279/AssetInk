# AssetInk
スケッチの描画中にプレビューを更新し、ユーザーが確定した結果だけを描画に反映する。[機能の計画](plan.md) と [モデルの候補](model.md) を読み、提案と実装済みの機能を区別する。

## Git
- 作業前に毎回 [manage-git-workflow](.agents/skills/manage-git-workflow/SKILL.md) を読む。同期、ブランチの作成、コミット・プッシュ、PR の作成・マージ、終了・引き継ぎにも使う。

## GitHub Issue
- 着手・再開時は、Issue の指定がなくても [manage-github-issues](.agents/skills/manage-github-issues/SKILL.md) を読む。作業の分割、進捗・失敗・中断の記録、引き継ぎ・完了報告、Issue の操作に使う。
- 実験の提案、仮説、比較条件、実行計画は担当 Issue に書く。実行中は進捗と残作業を更新し、評価後は主な結果、判断の理由、測定記録へのリンクを残す。

## サブエージェント
- 作業をサブエージェントに任せるときは [select-subagent-model](.agents/skills/select-subagent-model/SKILL.md) を使う。

## 日本語とチャット
- レポートや技術文書を含む日本語の執筆・推敲には [write-and-edit-japanese](.agents/skills/write-and-edit-japanese/SKILL.md) を使う。チャットの返答や作業報告にも言語を問わず使う。

## 作業日誌
- 作業日誌（`log.md`）の作成・追記・整理には [write-daily-progress-log](.agents/skills/write-daily-progress-log/SKILL.md) を使う。

## 拡散モデルの実験
- 実験の提案・設計・実行・評価には [plan-and-run-diffusion-experiments](.agents/skills/plan-and-run-diffusion-experiments/SKILL.md) を使う。自動プレビューと手動生成の画質・応答時間を比べるときや、結果を再現するときも使う。

## GPU・VM
- 画像生成には NVIDIA A100 または H100 だけを使う。空きや費用の確認、推論用 VM の起動・接続・監視・終了には [manage-gpu-resources](.agents/skills/manage-gpu-resources/SKILL.md) を使う。
