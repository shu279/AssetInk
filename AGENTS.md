# AssetInk

スケッチの描画中にプレビューを更新し、ユーザーが確定した結果だけを描画に反映する。[機能の計画](plan.md) と [モデルの候補](model.md) を読み、提案と実装済みの機能を区別する。

## 作業に合わせて使うスキル

- 日本語を書くときや直すときは [自然な日本語](.agents/skills/write-and-edit-japanese/SKILL.md) を使う。チャットの回答や結果報告には [報告の書き方](.agents/skills/write-replies-and-reports/SKILL.md) の文章検査も使う。
- 作業日誌を頼まれたら [日誌の書き方](.agents/skills/write-daily-progress-log/SKILL.md) に従う。
- 拡散モデルの画質や応答時間を比べるときは [推論の比較手順](.agents/skills/plan-and-run-diffusion-experiments/SKILL.md) を使う。プレビューと手動生成の結果は分けて報告する。
- 画像生成に使う GPU は NVIDIA A100 または H100 に限る。機種の選定、見積もり、起動、接続、終了には [GPU の管理手順](.agents/skills/manage-gpu-resources/SKILL.md) を使う。開発用の SSH 接続先と推論用の GPU サーバーは別に扱う。
