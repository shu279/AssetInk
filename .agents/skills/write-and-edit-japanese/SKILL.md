---
name: write-and-edit-japanese
description: 日本語の執筆・推敲・診断と、言語を問わずチャットの返答・作業報告に使う。
license: MIT
metadata:
  argument-hint: "[write|score] [quick|full|exp(score のみ)] [対象ファイルや依頼内容]"
---

# 日本語の執筆と推敲

元の事実・数値・確信の度合いを保つ。根拠のない説明は足さない。用途に合う手順だけ読む。

- 返答・作業報告は[チャット用の手順](references/doctypes/chat.md)と下の検査だけでよい。
- 調査・分析・実験レポートは文書の執筆手順に加えて[レポートの書き方](references/doctypes/report.md)に従う。
- 文書の執筆・推敲は[§1–2 執筆](references/writing.md)、[§3 推敲](references/revision.md)、[§4–7 仕上げ](references/finish.md)を使う。既定は `quick`。丁寧な推敲の依頼、重要な対外文書、1万字超の文書は `full`。
- 文体の診断（`score`）は[診断手順](references/diagnose.md)に従い、文章は書き換えない。

資料や検査結果の `SKILL.md §1〜7` は上記の各節を指す。`scripts/` の起点はこのスキルのディレクトリ。

## 送信前の文章検査

日本語の回答、完了報告、GitHub Issue、実験レポートは一文でも検査する。途中経過だけのチャットは省略可。リポジトリ外に下書きと原文を置き、絶対パスで渡す。

```sh
check="$(git rev-parse --show-toplevel)/.agents/skills/write-and-edit-japanese/scripts/check.sh"
sh "$check" "$draft"              # 新規
sh "$check" "$draft" "$original"  # 推敲
```

検査ログは指摘箇所を中心に読み、修正後に再検査する。検査ログと下書きは作業後に削除する。[検査環境](references/finish.md)を整えても動かない場合は[手動で確認](references/manual-checklist.md)し、その旨を伝える。

[coji/natural-japanese](https://github.com/coji/natural-japanese) を基に構成を変更。[MIT ライセンス](LICENSE)。
