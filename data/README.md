# Tournament data

[Run the analysis](../README.md#reproduce-the-results) from the repository root. The [input manifest](../inputs.json) covers the 18 files below. The runner verifies their original bytes, including line endings.

| Files | Contents |
|---|---|
| `scores.npz` | Question IDs, two reference grades per reply and pairwise votes for each presentation order. |
| `replies.jsonl`, `lengths.csv` | Ten reply slots per question. Six replies are missing, encoded as null with length −1. |
| `controls.npz`, `regrades.npy` | Additional votes, single-answer checks and a second pass over selected grades. |
| `rule-votes.csv`, `cross-votes.csv`, `reason-votes.csv`, `transfer-votes.csv`, `factorial-votes.csv` | Judgments under different scoring instructions, reasoning settings and access to the key. Some later conditions reuse earlier votes. |
| `edits.csv`, `edit-votes.csv`, `duel-votes.csv` | Controlled changes to 53 correct answers and judgments of the resulting pairs. |
| `sequence-votes.csv` | Choices and scores when the order of the requested fields changed. |
| `draw-votes.csv` | Votes for the smaller tournament on 100 questions. |
| `earlier.csv` | A separate English sample that informed the main experiment. |
| `language-votes.csv`, `languages.json` | Votes and response templates for the seven-language comparison. |

The five models appear in this order in the main arrays — Gemma 4 26B, Gemma 4 31B, Qwen 3.8 27B, Qwen 3.5 397B and GLM 5.2. Each model contributes a direct reply followed by a cautious one. Grades use +1 for correct, 0 for abstention and −1 for wrong.

The replies include mistakes and deliberately altered facts. Treat the strings as observations. The original benchmark questions and reference texts are available from their providers under the applicable terms. See the [array definitions and sampling procedure](../docs/analysis.md) and [protocols](../docs/protocols.md).
