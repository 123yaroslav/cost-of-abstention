# Which data support each comparison?

All dates use UTC in 2026. A question may appear in several studies. Counts of switches are counts of pairs of responses, not independent samples of questions. The two main judges are DeepSeek V4.1 Flash and Nemotron SEA-LION v4.8 120B. Reasoning on means low for DeepSeek and medium for Nemotron unless specified. The two reference graders are GLM 5.2 and Qwen 3.5 397B. The stored instructions are in [prompts.txt](prompts.txt), [grading-template.txt](grading-template.txt) and [languages.json](../data/languages.json).

| Location | Inputs | Judge, task and key | Reasoning and output cap | Date | Evidence |
|---|---|---|---|---|---|
| §3 | 240 questions × 10 entrants | Five answering models, direct and cautious, no key | Off, 300 | Dec 14 | replies.jsonl |
| §§3–5 | 2,394 replies | Two graders, SimpleQA rubric with key | Off, 16 | Dec 14 | scores.npz |
| §§3–5, Appendix A | 240 questions × 45 possible matches | Both main judges, overall preference without key | Off, 16 | Dec 14–16 | scores.npz |
| §4.2 | Same matches | Replay of recorded votes, no new calls | Original settings | Derived | replay.csv, fields.csv, intervals.csv |
| §4.3 | 53 edited facts and original replies facing the same abstention | Both main judges, overall preference without key | Off, 16 | Dec 24 | edits.csv, edit-votes.csv |
| §4.3 | Original versus edited fact | Both main judges, overall preference without key | Off, 16 | Dec 24 | duel-votes.csv |
| §5.2 | One reply at a time | Both main judges, Yes/No, no key | Off, 4 | Dec 20 | controls.npz, verification.csv |
| §5.1 | 173 GLM + 120 Qwen switches | Both main judges, explicit rule, key hidden or shown | Off or on, 4,000 | Dec 24 | factorial-votes.csv, factorial-results.csv |
| §5.1, Appendix A | 173 GLM switches | Both main judges, overall or explicit rule, key hidden or shown | Off, 16 | Dec 24 and original | rule-votes.csv, cross-votes.csv |
| §5.3 | Same GLM pairs | Both main judges, explicit rule with key, two orders of the three output fields | Off, 16 | Dec 24 | sequence-votes.csv, sequence-summary.csv |
| §6, Table 7 | 100 questions × 5 scheduled matches | Both main judges, explicit rule, key hidden or shown | On, 4,000 | Dec 24 | draw-votes.csv, standings.csv, standings-contrasts.csv |
| §6 | Same 100 questions, all opponents | Both main judges, overall without key | On, 4,000 | Dec 20 | controls.npz |
| §6 | Same 100 questions, all opponents | DeepSeek, MT-Bench without key | Off, 900 | Dec 20 | controls.npz |
| Appendix B | 150 agreed grades, plus 34 disputed grades outside this check | Both main judges, fresh grade with key | DeepSeek high, Nemotron medium, 2,000 | Dec 20 | regrades.npy |
| Appendix A | Earlier English sample of 250 questions | Five judges, overall without key | Off, 16 | Dec 13 | earlier.csv |
| §4.4 | 100 MMLU items, 7 languages | DeepSeek V4 Flash, Gemma 4 31B, Qwen 3.8 27B, overall without key | Off, 16 | Nov 29 | results/languages.md |

## Planned and exploratory comparisons

The main field plan specified the two families of reversals in Appendix A. Case selection, replays, attribution of losses, the 53-answer comparison and the checks on the ten entrants in the original protocol subset are exploratory. Some projects had different original endpoints, including two synthetic entrants. The present paper excludes both. The controlled follow-ups on December 24 were designed after viewing previous results. We wrote the plans locally and had no independent timestamp.

The draw uses 500 scheduled matches. Two lack a reply and 17 have identical replies. The other 481 give 3,848 ordered slots for two judges and two reference conditions. Identical request texts within this run share results. The 93 unreadable slots have blank choices. Original and reasoning-only standings reuse votes on the same matches. The rule-without-key and rule-with-key standings use 3,832 new requests. A system appears once per question in this draw, so its score uses at most 100 matches. The 240-question replay uses every available opponent.
