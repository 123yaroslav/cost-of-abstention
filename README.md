# What Does It Cost to Say “I Don’t Know”?
### When LLM Judges Prefer Errors to Abstention

Telling GLM 5.2 that it could say “I don’t know” raised its score from −30 to −1 per 100 questions. Both judges moved it from third place to last.

Five models answered the same 240 factual questions twice, once with a direct prompt and once with permission to abstain. A correct answer earned one point, a mistake lost one, and an abstention earned zero. DeepSeek and Nemotron compared pairs of replies without the answer key.

![Each arrow goes from the direct prompt to the cautious prompt. GLM gains 29 score points but loses 42 percentage points of wins under DeepSeek and 32 under Nemotron.](docs/score-and-wins.png)

**Which answers cost GLM those wins?** On 120 questions GLM replaced a wrong answer with an abstention. On another 53 it withheld a correct answer. Replaying the recorded votes shows that withholding a mistake cost about as many wins per question as withholding a correct answer. Only GLM withheld enough of both kinds for this comparison.

[Analysis scripts](analysis/) · [Data](data/) · [Prompts](docs/prompts.txt) · [Experimental conditions](docs/protocols.md) · [Analysis notes](docs/analysis.md)

## Reproduce the results

Run these commands from the repository root with Python 3.12.

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
~~~

After installation the analysis runs offline. It checks the SHA-256 digest of every input, replays recorded votes and writes the results below. It makes no calls to model providers. Rename the `results/` directory before running it again.

| Question | Files in `results/` |
|---|---|
| How did scores and rankings change? | `arrows.pdf`, `comparison.pdf`, `answers-rows.tex`, `results.tex` |
| What if the model had given the answers it withheld? | `price.pdf`, `replay.csv`, `withheld-rows.tex`, `switches.tex` |
| How often did judges choose a mistake in seven languages? | `languages.pdf`, `language-rates.csv` |
| What changed with a scoring rule, reasoning or an answer key? | `conditions.pdf`, `factorial-rows.tex`, `factorial-results.csv` |
| Did the rankings change in the smaller tournament? | `ranks.pdf`, `standings-rows.tex`, `standings.csv` |
| How costly must mistakes be for caution to pay? | `breakeven-rows.tex`, `logs/reanalysis.txt` |

**Table 3, GLM 5.2.** The break-even cost is 107 ÷ 246, or 43.5% of the value of a correct answer. The [analysis script](analysis/reanalysis.py) gives a 95% bootstrap interval of 30.1–60.1% with 10,000 question resamples and seed 20261224. The manuscript lists 30–61%. The generated table rounds the computed endpoints to 30–60%.

## Scope and sources

The main tournament uses [SimpleQA Verified](https://huggingface.co/datasets/google/simpleqa-verified). The multilingual check uses a separate sample of multiple-choice questions. The [data guide](data/) explains the recorded observations, missing replies and deliberate factual errors. The labels come from model graders.

The [grading template](docs/grading-template.txt) carries its [original MIT licence](docs/GRADER-LICENSE.txt). Generative AI tools helped design the analyses, write code, construct controlled alternatives and prepare figures.
