# Assignment 1: Detecting scientific conflicts with prompting

This code gives an LLM the texts of two papers (clearly marked as Paper A and
Paper B) and asks it to return JSON with `conflicting_claim`, `conflict_type`
and `explanation`. It runs three prompting strategies on all three paper
pairs, with the same paper texts for every strategy.

**All system and user prompts are listed in [PROMPTS.md](PROMPTS.md).**

## Paper pairs

| pair_id | Paper A | Paper B |
|---|---|---|
| attention | Jain & Wallace (2019), *Attention is not Explanation* | Wiegreffe & Pinter (2019), *Attention is not not Explanation* |
| debt | Reinhart & Rogoff (2010), *Growth in a Time of Debt* | Herndon, Ash & Pollin (2014), *Does high public debt consistently stifle economic growth?* |
| poses | Carney, Cuddy & Yap (2010), *Power Posing* | Ranehill et al. (2015), *Assessing the Robustness of Power Posing* |

The model input for each paper is in `data/<pair_id>/paper_a.txt` and
`paper_b.txt`. These are the abstracts, copied from the PDFs. Ranehill et al.
is a short commentary without an abstract, so its two opening paragraphs
(which summarise the study and its result) are used instead. Metadata is in
`data/pairs.json`.

## Prompting strategies (`prompts.py`)

1. **zero_shot**: a direct instruction with the list of conflict types and
   the required output fields.
2. **few_shot**: the same instruction plus two worked examples. The examples
   are invented and use different conflict types (`definition_scope_mismatch`,
   `effect_size_disagreement`) from different domains, so they show the
   format and the reasoning without giving away the answers for the real pairs.
3. **structured_comparison**: the model first fills in each paper's main
   claim, evidence and setup, whether both address the same question, and
   how the papers relate (replication, critique, ...), and only then gives the
   conflicting claim, type and explanation.

The assignment asks for at least two strategies; all three run by default.
Use `--strategies` to choose.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env      # then paste your xAI key into .env
```

The default model is Grok (`grok-4.7`) through xAI's API
(`https://api.x.ai/v1`), with strict JSON-schema structured outputs so every
answer is valid JSON. The key is read from `XAI_API_KEY`, either from `.env`
or from the environment (`export XAI_API_KEY=...`, or on Windows
PowerShell `$env:XAI_API_KEY="..."`). Never commit `.env`: it is in
`.gitignore`.

## Run

```bash
python run_experiments.py                      # all pairs x all strategies, Grok
python run_experiments.py --strategies zero_shot few_shot
python run_experiments.py --pairs debt
python run_experiments.py --model grok-4.3-latest   # another Grok model
python run_experiments.py --dry-run            # only write the prompts to outputs/
```

Other back ends:

```bash
python run_experiments.py --backend anthropic  # Claude (ANTHROPIC_API_KEY or `ant auth login`)
export OPENAI_API_KEY=...; python run_experiments.py --backend openai --model gpt-4o-mini
# Local model through Ollama (OpenAI-compatible endpoint):
export OPENAI_BASE_URL=http://localhost:11434/v1
python run_experiments.py --backend openai --model llama3.1
python run_experiments.py --backend mock       # offline pipeline test, no API calls
```

## Outputs

For each pair and strategy, `outputs/<pair_id>__<strategy>.json` holds:

- `output`: the three required fields (`conflicting_claim`, `conflict_type`, `explanation`)
- `full_answer`: everything the model returned (for `structured_comparison`, also the step-by-step comparison)
- `validation_problems`: e.g. an unknown conflict type or an explanation that is not 2-4 sentences
- `prompt`, `raw_response`, `model`, token usage and a timestamp, so every run can be traced

`outputs/summary.csv` holds the evaluation of each run against the gold labels
(conflict type, conflicting claim, explanation quality 1-5).

## Evaluate against the gold labels

1. Put your gold labels in `gold/attention.json`, `gold/debt.json`,
   `gold/poses.json` (format from the assignment brief).
2. Run `python evaluate.py`. It checks the conflict type automatically and
   creates `manual_scores.csv`.
3. Fill in `claim_correct` (yes / partly / no) and `explanation_score` (1-5)
   in `manual_scores.csv`, then run `python evaluate.py` again.

The result is `results_table.md` / `results_table.csv`, one row per pair and
strategy, ready for the report.

## Files

```
data/pairs.json             pair metadata
data/<pair_id>/paper_*.txt  text given to the model
prompts.py                  the prompting strategies
PROMPTS.md                  every system and user prompt, readable
prompts_filled/             the exact prompts sent for each pair (python run_experiments.py --dry-run --out prompts_filled)
gold/                       gold labels, one JSON file per pair
llm.py                      model back ends (xai, anthropic, openai-compatible, mock)
run_experiments.py          runs the experiments, writes outputs/
evaluate.py                 compares outputs with gold/ and builds the results table
```
