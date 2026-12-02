# Semiconductor Code GPT-2

CSC 352/552 Generative AI, Fall 2026 final project.

We fine-tune GPT-2 small to answer questions about, and write, semiconductor simulation code (Silvaco and SPICE decks). See [PLAN.md](PLAN.md) for tasks and who is working on what.

## Setup

Use Python 3.13 (same versions as the leaderboard grader):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # for a GPU on Windows/Linux, install torch first:
                                   # pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install jupyter
```

The course files (`train_questions.json`, `reference_questions.json`, `raw_decks.json`, `score.py`, `evaluate.py`) come from the course zip and are not committed. Put them in `data/`, or keep the unzipped `final_project_data/` folder next to this repo.

The course's final project page, with the data zip, is https://rongyulin3.com/qu_genai/fall2026/final_project.html.

Training speed on Spark's GPU (GB10): one epoch of the baseline training takes about 10.5 minutes at micro-batch 2 (the `tools/train.py` default). Micro-batch 8 is slower because of padding.

## What's here

| Path | What it is |
| --- | --- |
| `baseline.ipynb` | Baseline model: score plain GPT-2, fine-tune on all training questions, score again, save the submission. |
| `submission/predict.py` | What the leaderboard runs. The trained model goes in `submission/weights/` (not committed). |
| `tools/train.py` | The baseline training as a script; `--rag` trains with retrieved context for completion questions, `--extra FILE` adds generated questions. Writes a submission folder (e.g. `runs/rag/`). |
| `tools/build_extra_data.py` | Makes 13,969 more training questions (completion, counting, read value) from `raw_decks.json` in the course format, leaving out the held-out decks. Writes `data/extra_questions.json`. |
| `tools/split_decks.py` | Our own test set: holds out the decks in `splits/heldout_decks.json` and writes `data/train_split.json` and `data/test_split.json`. `train.py --heldout` trains without them. |
| `tools/error_report.py` | Scores per type and family for several evaluation runs side by side, plus real wrong answers (Markdown). |
| `tools/check_rules.py` | Runs only the rules in `submission/predict.py` (no model) on question files: how often each rule answers, its score, the phrasings it skips and its wrong answers. |
| `tools/check_complete.py` | The completion reranker in `submission/predict.py`: how often pattern candidates hit the missing line (no model), a candidate dump with the model, and an offline replay of the reranker with ablations and a weight grid. |
| `tools/run_evaluate.py` | Runs the course `evaluate.py` unchanged; also works on Windows. |
| `tools/build_notebook.py` | Rebuilds `baseline.ipynb` from plain Python (easier to review in PRs). |

## Test a submission

```bash
python tools/run_evaluate.py submission --n 100   # quick: 25 per type, CPU like the grader
python tools/run_evaluate.py submission           # 500 questions, like the hidden test
```

The grader's CPU is about 15 times slower than Spark's (PLAN.md, "Why it is off"). On Spark, a CPU run of the 500 questions must take at most about 100 s to finish within the grader's 30 minutes.

## Team

See the Team table in [PLAN.md](PLAN.md).
