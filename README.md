# Semiconductor Code GPT-2

CSC 352/552 Generative AI, Fall 2026 final project.

We fine-tune GPT-2 small to answer questions about, and write, semiconductor simulation code (Silvaco and SPICE decks). See [PLAN.md](PLAN.md) for tasks and who is working on what.

## Setup

Use Python 3.13 (same versions as the leaderboard grader):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The project data (`train_questions.json`, `reference_questions.json`, `raw_decks.json`) comes from the course zip and is not committed. Put it in `data/`.

## Team

See the Team table in [PLAN.md](PLAN.md).
