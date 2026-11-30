# Project Plan

**CSC 352/552 Generative AI, Fall 2026 Final Project**
Fine-tune GPT-2 small to answer questions about, and write, semiconductor simulation code (Silvaco and SPICE decks).

Based on `final_project_slides.pdf`. Check off tasks as they are done, and put an owner's GitHub handle next to each task once it is assigned.

## Key dates

| Date | What |
| --- | --- |
| Sun, Nov 15, 11:59 PM | Team list due on Canvas |
| Mon, Nov 16 | Leaderboard opens |
| Thu, Dec 3 | Team presentations in class |
| Fri, Dec 11 | Report and code due on Canvas; leaderboard closes |

## Team

| Name | GitHub | Main area |
| --- | --- | --- |
| Jean | | |
| Brandon | | |
| Zak | | |
| Dan | | |
| Max | | |

## How we work

- All code lives in this private repo. No data files and no model weights (see `.gitignore`).
- Everyone commits from their own GitHub account.
- One branch per piece of work, opened as a pull request, reviewed and merged by a teammate.
- Track work in this file and in GitHub issues.

---

## Tasks

### 0. Team setup (done)

- [x] **Every member submits here: the full names of all members of your team (including you)**
  - Each member submits the team list on Canvas ("Final project: team list"). Anyone not on a submitted list is placed in a team at random.
- [x] Create the private team GitHub repo and invite every member
- [x] Add PLAN.md, README.md, and .gitignore
- [x] Fill in the Team table above

### 1. Get started (this week)

- [ ] Each member downloads the project zip and runs `starter.ipynb` once in Colab
- [ ] Set up a local environment with Python 3.13 and `requirements.txt` (same versions as the grader)
- [ ] Run `evaluate.py` on the starter model to get a baseline score
- [ ] Decide which decks to hold out for our own testing (split by deck, not by question)

### 2. Data preparation (10 pts)

- [ ] Explore `train_questions.json` and `raw_decks.json` (question types, deck sizes, answer lengths)
  - 14,676 training questions in four types: mc, extract, gen, complete
- [ ] Build more or better training data from `raw_decks.json` only (no outside Silvaco/SPICE examples)
  - Ideas: new question types, other lines, a large model writing questions from each deck's description and code
- [ ] Clean, deduplicate, and balance the data across the four types
- [ ] Write the data scripts so anyone can rerun them

### 3. Fine-tuning (part of 35 pts working system)

- [ ] Instruction fine-tune GPT-2 small in the Alpaca format, with loss on answer tokens only
- [ ] Tune the basics: learning rate, epochs, sequence length, batch size
- [ ] Keep the model under 150M parameters (output head and decoding may change)
- [ ] Save checkpoints outside the repo

### 4. Innovation (20 pts)

Pick a few, test each on held-out decks, and record the result even if it fails.

- [ ] Prompt engineering in `predict` (shorter instruction, one or two solved examples)
- [ ] Retrieval (RAG): ship the raw decks in `weights/`, put similar lines in the prompt
- [ ] Several agents on one model (router, writer, checker)
- [ ] Model changes: LoRA vs. full fine-tuning, a new output head, decoding that only allows valid code

### 5. Our own evaluation (15 pts)

- [ ] Before and after scores on our held-out decks, per question type
- [ ] At least one ablation
- [ ] Error analysis: what kinds of questions the model gets wrong, with examples

### 6. Leaderboard submission (35 pts working system)

- [ ] Write `predict.py` from the template; everything it loads is in `weights/`
- [ ] Test locally with `python evaluate.py my_submission`: must run on CPU, offline, in under 30 minutes
- [ ] Zip `predict.py` and `weights/` and upload (3 uploads per team per day)
- [ ] Log each submission's score and what changed

### 7. Presentation and report (20 pts)

- [ ] 10-minute talk for Thu, Dec 3
- [ ] Report of at most 6 pages for Fri, Dec 11, naming which large model we used
- [ ] End both with a table of who did what, including scripts and experiments per person
- [ ] Invite the professor (GitHub `rongyulin3`) to the repo and put the repo link in the report
- [ ] Make sure every member can explain how the system works
