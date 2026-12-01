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

Jean, Brandon, Zak, Dan, Max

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
- [x] Set up a local environment with Python 3.13 and `requirements.txt` (same versions as the grader) (see README)
- [x] Run `evaluate.py` on the starter model to get a baseline score (see Baseline results below)
- [x] Decide which decks to hold out for our own testing (split by deck, not by question): 41 of 411 decks in `splits/heldout_decks.json` (see "Our held-out test set" below)

### 2. Data preparation (10 pts)

- [ ] Explore `train_questions.json` and `raw_decks.json` (question types, deck sizes, answer lengths)
  - 14,676 training questions in four types: mc, extract, gen, complete
- [ ] Build more or better training data from `raw_decks.json` only (no outside Silvaco/SPICE examples)
  - Ideas: new question types, other lines, a large model writing questions from each deck's description and code
- [ ] Clean, deduplicate, and balance the data across the four types
- [ ] Write the data scripts so anyone can rerun them

### 3. Fine-tuning (part of 35 pts working system)

- [x] Instruction fine-tune GPT-2 small in the Alpaca format, with loss on answer tokens only (`baseline.ipynb`)
- [ ] Tune the basics: learning rate, epochs, sequence length, batch size (epochs: 3 beats 2, see "Our held-out test set"; try 4 to 5 next)
- [ ] Keep the model under 150M parameters (output head and decoding may change)
- [ ] Save checkpoints outside the repo

### 4. Innovation (20 pts)

Pick a few, test each on held-out decks, and record the result even if it fails.

- [ ] Prompt engineering in `predict` (shorter instruction, one or two solved examples)
- [x] Multiple choice by option scoring in `predict` (see "Multiple-choice option scoring" below)
- [x] Retrieval (RAG): ship the raw decks in `weights/`, put similar lines in the prompt (see "Retrieval for completion" below: no real gain)
- [ ] Several agents on one model (router, writer, checker)
- [ ] Model changes: LoRA vs. full fine-tuning, a new output head, decoding that only allows valid code

### 5. Our own evaluation (15 pts)

- [x] Before and after scores on our held-out decks, per question type (baseline; redo for the final model)
- [x] At least one ablation (1 vs 2 vs 3 epochs; retrieval with and without training)
- [x] Error analysis: what kinds of questions the model gets wrong, with examples (baseline; redo for the final model)

### 6. Leaderboard submission (35 pts working system)

- [x] Write `predict.py` from the template; everything it loads is in `weights/` (`submission/predict.py`)
- [x] Test locally with `python evaluate.py my_submission`: must run on CPU, offline, in under 30 minutes (on Windows: `python tools/run_evaluate.py my_submission.zip`)
- [ ] Zip `predict.py` and `weights/` and upload (3 uploads per team per day)
- [ ] Log each submission's score and what changed

### Baseline results

`baseline.ipynb`: full fine-tune of GPT-2 small on all 14,676 training questions, 2 epochs, lr 5e-5, effective batch 8, loss on answer tokens only. Scored with the course `evaluate.py` on its default 500 reference questions (125 per type), CPU, 4 threads.

| Type | Plain GPT-2 | Baseline |
| --- | --- | --- |
| Multiple choice | 0.000 | 0.224 |
| Read value | 0.000 | 0.560 |
| Write line | 0.000 | 0.936 |
| Completion | 0.099 | 0.400 |
| **Overall** | **0.025** | **0.530** |

Run time: about 11 s for 500 questions (limit 30 min). Peak memory 1.5 GB (limit 4 GB). Every run is logged in `eval_history.csv`.

Open problems for refinement:
- **Multiple choice is below chance (0.25).** The model answers "A" on almost every question, though training answers are spread evenly over A to D. It learned the format, not the choice. Fixed by option scoring (below).
- **Completion (0.40)** often needs context from elsewhere in the deck: retrieval over `raw_decks.json` may help.
- **Read value (0.56)** includes counting questions, which a small model finds hard.

### Multiple-choice option scoring

`predict.py` no longer generates a letter for multiple-choice prompts. It scores each option's text as the response (total log-probability under the fine-tuned model) and returns the letter of the highest. Same weights as the baseline (retrained with `baseline.ipynb` settings, except 8 examples per micro-batch instead of 2; effective batch still 8).

Pickers compared on all 486 reference MC questions:

| Picker | All MC | mc_element | mc_stage | mc_value |
| --- | --- | --- | --- | --- |
| Letter, greedy (baseline) | 0.249 | 0.192 | 0.295 | 0.229 |
| Letter, minus average letter score | 0.257 | 0.221 | 0.304 | 0.223 |
| **Option text, total log-prob (shipped)** | **0.428** | 0.471 | 0.314 | 0.537 |
| Option text, mean log-prob per token | 0.377 | 0.298 | 0.396 | 0.400 |
| Option text, minus score with empty input | 0.368 | 0.394 | 0.188 | 0.566 |

Course `evaluate.py`, 500 questions, CPU: overall 0.532 → **0.574**, multiple choice 0.256 → **0.424**; the other types are unchanged. Run time 256 s, peak memory 2.4 GB. The prompt runs once and its cache is shared by the four options.

Caveat: the picker was chosen on the reference set, so the 0.424 is slightly optimistic.

### Retrieval for completion

`predict.py` can add similar code lines from `raw_decks.json` to completion prompts, under `### Context:` before `### Input:`. It turns on only when `weights/raw_decks.json` exists, so the current submission is unchanged. Train with `python tools/train.py --out runs/rag --rag`.

How it works:
- A TF-IDF index (plain Python, sparse) over the 21,567 unique non-comment lines of `raw_decks.json`, built in 0.4 s when `predict` loads.
- The query is the 2 lines above and 2 below `<MISSING LINE>` (best of windows 1 to 4). The top 5 lines are added, at most 200 tokens, skipping lines already in the input. Skipping raised the share of questions with the answer in the context from 4.9% to 7.4%.
- In training, each question's own deck is left out of the search. Every training deck is in `raw_decks.json`, so without this the answer is in the context 20% of the time instead of 7.5%, and the model would learn to copy answers that the hidden decks will not have.

Before training anything: taking the top retrieved line as the answer scores 0.234 on the 998 reference completion questions (model: 0.347), and the best of the top 5 scores 0.338.

Results (same training settings as the baseline; course `evaluate.py`, CPU):

| Model | Completion, 998 ref. questions | Overall, 500 ref. questions |
| --- | --- | --- |
| Baseline, no context | 0.347 | 0.558 |
| Baseline + context at test time only (ablation) | 0.320 | 0.541 |
| **Trained with context** | **0.349** | 0.565 |

- The gain is +0.002, inside the 95% bootstrap interval of −0.013 to +0.018: no real change. The overall 0.565 differs mostly in read value (0.600 vs 0.560), which retrieval does not touch, so that is run-to-run noise.
- Fully correct lines rose from 65 to 82, but partial credit fell on other questions (retrieval better on 189, worse on 169).
- The search is the bottleneck: the answer line is in the context for only 74 of 998 questions. On those, the score rises from 0.548 to 0.572; on the other 924 it stays at 0.330.
- Context without training with it hurts (0.320), because the model has never seen a `### Context:` section.
- Cost: run time 26 s → 27 s for 500 questions (only completion prompts change); peak memory 1.3 → 1.4 GB.

Not worth shipping for completion as it is. Ideas if someone picks it up: retrieve whole neighbouring blocks from the most similar deck instead of single lines, or use retrieval for `gen` questions.

### Our held-out test set

`python tools/split_decks.py` holds out 41 of the 411 training decks (10%, seed 352). The deck names are committed in `splits/heldout_decks.json` so everyone tests on the same decks; the script writes `data/train_split.json` (13,215 questions) and `data/test_split.json` (1,461 questions; 23% mc, 19% extract, 7% gen, 51% complete, the same mix as training).

**Anything built from `raw_decks.json` must leave these decks out** (new training questions, a retrieval index): they are in `raw_decks.json` too. `from split_decks import heldout_decks` gives the set.

How to test a model on it:

```bash
python tools/train.py --out runs/mymodel --heldout            # trains without the held-out decks
python tools/run_evaluate.py runs/mymodel --questions data/test_split.json --all --out runs/eval_mymodel.json
python tools/error_report.py data/test_split.json base=runs/eval_base.json mine=runs/eval_mymodel.json
```

Baseline before and after (`python tools/train.py --out runs/heldout --heldout --epochs 3 --save-each-epoch`, otherwise the baseline settings; course `evaluate.py`, CPU, all 1,461 held-out questions). The 1 and 2 epoch columns are the same run saved after each epoch (no learning-rate schedule, so the 2 epoch model is exactly a 2 epoch run):

| Type | Plain GPT-2 | 1 epoch | 2 epochs | **3 epochs** |
| --- | --- | --- | --- | --- |
| Multiple choice | 0.211 | 0.362 | 0.392 | 0.383 |
| Read value | 0.000 | 0.493 | 0.514 | **0.609** |
| Write line | 0.000 | 0.912 | 0.987 | 0.977 |
| Completion | 0.025 | 0.304 | 0.341 | **0.407** |
| **Overall** | **0.059** | **0.518** | **0.559** | **0.594** |

The same 3 epoch model on the course `evaluate.py` default (500 reference questions): **0.577** (mc 0.360, read value 0.592, write line 0.949, completion 0.409), 22 s, 1.3 GB, against 0.558 for 2 epochs on all training decks. So a third epoch helps on both test sets even with 10% less training data, mostly on counting and completion. Training loss is still falling: try 4 and 5 epochs.

By family (same runs):

| Family | n | Plain GPT-2 | 1 epoch | 2 epochs | 3 epochs |
| --- | --- | --- | --- | --- | --- |
| mc_element | 59 | 0.220 | 0.237 | 0.220 | 0.237 |
| mc_stage | 159 | 0.101 | 0.289 | 0.321 | 0.308 |
| mc_value | 119 | 0.353 | 0.521 | 0.571 | 0.555 |
| ex_count | 158 | 0.000 | 0.234 | 0.297 | 0.424 |
| ex_value | 118 | 0.000 | 0.839 | 0.805 | 0.856 |
| gen_line | 98 | 0.000 | 0.912 | 0.987 | 0.977 |
| complete_line | 750 | 0.025 | 0.304 | 0.341 | 0.407 |

Error analysis (3 epochs; full list from `tools/error_report.py`):
- **mc_element is at chance (0.237) and never improves with training.** "What kind of element is `C6`? A) inductor B) subcircuit instance C) voltage source D) capacitor" → model says B (gold D). In SPICE the first letter gives the answer (R resistor, C capacitor, V voltage source, M MOSFET, X subcircuit), so this is easy for a rule but the option scorer prefers whichever option text is most likely in general, not the one that fits the question.
- **mc_stage is barely above chance (0.31).** "Which simulator is the code written for?" Victory Device code answered "SPICE netlist", and so on. The code has obvious markers (`go atlas`, `.end`, `DEPOSIT`/`ETCH`, `MESH`), so a keyword router or a better MC prompt could fix most of these.
- **Counting (ex_count 0.42) is off by one:** 7 LINE statements → 6, 5 ELECTRODE statements → 4. A small model cannot count reliably; counting in Python inside `predict` (find the keyword in the question, count matching lines) would be exact.
- **Read value (ex_value 0.86) mostly picks the wrong region or element** when several are close: REGION `number` for oxide → 2 (gold 3).
- **Write line (0.98):** misses are near-misses (`n.ion=200000` for 2000000, a repeated `bca n.ion=10000`).
- **Completion (0.41):** often the right command with wrong parameters (an `M16` MOSFET line with the wrong nodes scores 0.62), or a different statement altogether when the missing line is a one-off (a `LITHOGRAPHY` line answered with `DEPOSIT`).

### 7. Presentation and report (20 pts)

- [ ] 10-minute talk for Thu, Dec 3
- [ ] Report of at most 6 pages for Fri, Dec 11, naming which large model we used
- [ ] End both with a table of who did what, including scripts and experiments per person
- [ ] Invite the professor (GitHub `rongyulin3`) to the repo and put the repo link in the report
- [ ] Make sure every member can explain how the system works
