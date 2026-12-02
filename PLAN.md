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

- [x] Explore `train_questions.json` and `raw_decks.json` (question types, deck sizes, answer lengths)
  - 14,676 training questions in four types: mc, extract, gen, complete
  - How the course questions are cut from the decks is in "More training questions from raw_decks.json" below. 103 of the 514 decks in `raw_decks.json` have no training questions.
- [x] Build more or better training data from `raw_decks.json` only (no outside Silvaco/SPICE examples): `tools/build_extra_data.py`, see "More training questions from raw_decks.json" below
  - Ideas: new question types, other lines, a large model writing questions from each deck's description and code
- [ ] Clean, deduplicate, and balance the data across the four types (new questions are deduplicated against the course ones; nothing is rebalanced)
- [x] Write the data scripts so anyone can rerun them (`tools/build_extra_data.py`, seeded)

### 3. Fine-tuning (part of 35 pts working system)

- [x] Instruction fine-tune GPT-2 small in the Alpaca format, with loss on answer tokens only (`baseline.ipynb`)
- [ ] Tune the basics: learning rate, epochs, sequence length, batch size (epochs: 3 beats 2 with and without the extra data; 4 and 5 not run yet)
- [ ] Keep the model under 150M parameters (output head and decoding may change)
- [ ] Save checkpoints outside the repo

### 4. Innovation (20 pts)

Pick a few, test each on held-out decks, and record the result even if it fails.

- [ ] Prompt engineering in `predict` (shorter instruction, one or two solved examples)
- [x] Multiple choice by option scoring in `predict` (see "Multiple-choice option scoring" below)
- [x] Retrieval (RAG): ship the raw decks in `weights/`, put similar lines in the prompt (see "Retrieval for completion" below: no real gain)
- [x] Route by question family (template (d)): Python rules answer counting, element kind, simulator and value questions, the model answers the rest (see "Rules before the model" below)
- [x] Completion: candidate lines from the code's own patterns and from beam search and sampling, reranked by agreement, pattern votes and log-probability, skipping copies of lines already in the code (see "Completion: more candidates and a reranker" below)
- [ ] Several agents on one model (router, writer, checker)
- [ ] Model changes: LoRA vs. full fine-tuning, a new output head, decoding that only allows valid code

### 5. Our own evaluation (15 pts)

- [x] Before and after scores on our held-out decks, per question type (baseline; redo for the final model)
- [x] At least one ablation (1 vs 2 vs 3 epochs; retrieval with and without training; with and without the extra training questions)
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

### Rules before the model

`predict.py` now answers five question families with Python rules before it asks the model, as the router of template (d). `rule_answer()` tries the rule for the prompt's phrasing. Every rule is a named function with a docstring. A rule returns None when the phrasing is new or the code gives no clear answer, and the question then goes to the model as before. Same weights as "Multiple-choice option scoring", no retraining.

| Rule | Family | How it answers |
| --- | --- | --- |
| `count_statements` | ex_count | Counts the lines whose first word is the keyword, in any case. Comments and continuation lines never start with the keyword, so they never count. For "How many resistors", a line counts when its first word is a SPICE name: the kind's letter, then only letters, digits and `_`. That rule keeps `i++;` in embedded JavaScript and `C11=90pF` parameter lines out. |
| `element_kind` | mc_element | The first letter of the element name gives the kind: R resistor, C capacitor, M MOSFET, X subcircuit, and so on. It picks the option with that text. |
| `tool_option` | mc_stage | `classify_tool` lets every line vote by its first word. `go atlas` and Atlas mixed-mode directives such as `.BEGIN` or `.NUMERIC` count 5. A word only one Silvaco tool uses counts 1: DEPOSIT or ETCH for Victory Process, REMESH or REFINE for Victory Mesh, SOLVE or MODELS for Victory Device. Other dot directives and element lines vote SPICE. Words several tools share, such as SAVE, LOAD, LINE and MATERIAL, do not vote. A tie goes to the model. |
| `read_value` | ex_value | Finds the first statement with the command that names the material, electrode or region, or the SPICE line of the element, and returns the key's value as written. A statement with `material=oxide` wins over one with the bare word `oxide`. |
| `value_option` | mc_value | `read_value`, then the one option equal to it as the scorer compares values, so `1n` equals `1e-9`. |

We built the rules from `data/train_split.json` only, by grouping questions by phrasing and reading each wrong rule answer. One fix came from a reference question. Its code has `DEPOSIT oxide thickness=0` above `DEPOSIT material=oxide thickness=1`, and the gold answer is 1, so a `key=value` match now wins over a bare word. That fix changed no training answer.

`python tools/check_rules.py data/train_questions.json` runs only the rules, with no model, in about 3 s. It prints how often each rule answers, its score when it answers, the phrasings it skipped and every wrong rule answer:

| Family | All 14,676 training questions: answered, score | Held-out decks | Reference, all 2,094 |
| --- | --- | --- | --- |
| ex_count | 1,643 of 1,643, 1.000 | 158 of 158, 1.000 | 216 of 216, 1.000 |
| ex_value | 1,157 of 1,157, 0.999 | 118 of 118, 1.000 | 159 of 159, 1.000 |
| mc_element | 808 of 808, 1.000 | 59 of 59, 1.000 | 104 of 104, 1.000 |
| mc_stage | 1,592 of 1,603, 0.999 | 159 of 159, 1.000 | 204 of 207, 1.000 |
| mc_value | 1,133 of 1,134, 1.000 | 119 of 119, 1.000 | 175 of 175, 1.000 |

The rules skip 11 training mc_stage snippets with tied votes and one mc_value question. They get 3 training questions wrong: two snippets of Victory Mesh code full of SET, LOOP and SYSTEM lines, and one SPICE value written as a quoted expression, `L='0.15E-6 *(1 + subparam_w/10)'`, where the gold answer is `'0.15E-6`.

Results, course `evaluate.py` on CPU, same weights before and after:

| Family | Held-out decks, n | Before | After | Reference default, n | Before | After |
| --- | --- | --- | --- | --- | --- | --- |
| mc_element | 59 | 0.305 | **1.000** | 20 | 0.600 | **1.000** |
| mc_stage | 159 | 0.321 | **1.000** | 63 | 0.286 | **0.984** |
| mc_value | 119 | 0.546 | **1.000** | 42 | 0.548 | **1.000** |
| ex_count | 158 | 0.304 | **1.000** | 67 | 0.269 | **1.000** |
| ex_value | 118 | 0.856 | **1.000** | 58 | 0.879 | **1.000** |
| gen_line | 98 | 0.993 | 0.993 | 125 | 0.943 | 0.943 |
| complete_line | 750 | 0.414 | 0.414 | 125 | 0.375 | 0.375 |
| **Multiple choice** | 337 | 0.398 | **1.000** | 125 | 0.424 | **0.992** |
| **Read value** | 276 | 0.540 | **1.000** | 125 | 0.552 | **1.000** |
| **Overall** | 1,461 | **0.586** | **0.852** | 500 | **0.574** | **0.828** |

- Rules answer 249 of the 500 reference questions, and all 249 answers are right. The one remaining multiple-choice miss is an mc_stage snippet of only `set` lines, which gives no votes, so the model answered it and got it wrong.
- Write line and completion do not change: no rule matches them, and their prompts reach the model unchanged.
- The held-out "before" column is optimistic. The shipped weights were trained on all training decks, held-out decks included. The rules never use the weights, so the "after" column for the five rule families does not depend on that.
- Run time on 500 reference questions: 289 s before, 315 s after. Peak memory: 2.3 GB before, 2.0 GB after. The machine was shared during both runs, with a load average near 25 on 20 cores, so the times are noisy. The rules take 0.02 s for all 2,094 reference questions. Held-out decks, 1,461 questions: 1,063 s before, 930 s after.

What it changed, and why. The model scores options by how likely their text is in general, and it cannot count, so it scored about 0.3 on mc_element, mc_stage and ex_count and 0.55 on mc_value. On ex_value it mostly picked the wrong region or element. The answer is in the code in every case, and a few lines of Python read it exactly. Real held-out examples where the model was wrong and the rule is right:
- `train-01948` (raw075) "How many DIFFUSE statements are in the code below?" Gold 3, model 2, rule 3. The model's count was one short, as in the error analysis above.
- `train-05198` (raw186) "What kind of element is `vclk`?" with options current source, voltage source, inductor, capacitor. Gold B, model D (capacitor), rule B: `vclk` starts with `v`, a voltage source.
- `train-13000` (raw462) "What is the value of `thickness` in the ETCH of aluminum?" with options 0.8, 0.88, 0, 1.1. Gold B, model C, rule B: `read_value` finds the ETCH line with `material=aluminum` and reads `thickness=0.88`.

Limits: the rules match the phrasings of the question generator. The course page says `reference_questions.json` has exactly the format of the hidden test, and the rules answer 858 of its 861 questions in these five families. A new phrasing goes to the model, so it scores as it did before.

### Write line rules

`write_line()` in `predict.py` answers write-line questions (family gen_line) in Python, through the same `rule_answer()` router. Every field of the line is in the instruction, so the rule builds the line from it:

- SPICE resistor, capacitor and inductor lines: name, the two nodes, the value. MOSFET lines: name, drain, gate, source, bulk, model, then `W=` and `L=`.
- `.tran step stop`, `.dc source start stop step` and `.ac dec|oct points start stop`.
- "Write the ... SOLVE / DEPOSIT / IMPLANT / DIFFUSE / ETCH / DOPING / CONTACT statement with: a; b; c": the command, then one part per field from the table `_GEN_FIELDS`. For example, `drain bias 0.5 V` becomes `vdrain=0.5`, `wet O2 ambient` becomes `weto2`, `N2 flow 5` becomes `f.N2=5`, `start from the previous solution` becomes `previous`. An unknown phrasing or field returns None, and the model answers.

The spelling of each part does not matter. `score.py` compares lines as sets of parts. It ignores the order of flags and `key=value` pairs, case and quotes. It maps aliases such as `thick` to `thickness` and `minutes` to `min`, and it compares numbers by value, so `1e+14` equals `1.0e14`. Only SPICE node order and dot-command argument order count, and the rule keeps the instruction's order there.

We built the field table from the gold lines of `data/train_split.json`. Two reference phrasings never occur in training: `initial (equilibrium) solution`, which becomes `init` (Victory Device `SOLVE init`), and `N2 flow`, which the general `<gas> flow` field covers. `python tools/check_rules.py` now reports gen_line too:

| gen_line | Questions | Rule answered | Score when answered |
| --- | --- | --- | --- |
| `train_split.json` | 1,045 | 1,045 | 1.000 |
| `test_split.json` (held-out decks) | 98 | 98 | 1.000 |
| `reference_questions.json`, all | 235 | 235 | 1.000 |

The one training line that is not exact is `train-04606`. Its instruction is cut short (`W='1E-6, L='0.15E-6`), while the gold line has the whole quoted expression.

Course `evaluate.py`, 500 reference questions, CPU, 4 threads, from `my_submission.zip`, same weights:

| `predict.py` | Overall | mc | read value | write line | completion | Time | Peak memory |
|---|---|---|---|---|---|---|---|
| Before, main at 77d8a8b | 0.852 | 0.992 | 1.000 | 0.928 | 0.489 | 63 s | 2.0 GB |
| With `write_line` | **0.870** | 0.992 | 1.000 | **1.000** | 0.489 | 55 s | 2.1 GB |

Rules now answer 125 more of the 500 questions, so the model generates fewer lines and the CPU run is 8 s shorter. Other types score the same.

### More training questions from raw_decks.json

`python tools/build_extra_data.py` writes `data/extra_questions.json`: 13,969 new questions in the exact format of `train_questions.json`, built only from `raw_decks.json` and never from the held-out decks. Train with them by adding `--extra data/extra_questions.json` to `tools/train.py`. The script is seeded, runs in 3 s and gives the same file on every run.

How the course questions are cut from the decks. We matched every training question against `raw_decks.json` to find this:
- Each deck is cleaned first. Lines ending in `\` and SPICE `+` lines are joined to the line before. Comments (`#`, `*`, `//`), blank lines and `go` lines are dropped, and every line is stripped.
- A question's input is a run of consecutive cleaned lines, at most 1,000 characters long. Several questions of different types often share one run.
- In completion questions the missing line is never the first or last line of the run. Its answer is 9 to 156 characters long, with the spaces collapsed.
- Counting questions count the lines whose first word is the keyword (or, in a netlist, the elements of one kind, such as resistors), from 2 to 9. Read-value questions read one `key=value` from the only statement in the run that names that material, electrode or SPICE element.

The script draws runs the same way. 94.9% of the course completion questions are exact runs of its cleaned lines, and its count and value rules give the course answer for 96% and 90% of the course questions. What it adds:

| Family | From the 370 training decks | From the 103 decks with no course questions | Total |
| --- | --- | --- | --- |
| complete_line | 9,823 | 2,121 | 11,944 |
| ex_count | 963 | 232 | 1,195 |
| ex_value | 782 | 48 | 830 |

876 drawn questions repeated a course question or an earlier new one and were dropped. `--all-decks` also uses the held-out decks and writes `data/extra_questions_all.json` (15,234 questions), for a final model that is never scored on `data/test_split.json`.

Results. Both models use the baseline settings with `--heldout`: lr 5e-5, effective batch 8 (micro-batch 2), no schedule, seed 123, saved after each epoch. The extra-data model sees 27,184 questions per epoch instead of 13,215, so each of its epochs takes twice as long. These scores come from the course `evaluate.py` with `--gpu` and the pre-router `predict.py`, so they measure the model alone.

Held-out decks, 1,461 questions:

| Type | Base 1 ep | Base 2 ep | Base 3 ep | Extra 1 ep | Extra 2 ep | **Extra 3 ep** |
| --- | --- | --- | --- | --- | --- | --- |
| Multiple choice | 0.332 | 0.359 | 0.365 | 0.413 | 0.392 | 0.389 |
| Read value | 0.460 | 0.536 | 0.580 | 0.493 | 0.569 | **0.656** |
| Write line | 0.918 | 0.986 | 0.989 | 0.948 | 0.963 | 0.980 |
| Completion | 0.298 | 0.346 | 0.388 | 0.344 | 0.412 | **0.458** |
| **Overall** | **0.502** | **0.557** | **0.580** | **0.549** | **0.584** | **0.621** |

Course default, 500 reference questions:

| Type | Base 1 ep | Base 2 ep | Base 3 ep | Extra 1 ep | Extra 2 ep | **Extra 3 ep** |
| --- | --- | --- | --- | --- | --- | --- |
| Multiple choice | 0.336 | 0.344 | 0.336 | 0.344 | 0.320 | 0.368 |
| Read value | 0.440 | 0.584 | 0.576 | 0.464 | 0.632 | **0.696** |
| Write line | 0.910 | 0.957 | 0.955 | 0.920 | 0.946 | 0.928 |
| Completion | 0.303 | 0.366 | 0.406 | 0.358 | 0.428 | **0.490** |
| **Overall** | **0.497** | **0.563** | **0.568** | **0.521** | **0.582** | **0.620** |

With 3 epochs, extra data against none (paired bootstrap, 1,000 resamples, 95% interval):

| Test set | Family | n | Base | Extra | Change | 95% interval |
| --- | --- | --- | --- | --- | --- | --- |
| Held-out | complete_line | 750 | 0.388 | 0.458 | +0.070 | +0.047 to +0.095 |
| Held-out | ex_count | 158 | 0.392 | 0.506 | +0.114 | +0.019 to +0.209 |
| Held-out | ex_value | 118 | 0.831 | 0.856 | +0.025 | −0.068 to +0.119 |
| Held-out | gen_line | 98 | 0.989 | 0.980 | −0.009 | −0.022 to +0.005 |
| Reference | complete_line, all 998 | 998 | 0.363 | 0.441 | +0.077 | +0.058 to +0.096 |
| Reference | extract | 125 | 0.576 | 0.696 | +0.120 | +0.048 to +0.200 |
| Reference | gen_line | 125 | 0.955 | 0.928 | −0.027 | −0.056 to +0.001 |

With the rule router from main (`predict.py` at c4856cb), which answers multiple choice and read value without the model:

| Test set | Model | Multiple choice | Read value | Write line | Completion | Overall |
| --- | --- | --- | --- | --- | --- | --- |
| Held-out | Base 3 ep | 1.000 | 1.000 | 0.989 | 0.388 | 0.844 |
| Held-out | **Extra 3 ep** | 1.000 | 1.000 | 0.980 | **0.458** | **0.860** |
| Reference 500 | Base 3 ep | 0.992 | 1.000 | 0.955 | 0.406 | 0.838 |
| Reference 500 | **Extra 3 ep** | 0.992 | 1.000 | 0.928 | **0.490** | **0.852** |

What it shows:
- The extra questions raise completion by about 0.07 to 0.08 on both test sets, well outside the noise. Completion is the type the router leaves to the model, so the gain carries through: overall 0.838 → 0.852 on the reference set.
- Read value also improves (0.58 → 0.66 held-out, 0.58 → 0.70 reference), mostly in counting. With the router on, the rules answer these instead, so this gain only matters for phrasings the rules skip.
- Write line drops slightly (−0.01 held-out, −0.03 reference, both intervals touch 0). The new questions dilute the 1,045 gen questions from 8% to 4% of training. Adding new `gen` questions would be the fix to try.
- Epochs: 3 beats 2 with and without the extra data, on both test sets. 4 and 5 epochs were not run (the runs were stopped to free the GPU). The extra-data model at 2 epochs already beats the base at 3 on completion (0.412 against 0.388).
- Run-to-run noise: this base 3-epoch run scores 0.580 on the held-out decks, and the earlier run of the same recipe in "Our held-out test set" scored 0.594 (completion 0.388 against 0.407). Differences under about 0.02 per type between two training runs are noise.
- No leak from the new decks: none of the 750 held-out completion answers appears only in the 103 new decks. Held-out answers that also appear in a training deck gain the most (+0.10, 368 questions), but the others gain too (+0.04, 382 questions). The reference decks are not in `raw_decks.json` at all, and they gain as much.

Real held-out completion questions that the base model missed and the extra-data model gets exactly right:
- `train-01061` (raw045), a SPICE netlist, missing line between `CLOAD 3 4 0.75PF` and `RBIAS 7 8 2K`. Gold `RC1 3 8 RMOD 1K`. The base answers `VCC 8 0 DC 12` (0.0) and the extra-data model answers the gold.
- `train-09800` (raw342), a voltage sweep `SOLVE vanode=-0.001` / missing / `SOLVE vanode=-0.1`. Gold `SOLVE vanode=-0.01`. The base answers `LOG outf=$'name'_Geiger.log` (0.0) and the extra-data model answers the gold.
- `train-08054` (raw279), between `SOLVE vstep = 0.02*$sign vfinal = 0.1*$sign name = drain` and a 0.2 step to 20 V. Gold `SOLVE vstep = 0.1*$sign vfinal = 0.5*$sign name = drain`. The base answers a `LOG outfile` line (0.0) and the extra-data model answers the gold.

A write-line regression: "Write the Victory Process IMPLANT statement with species arsenic, BCA, dose 1.0e15, energy 4 ..." Gold `... bca n.ion=2000000`. The extra-data model writes `n.ion=200000`, one zero short (0.88).

Next: train on every deck with `--extra data/extra_questions_all.json` (no `--heldout`) for the submission, and try 4 epochs and a few hundred new `gen` questions.

### Completion: more candidates and a reranker

`predict.py` no longer returns the greedy line for completion questions. `complete_line()` collects more candidate lines, drops the ones the scorer cannot parse, and picks one with `rerank()`. Same weights as "Rules before the model", no retraining. `tools/check_complete.py` measures and tunes it.

Candidates per question:
- **Pattern candidates** (`pattern_candidates`, no model). A missing line often sits in a run of similar lines. Each line near `<MISSING LINE>` is moved by the change between two other lines the same distance apart (`analogy`): numbers step by the difference, and a changed word is swapped (`ne_` to `mob_`). The midpoint of the two neighbours and the neighbours themselves are candidates too. Each analogy gives the line a vote, worth more for nearer lines. The top 6 are kept.
- **Best-of-N** (`model_lines`): 4 beam-search lines and 4 lines sampled at temperature 0.7 with a fixed seed (352), so answers do not change between runs. Line breaks are banned, so each answer ends at EOS.

`rerank()` drops copies of a line already in the code, unless every candidate is a copy. The greedy line is a copy in a third of held-out questions (scoring 0.30, against 0.47 for the rest), while the gold line is a copy in 5%. Each remaining candidate scores: its mean scorer F1 against the greedy and model lines (consensus, as in minimum-Bayes-risk decoding), plus 1.0 × pattern votes, plus 0.25 for the greedy line, plus 0.1 × mean log-probability per token as the response. The prompt cache is shared across candidates, as in the option scorer. `line_parts()` copies the scorer's parse, and it matched `score.py` on all 15,656 dumped candidates.

Pattern coverage, no model (`check_complete.py coverage`):

| Top k pattern candidates | Train, 7,188: exact | Train: best F1 | Held-out, 750: exact | Held-out: best F1 |
| --- | --- | --- | --- | --- |
| 1 | 0.071 | 0.283 | 0.057 | 0.299 |
| 6 | 0.119 | 0.407 | 0.091 | 0.415 |
| 20 | 0.130 | 0.420 | 0.103 | 0.426 |

Tuning. The weights were chosen offline (`check_complete.py dump` and `tune`) on the 750 held-out completion questions, with 2-fold cross-validation by deck (0.436, against 0.414 greedy). We checked them on 400 training-split questions (0.383 → 0.394). Reference questions were not used. Choosing by highest log-probability alone made things worse (0.415 held-out, 0.351 train), because the model prefers short lines and copies.

Results, course `evaluate.py`, same weights before and after. Scored with `--gpu` because the shared machine was overloaded; a CPU run of the 500 reference questions gave completion 0.389 against 0.385 on GPU (sampling numerics), all other types identical.

| Test set | n | Before (greedy) | After | 95% bootstrap of the gain |
| --- | --- | --- | --- | --- |
| Held-out completion | 750 | 0.414 | **0.434** | +0.008 to +0.032 |
| Reference, all completion | 998 | 0.348 | **0.379** | +0.019 to +0.043 |
| Reference default 500: completion | 125 | 0.375 | **0.385** (CPU 0.389) | |
| Reference default 500: overall | 500 | 0.828 | **0.830** (CPU 0.831) | |
| Held-out overall | 1,461 | 0.852 | **0.857** | |

Other types are unchanged (held-out: mc 1.000, read value 1.000, write line 0.993). Exact lines on the 998 reference questions rose from 68 to 115; 116 answers got better, 39 got worse. The held-out "before" is optimistic for the model because the shipped weights saw those decks. Both columns use the same weights, so the gain still holds.

Ablation, held-out completion (750), course `evaluate.py`:

| Candidates | Score | Run time (GPU, shared) |
| --- | --- | --- |
| Greedy only (before) | 0.414 | |
| Greedy + pattern candidates | 0.421 | 182 s |
| Greedy + best-of-N | 0.434 | 1,107 s |
| **Both (shipped)** | **0.434** | in the 571 s full run |

Best-of-N gives most of the gain. Pattern candidates add little on top in the real run (they change 121 answers: 30 better, 28 worse). In the offline replay they added +0.008. They are cheap (under 0.1 s a question) and win on numbered runs, so they stay in.

Cost: CPU, 4 threads, 500 reference questions: 494 s (limit 30 min), peak memory 2.5 GB (limit 4 GB), load average about 5 on 20 cores. Before: about 290 s on a busier machine. Each completion question costs about 1 s more on CPU at low load (beams 0.5 s, sampling 0.3 s, rerank 0.05 s), and up to 10 s each when the machine is overloaded.

Examples (held-out, real runs):
- Better, `train-00798` (raw038): IMPLANT lines at energy 400, `<MISSING LINE>`, 200, 70. Greedy copied the `if cond = ($type = "PMOS")` line above (0). The pattern candidate `IMPLANT phosphorus energy = 300 ...` is exact (1.0).
- Better, `train-02273` (raw087): `SOLVE vgate=8`, `<MISSING LINE>`, `SOLVE vgate=10`, `SAVE outfile = $'name'_vg10_trap.str`. Greedy repeated `SOLVE vgate=10` (0). An analogy gives `SAVE outfile = $'name'_vg8_trap.str`, which is exact.
- Worse, `train-08170` (raw284): MATERIAL lines for contact1, conductor2, conductor3, `<MISSING>`, conductor5. Greedy guessed `barrier4` (right). The pattern picks `conductor4` (0.33), because the run looks regular.
- Worse, `train-10949` (raw385): greedy `Prf RFIN_P RFIN_M` was right. A sampled line that agreed with the others won (0.29).

### Final model

The submission uses the extra-data 3-epoch checkpoint from "More training questions from raw_decks.json": `python tools/train.py --heldout --epochs 3 --save-each-epoch --extra data/extra_questions.json` (lr 5e-5, effective batch 8, micro-batch 2, seed 123), taken after epoch 3, with main's `predict.py` and its rule router. We dropped the planned all-decks retrain because it was too slow, so this model never trained on the 41 held-out decks.

Shipped config: rule router, option scoring for multiple choice, greedy decoding for everything else. The completion reranker is off (`USE_COMPLETION_RERANK = False` in `predict.py`). Its code stays in, for the results in "Completion: more candidates and a reranker".

Course `evaluate.py`, 500 reference questions. Same weights in every row.

| Run | `predict.py` | Overall | mc | read value | write line | completion | Time | Peak memory |
|---|---|---|---|---|---|---|---|---|
| CPU, 4 threads, from `my_submission.zip` | **reranker off, `write_line` rules (shipped)** | **0.870** | 0.992 | 1.000 | 1.000 | 0.489 | 55 s | 2.1 GB |
| GPU, from `my_submission.zip` | reranker off, before `write_line` | 0.852 | 0.992 | 1.000 | 0.928 | 0.489 | 11 s | 1.5 GB |
| CPU, 4 threads, from `my_submission.zip` | reranker off, before `write_line` | 0.852 | 0.992 | 1.000 | 0.928 | 0.489 | 63 s | 2.0 GB |
| GPU | reranker on | 0.850 | 0.992 | 1.000 | 0.928 | 0.480 | 53 s | 1.7 GB |
| CPU, 4 threads | reranker on | 0.851 | 0.992 | 1.000 | 0.928 | 0.482 | 442 s | 2.3 GB |

All 998 reference completion questions, GPU:

| `predict.py` | Completion | Exact lines |
|---|---|---|
| Reranker off (shipped) | 0.441 | 151 |
| Reranker on | 0.451 | 176 |

With these weights the reranker barely helps. On the 998 questions it gains +0.010 (95% paired bootstrap −0.000 to +0.021, 5,000 resamples; 79 answers better, 51 worse). With the older weights it gained +0.031 (+0.019 to +0.043). On the 125 completion questions in the default 500 it is slightly worse: 0.489 → 0.480 (10 better, 8 worse). We did not retune it on the reference set. [Guess] The extra-data model's greedy line is already right more often, so the reranker has less to fix.

Why it is off: grader run time. The grader's CPU is much slower than Spark's:

| Plain GPT-2 | Time | Per 500 questions |
|---|---|---|
| Grader (course page, i5-9500T, shared) | 874 s for 500 | 874 s |
| Spark, CPU, 4 threads (`eval_history.csv`, `runs/plain`) | 173 s for 1,461 | 59 s |

Ratio 874 / 59 ≈ 15. Estimated grader time for our submission: reranker off, 63 s × 15 ≈ 16 min; reranker on, 442 s × 15 ≈ 110 min, far over the 30-minute limit and the 32-minute hard stop, which would leave us with no valid score. The estimate is rough: the plain runs used different questions, plain GPT-2 writes long answers, and Spark's load varied (load average 1.9 to 4.4 on 20 cores during the shipped CPU run).

The upload is `my_submission.zip` (463 MB, limit 1 GB): `predict.py` and `weights/` at the top of the zip, as in the course's "Submission format". It is not committed (`*.zip` is gitignored). Both shipped rows above were scored from the zip itself.

### 7. Presentation and report (20 pts)

- [ ] 10-minute talk for Thu, Dec 3
- [ ] Report of at most 6 pages for Fri, Dec 11, naming which large model we used
- [ ] End both with a table of who did what, including scripts and experiments per person
- [ ] Invite the professor (GitHub `rongyulin3`) to the repo and put the repo link in the report
- [ ] Make sure every member can explain how the system works
