---
marp: true
paginate: true
size: 16:9
style: |
  section { font-size: 26px; }
  table { font-size: 20px; }
  .todo { color: #c0392b; font-weight: bold; }
---

# Teaching GPT-2 small to read and write Silvaco/SPICE code

CSC 352/552 Generative AI, final project
Jean, Brandon, Zak, Dan, Max

---

## The task

- GPT-2 small (124M parameters) answers questions about semiconductor simulation code written for Silvaco Victory Process, Victory Device/Atlas and SPICE.
- The course grades it on 500 hidden questions from decks we have not seen. It has to run on CPU only, in 4 GB of memory, within 30 minutes.
- There are four question types, 125 of each:

| Type | Example | Scored by |
| --- | --- | --- |
| Multiple choice | "What kind of element is `M4`?" | exact letter |
| Read value / count | "How many SOLVE statements?" | value as a number |
| Write line | "Write the SPICE line for MOSFET M4: ..." | F1 over parsed line |
| Completion | Fill in `<MISSING LINE>` | F1 over parsed line |

---

## Baseline before and after fine-tuning

![w:1000](charts/baseline.png)

Full fine-tune on 14,676 training questions, 2 epochs, lr 5e-5. Overall went from 0.025 to 0.530.

---

## Our own test set and how many epochs to train

- We held out 41 of 411 whole decks (10%), which gives 1,461 test questions.

![w:950](charts/epochs.png)

The third epoch helps most on counting and completion. Overall went from 0.559 to 0.594.

---

## Error analysis of the fine-tuned model

- Multiple choice scored 0.22, which is below chance. The model answered "A" almost every time. It learned to give a letter but could not pick the right one.
- Element kind was at chance. Asked "What kind of element is `C6`?", it said subcircuit. The correct answer is capacitor, and the first letter of the name tells you that.
- It mixed up simulators. It called Victory Device code a "SPICE netlist" even though the code contains `go atlas` and `SOLVE`.
- Counts were off by one. It counted 6 for 7 LINE statements and 4 for 5 ELECTRODE statements.
- On completion it wrote the right command with wrong parameters, or a different statement, such as `DEPOSIT` for a `LITHOGRAPHY` line.

---

## Fix 1 scores each option's text

![w:950](charts/mc_pickers.png)

We score each option's text and pick the highest. Reference MC went from 0.256 to 0.424 and overall from 0.532 to 0.574. We chose the picker on the reference set, so this is slightly optimistic.

---

## Fix 2, retrieval for completion, did not help

- We indexed 21,567 deck lines with TF-IDF and added the 5 most similar lines to the prompt under `### Context:`. In training we left out the question's own deck.

| Model | Completion (998 ref. q.) |
| --- | --- |
| No context | 0.347 |
| Context at test time only | 0.320 |
| Trained with context | 0.349 |

- The gain is +0.002, which is inside the bootstrap interval, so there is no real gain. The search retrieves the answer line for only 74 of 998 questions.
- We did not ship it.

---

## Fix 3 is a rule router with model fallback, template (d)

- Python rules answer five families of question: count, element kind, which simulator, read value and value option.
- A rule returns nothing when it is unsure. The question then goes to the model.
- We built the rules from training decks only. They take about 0.02 s for 2,094 questions.

![h:300](charts/router.png)

---

## Model only versus model + tools

| | Model only | Model + rules |
| --- | --- | --- |
| Held-out overall | 0.586 | **0.852** |
| Reference overall | 0.574 | **0.828** |
| Write line / completion | 0.993 / 0.414 | unchanged |

- The whole jump comes from the rules. The model by itself is no better than before.
- The rules match the phrasings of the question generator on 858 of 861 reference questions. A question with a new phrasing goes to the model.
- The rules answered 249 of 500 reference questions and got all of them right.

---

## Training and data ablations

| Experiment | Result |
| --- | --- |
| Epochs 1 / 2 / 3 (held-out) | 0.518 / 0.559 / 0.594 |
| Context at test time only vs trained | 0.320 vs 0.349 (completion) |
| Extra synthetic training data (13,969 questions) | Completion 0.363 → 0.441 (998 ref. q.), 0.388 → 0.458 (held-out) |
| Completion reranking (off in the submission, too slow) | First model 0.348 → 0.379; final model 0.441 → 0.451 (998 ref. q.) |

---

## Final scores and runtime

| | Overall | MC | Read value | Write line | Completion |
| --- | --- | --- | --- | --- | --- |
| Plain GPT-2 (reference) | 0.025 | 0.000 | 0.000 | 0.000 | 0.099 |
| Rules, first model (reference) | 0.828 | 0.992 | 1.000 | 0.943 | 0.375 |
| Rules, first model (held-out) | 0.852 | 1.000 | 1.000 | 0.993 | 0.414 |
| Final model (reference) | **0.852** | 0.992 | 1.000 | 0.928 | 0.489 |
| Hidden leaderboard | <span class="todo">TODO</span> | | | | |

The final model takes 63 s for 500 questions on our CPU, about 16 min on the grader's slower CPU (limit 30), and peaks at 2.0 GB of memory (limit 4). The model has 124.4M parameters.

---

## What didn't work

- Asking the model for the letter stayed at chance (0.25).
- Option scoring alone got about 0.3 on element kind and simulator questions. It prefers text that is likely in general.
- Retrieval for completion gave no gain. The search rarely finds the missing line.
- Adding retrieved context without training on it made completion worse (0.320 versus 0.347).
- Completion is still the weakest type (0.49). Reranking gained +0.031 with the first model but only +0.010 with the final one, within noise. It would take about 110 min on the grader, so it is off.

---

## Who did what

| Member | What they did | Scripts / experiments |
| --- | --- | --- |
| Jean (JLaFrance3) | Team repo and setup, baseline fine-tune and first submission | `baseline.ipynb`, `submission/predict.py` (PR #1, #2) |
| Max (riatmax) | Retrieval for completion; held-out decks, before/after table, error analysis | `tools/train.py --rag`, `tools/split_decks.py`, `tools/error_report.py` (PR #5, #6) |
| Dan <span class="todo">(TODO: confirm GitHub "Dvitash" is Dan)</span> | MC option scoring; rule router | `predict.py` MC scorer and rules, `tools/check_rules.py` (PR #3, #4, rule-tools) |
| Brandon | <span class="todo">TODO</span> | <span class="todo">TODO</span> |
| Zak | <span class="todo">TODO</span> | <span class="todo">TODO</span> |
