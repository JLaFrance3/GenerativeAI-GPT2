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

- GPT-2 small (124M parameters) answers questions about semiconductor simulation code: Silvaco Victory Process, Victory Device/Atlas, SPICE.
- Graded on 500 hidden questions from unseen decks: CPU only, 4 GB, 30 minutes.
- Four question types, 125 of each:

| Type | Example | Scored by |
| --- | --- | --- |
| Multiple choice | "What kind of element is `M4`?" | exact letter |
| Read value / count | "How many SOLVE statements?" | value as a number |
| Write line | "Write the SPICE line for MOSFET M4: ..." | F1 over parsed line |
| Completion | Fill in `<MISSING LINE>` | F1 over parsed line |

---

## Baseline: plain vs fine-tuned

![w:1000](charts/baseline.png)

Full fine-tune, all 14,676 training questions, 2 epochs, lr 5e-5, loss on answer tokens only. Overall 0.025 → **0.530**.

---

## Our own test set and an ablation

- 41 of 411 decks held out (10%, split by deck, not by question): 1,461 questions.

![w:950](charts/epochs.png)

Third epoch helps most on counting and completion: 0.559 → **0.594**.

---

## Error analysis: what the model gets wrong

- **MC below chance (0.22):** answered "A" almost every time. It learned the format, not the choice.
- **Element kind at chance:** "What kind of element is `C6`?" → subcircuit (gold: capacitor). The first letter gives it away.
- **Which simulator:** Victory Device code → "SPICE netlist", despite `go atlas`, `SOLVE`.
- **Counting off by one:** 7 LINE statements → 6; 5 ELECTRODE → 4.
- **Completion:** right command, wrong parameters, or a different statement (`DEPOSIT` for a `LITHOGRAPHY` line).

---

## Fix 1: score the options, not the letter

![w:950](charts/mc_pickers.png)

Score each option's text under the model, pick the highest. Reference MC 0.256 → **0.424**, overall 0.532 → **0.574**.
Caveat: picker chosen on the reference set, so slightly optimistic.

---

## Fix 2 (negative result): retrieval for completion

- TF-IDF over 21,567 deck lines; top 5 similar lines added as `### Context:`; own deck left out in training.

| Model | Completion (998 ref. q.) |
| --- | --- |
| No context | 0.347 |
| Context at test time only | 0.320 |
| Trained with context | 0.349 |

- +0.002, inside the bootstrap interval: no real gain. The answer line is retrieved for only 74 of 998 questions.
- Not shipped.

---

## Fix 3: rule router with model fallback (template (d))

- Python rules answer five families: count, element kind, which simulator, read value, value option.
- A rule returns nothing when it is unsure; the question then goes to the model.
- Rules built from training decks only; ~0.02 s for 2,094 questions.

![h:300](charts/router.png)

---

## Model only vs model + tools: be honest

| | Model only | Model + rules |
| --- | --- | --- |
| Held-out overall | 0.586 | **0.852** |
| Reference overall | 0.574 | **0.828** |
| Write line / completion | 0.993 / 0.414 | unchanged |

- The jump is rules, not a smarter model. The model alone still does what it did.
- Rules match the question generator's phrasings (858 of 861 reference questions); a new phrasing falls back to the model.
- Rules answered 249 of 500 reference questions, all right.

---

## Training and data ablations

| Experiment | Result |
| --- | --- |
| Epochs 1 / 2 / 3 (held-out) | 0.518 / 0.559 / 0.594 |
| Context at test time only vs trained | 0.320 vs 0.349 (completion) |
| Extra synthetic training data | <span class="todo">TODO: numbers from data slice</span> |
| Completion reranking | <span class="todo">TODO: numbers from reranking slice</span> |

---

## Final scores and runtime

| | Overall | MC | Read value | Write line | Completion |
| --- | --- | --- | --- | --- | --- |
| Plain GPT-2 (reference) | 0.025 | 0.000 | 0.000 | 0.000 | 0.099 |
| Shipped now (reference) | 0.828 | 0.992 | 1.000 | 0.943 | 0.375 |
| Shipped now (held-out) | 0.852 | 1.000 | 1.000 | 0.993 | 0.414 |
| Final model | <span class="todo">TODO</span> | | | | |
| Hidden leaderboard | <span class="todo">TODO</span> | | | | |

Run time ~5 min for 500 questions on CPU (limit 30), peak memory 2.0 GB (limit 4). 124.4M parameters.

---

## What didn't work

- Picking the letter directly: stuck at chance (0.25).
- Option scoring alone on element kind and simulator: ~0.3, it prefers generally likely text.
- Retrieval for completion: no gain; the search rarely finds the missing line.
- Retrieved context without training on it: worse (0.320 vs 0.347).
- Completion is still the weakest type (0.41). <span class="todo">TODO: update after reranking slice</span>

---

## Who did what

| Member | What they did | Scripts / experiments |
| --- | --- | --- |
| Jean (JLaFrance3) | Team repo and setup, baseline fine-tune and first submission | `baseline.ipynb`, `submission/predict.py` (PR #1, #2) |
| Max (riatmax) | Retrieval for completion; held-out decks, before/after table, error analysis | `tools/train.py --rag`, `tools/split_decks.py`, `tools/error_report.py` (PR #5, #6) |
| Dan <span class="todo">(TODO: confirm GitHub "Dvitash" is Dan)</span> | MC option scoring; rule router | `predict.py` MC scorer and rules, `tools/check_rules.py` (PR #3, #4, rule-tools) |
| Brandon | <span class="todo">TODO</span> | <span class="todo">TODO</span> |
| Zak | <span class="todo">TODO</span> | <span class="todo">TODO</span> |
