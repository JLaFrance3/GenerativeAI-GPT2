# Speaker notes

About one minute per slide. Numbers come from PLAN.md and eval_history.csv. Red TODOs on the slides still need numbers or names from the team.

## 1. Title

We trained GPT-2 small to answer questions about chip simulation code and to write it. Say the team names.

## 2. The task

Engineers describe devices and circuits to simulators in code: Silvaco and SPICE. Our model gets four kinds of question: multiple choice, read a value or count, write one line from a description, and fill in a missing line. The grader runs our model on 500 hidden questions on a CPU, with 4 GB of memory and 30 minutes. The overall score is the average of the four types.

## 3. Baseline

Plain GPT-2 scores almost zero: it has never seen this format. One full fine-tune on all 14,676 training questions, 2 epochs, with the loss on the answer only, gets 0.53. Writing a line is already easy (0.94). Multiple choice and completion are the weak spots.

## 4. Held-out test set and epochs

We held out 41 whole decks, so no deck is in both training and test. That gives 1,461 test questions. Training for 1, 2 and 3 epochs gives 0.52, 0.56 and 0.59. The third epoch helps most on counting and completion.

## 5. Error analysis

Multiple choice was below chance: the model said "A" almost every time. It could not tell element kinds apart, although the first letter of the name tells you (C is a capacitor). It mixed up which simulator a snippet is for. It counted one short. On completion it often wrote the right command with the wrong parameters.

## 6. Fix 1: option scoring

Instead of asking for a letter, we score how likely each option's text is as the answer and pick the best. Multiple choice went from 0.26 to 0.42. One caveat: we picked this scorer on the reference set, so the number is a little optimistic.

## 7. Fix 2: retrieval (did not work)

We searched the raw decks for lines similar to the code around the missing line and put them in the prompt. Trained with that context, completion moved from 0.347 to 0.349, which is noise. The search finds the right line for only 74 of 998 questions. Without training on the context it got worse. We did not ship it.

## 8. Fix 3: rule router

Many questions have the answer written right in the code. So before the model, Python rules try five kinds of question: counting, element kind, which simulator, reading a value, and picking the matching value option. If a rule is not sure, it gives up and the model answers. We built the rules from training decks only. They take a fiftieth of a second for 2,000 questions.

## 9. Model only vs model + tools

Be clear about this: the big jump, 0.59 to 0.85, comes from the rules, not from a better model. Write line and completion did not change at all. The rules depend on how the question generator phrases questions. A new phrasing goes to the model, so we would fall back to the old score, not lower.

## 10. Ablations

Epochs help up to 3. Retrieved context only helps if the model is trained with it. The last two rows are still running: extra synthetic training data and completion reranking. Fill in the numbers before Thursday.

## 11. Final scores and runtime

Right now: 0.83 on the course reference questions and 0.85 on our held-out decks. It runs in about 5 minutes for 500 questions, well under 30, with 2 GB of memory. Fill in the final model and leaderboard score.

## 12. What didn't work

Asking for the letter. Option scoring on questions that need reasoning about the code. Retrieval for completion. Context the model was not trained on. Completion is still our weakest type.

## 13. Who did what

Read the table. Every member should be able to explain the whole pipeline: fine-tune, option scoring, rules with model fallback.
