# Speaker notes

About one minute per slide. Numbers come from PLAN.md and eval_history.csv. Red TODOs on the slides still need numbers or names from the team.

## 1. Teaching GPT-2 small to read and write Silvaco/SPICE code

Hello, we are Jean, Brandon, Zak, Dan and Max. Our project trains GPT-2 small to answer questions about chip simulation code and to write lines of that code. GPT-2 small has 124 million parameters and our version has to run on a CPU. We will show the task, our baseline, the errors we found and the three fixes we tried. Two of the fixes worked and one did not. We finish with our scores, what failed and who did what.

## 2. The task

Engineers describe devices and circuits to simulators in code. The code in this project is for Silvaco and SPICE. Our model gets four types of question about that code. Multiple choice asks things like what kind of element M4 is. Read value asks for a value or a count, for example how many SOLVE statements there are. Write line asks for one line of code from a description. Completion shows code with one line missing and asks for that line. Multiple choice is scored on the exact letter and read value on the number. The two writing types are scored with F1 on the parsed line, so a partly correct line gets partial credit. The grader runs our model on 500 hidden questions, 125 of each type, on a CPU with 4 GB of memory and a 30 minute limit. The overall score is the average of the four types.

## 3. Baseline before and after fine-tuning

Plain GPT-2 scores 0.025 overall, which is almost zero. It has never seen this question format. For the baseline we fine-tuned all the weights on all 14,676 training questions for 2 epochs with a learning rate of 5e-5. The loss is on the answer tokens only, so the model is trained to produce the answer and the prompt does not count. That one run gets 0.53 overall. The chart shows the four types. Writing a line is already easy at 0.94. Multiple choice and completion are the weak types, and most of the later slides are about those two.

## 4. Our own test set and how many epochs to train

The hidden test uses decks the model has not seen, so we wanted a test set like that. We held out 41 of the 411 decks, which is 10 percent. We split by whole deck, so no deck is in both training and test. That gives 1,461 test questions. Then we trained on the remaining decks for 1, 2 and 3 epochs. The overall scores are 0.518, 0.559 and 0.594. The third epoch helps most on counting and completion. Multiple choice and write line stay about the same after the second epoch.

## 5. Error analysis of the fine-tuned model

We read the wrong answers on our held-out set and found five patterns. Multiple choice scored 0.22, below chance, because the model said "A" almost every time. It could not tell element kinds apart. It called C6 a subcircuit when it is a capacitor, and in SPICE the first letter of the name tells you the kind. It mixed up which simulator a snippet is for. It called Victory Device code a SPICE netlist, even though the code has "go atlas" and SOLVE in it. It counted one short, for example 6 when there were 7 LINE statements. On completion it often wrote the right command with the wrong parameters, or a different statement. For several of these the answer is written in the code. That is why we added rules later.

## 6. Fix 1 scores each option's text

The first fix is for multiple choice. We stopped asking the model to write a letter. The model now scores the text of each of the four options as the answer, and we return the letter of the option with the highest score. The chart compares the pickers we tried. On the 500 reference questions, multiple choice went from 0.256 to 0.424, and the overall score went from 0.532 to 0.574. The other three types did not change. One caveat is that we chose this picker using the reference set, so 0.424 is a little optimistic.

## 7. Fix 2, retrieval for completion, did not help

The second fix was for completion, and it did not work. We built a TF-IDF search over 21,567 lines from the raw decks. For each question we searched for lines similar to the code around the missing line and added the top 5 to the prompt as context. In training we left out the question's own deck, so the model could not copy the answer. Trained with that context, completion moved from 0.347 to 0.349. That is a gain of 0.002, which is inside the bootstrap interval, so it is noise. The reason is the search. It finds the answer line for only 74 of 998 questions. Adding context to a model that was not trained with it made things worse, 0.320. We did not ship retrieval.

## 8. Fix 3 is a rule router with model fallback, template (d)

Many questions have the answer written in the code. So before the model runs, Python rules try to answer five families of question. These are counting statements, element kind, which simulator, reading a value, and picking the option that matches a value. If a rule is unsure, it returns nothing and the model answers the question as before. This is the router from template (d). We built the rules from the training decks only, so they did not see our held-out decks. They are fast, about 0.02 seconds for 2,094 questions. The chart shows the score with and without the rules.

## 9. Model only versus model + tools

This slide separates what the model does from what the rules do. On our held-out set the model alone scores 0.586 and the model with rules scores 0.852. On the reference set it is 0.574 and 0.828. All of that jump comes from the rules. The model did not get better, and write line and completion did not change at all. The rules answered 249 of the 500 reference questions and all 249 were right. The limit is that the rules depend on how the question generator phrases its questions. They match 858 of 861 reference questions in those five families. A question with a new phrasing goes to the model, so in that case we would get the model-only score for it.

## 10. Training and data ablations

This table collects our ablations. The first row is the number of epochs. On the held-out set, 1, 2 and 3 epochs give 0.518, 0.559 and 0.594, so more epochs helped up to 3. The second row is retrieved context. Adding it only at test time gives 0.320 on completion, and training with it gives 0.349, so context only works if the model is trained with it. The third row is extra training data: 13,969 completion, counting and read-value questions we cut from the raw decks the same way the course questions are cut. It raised completion from 0.363 to 0.441 on all 998 reference completion questions, and from 0.388 to 0.458 on our held-out decks. The last row is completion reranking: more candidate lines from the code's own patterns, beam search and sampling, and a picker that prefers lines the candidates agree on. It helped the first model, 0.348 to 0.379, but the final model only goes from 0.441 to 0.451, which is within noise. It also makes the run six times slower, so the submission leaves it off.

## 11. Final scores and runtime

This table has our scores by type. Plain GPT-2 gets 0.025 overall on the reference questions. The rules with our first model got 0.828 on the reference questions and 0.852 on our held-out decks. The final model, trained on the extra data, gets 0.852 on the reference questions. Multiple choice and read value are at or near 1.0 because the rules answer them. Completion went from 0.375 to 0.489, and write line dropped a little, from 0.943 to 0.928. The final run takes 63 seconds for 500 questions on our machine. The grader's CPU is about 15 times slower, since plain GPT-2 takes 874 seconds there and 59 seconds on ours, so we expect about 16 minutes, and the limit is 30. Peak memory is 2.0 GB, and the limit is 4. The model has 124.4 million parameters. Fill in the leaderboard score when we have it.

## 12. What didn't work

Here is what did not work. Asking the model for the letter stayed at chance, 0.25. Option scoring by itself got only about 0.3 on element kind and simulator questions, because it prefers text that is likely in general. Rules fixed those. Retrieval for completion gave no gain, because the search rarely finds the missing line. Adding retrieved context to a model that was not trained with it made completion worse, 0.320 compared with 0.347. Completion is still our weakest type at 0.49. Reranking gained 0.031 with the first model but only 0.010 with the final one, which is within noise, and it would take about 110 minutes on the grader, so we turned it off.

## 13. Who did what

Read the table row by row. Jean set up the team repo, ran the baseline fine-tune and made the first submission. Max did retrieval for completion, the held-out decks, the before and after table and the error analysis. Dan did multiple choice option scoring and the rule router. Fill in Brandon and Zak, and confirm Dan's GitHub name. Every member should be able to explain the whole pipeline, which is the fine-tune, option scoring, and rules with model fallback.
