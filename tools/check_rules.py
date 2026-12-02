"""How often the rules in submission/predict.py answer, and how often they are right, per family.

No model is loaded: only rule_answer() runs, so this takes about a second.

    python tools/check_rules.py data/train_questions.json
    python tools/check_rules.py data/test_split.json data/reference_questions.json

For each family: questions, how many a rule answered, and the mean score of those answers
(course score.py). Then the phrasings the rules skipped, and every wrong rule answer.
"""
import argparse
import collections
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'submission'))
import predict  # noqa: E402

RULE_FAMILIES = ('ex_count', 'ex_value', 'mc_element', 'mc_stage', 'mc_value', 'gen_line')


def phrasing(instruction):
    """First line of the instruction with `names` (and, for write-line questions, numbers)
    blanked, to group questions by template."""
    first = re.sub(r'`[^`]*`', '`X`', instruction.split('\n')[0])
    if first.startswith('Write the'):
        first = re.sub(r'(?<![\w.])-?\d[\w.+-]*', 'N', first)
    return first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('questions', nargs='+')
    ap.add_argument('--data-dir', default=os.path.join(REPO, 'data'), help='folder with score.py')
    args = ap.parse_args()
    sys.path.insert(0, args.data_dir)
    from score import score_item

    for path in args.questions:
        with open(path, encoding='utf-8') as f:
            questions = json.load(f)
        stats = collections.defaultdict(lambda: [0, 0, 0.0])
        skipped = collections.Counter()
        wrong = []
        for q in questions:
            if q['family'] not in RULE_FAMILIES:
                continue
            row = stats[q['family']]
            row[0] += 1
            answer = predict.rule_answer(q['prompt'])
            if answer is None:
                skipped[(q['family'], phrasing(q['instruction']))] += 1
                continue
            score = score_item(q, answer)
            row[1] += 1
            row[2] += score
            if score < 1:
                wrong.append((q, answer))

        print(f'## {os.path.basename(path)}\n')
        print('| Family | n | Rule answered | Score when answered |')
        print('| --- | --- | --- | --- |')
        for fam in RULE_FAMILIES:
            n, answered, total = stats[fam]
            if n:
                print(f'| {fam} | {n} | {answered} | {total / answered if answered else 0:.3f} |')
        print('\nSkipped (sent to the model):')
        for (fam, text), n in skipped.most_common():
            print(f'- {fam}, {n}x: {text}')
        print('\nWrong rule answers:')
        for q, answer in wrong:
            print(f'- `{q["id"]}` {phrasing(q["instruction"])} gold `{q["answer"]}`, rule `{answer}`')
        print()


if __name__ == '__main__':
    main()
