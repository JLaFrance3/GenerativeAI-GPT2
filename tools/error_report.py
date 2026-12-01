"""Scores per question type and family, side by side for several runs, plus real wrong answers.

Reads the files that evaluate.py writes with --out, for example:

    python tools/run_evaluate.py runs/heldout --questions data/test_split.json --all --out runs/eval_heldout.json
    python tools/error_report.py data/test_split.json plain=runs/eval_heldout_plain.json ours=runs/eval_heldout.json

The first argument is the question file (for the instructions, which the predictions file does not keep).
Each run is NAME=PATH. Wrong answers are shown for the last run. Output is Markdown, ready for PLAN.md.
"""
import argparse
import collections
import json
import random

TYPES = ('mc', 'extract', 'gen', 'complete')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('questions')
    ap.add_argument('runs', nargs='+', help='NAME=PATH to an evaluate.py --out file')
    ap.add_argument('--examples', type=int, default=3, help='wrong answers to show per family')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    with open(args.questions, encoding='utf-8') as f:
        questions = {q['id']: q for q in json.load(f)}
    runs = {}
    for spec in args.runs:
        name, path = spec.split('=', 1)
        with open(path, encoding='utf-8') as f:
            runs[name] = {p['id']: p for p in json.load(f)['predictions']}
    names = list(runs)

    def table(key):
        groups = collections.defaultdict(list)
        for qid, q in questions.items():
            groups[q[key]].append(qid)
        order = sorted(groups, key=lambda g: (TYPES.index(questions[groups[g][0]]['type']), g))
        print(f'| {key.capitalize()} | n | ' + ' | '.join(names) + ' |')
        print('| --- | --- | ' + ' | '.join('---' for _ in names) + ' |')
        for g in order:
            cells = []
            for n in names:
                scores = [runs[n][i]['score'] for i in groups[g] if i in runs[n]]
                cells.append(f'{sum(scores) / len(scores):.3f}' if scores else '-')
            print(f'| {g} | {len(groups[g])} | ' + ' | '.join(cells) + ' |')
        if key == 'type':      # overall = mean of the four type means, like score.py
            cells = []
            for n in names:
                means = []
                for t in TYPES:
                    s = [runs[n][i]['score'] for i in groups.get(t, []) if i in runs[n]]
                    if s:
                        means.append(sum(s) / len(s))
                cells.append(f'**{sum(means) / len(means):.3f}**')
            print(f'| **Overall** | {len(questions)} | ' + ' | '.join(cells) + ' |')
        print()

    table('type')
    table('family')

    last = runs[names[-1]]
    rng = random.Random(args.seed)
    print(f'## Wrong answers ({names[-1]})\n')
    by_family = collections.defaultdict(list)
    for qid, p in last.items():
        if p['score'] < 1:
            by_family[p['family']].append(qid)
    for fam in sorted(by_family, key=lambda f: (TYPES.index(questions[by_family[f][0]]['type']), f)):
        ids = by_family[fam]
        n_fam = sum(1 for q in questions.values() if q['family'] == fam)
        print(f'### {fam}: {len(ids)} of {n_fam} not fully right\n')
        for qid in rng.sample(ids, min(args.examples, len(ids))):
            q, p = questions[qid], last[qid]
            instr = ' '.join(q['instruction'].split())
            print(f'- `{qid}` ({q["deck"]}) {instr[:220]}{"..." if len(instr) > 220 else ""}')
            print(f'  - gold: `{p["gold"]}`')
            print(f'  - ours: `{p["answer"]}` (score {p["score"]:.2f})')
        print()


if __name__ == '__main__':
    main()
