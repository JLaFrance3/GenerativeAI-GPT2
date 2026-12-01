"""Hold out about 10% of the training decks as our own test set (split by deck, never by question).

    python tools/split_decks.py

Writes:
  splits/heldout_decks.json   the held-out deck names (committed, so everyone uses the same split)
  data/train_split.json       training questions from the other decks   (not committed)
  data/test_split.json        every question from the held-out decks    (not committed)

If splits/heldout_decks.json already exists, it is reused and only the data files are
rewritten. Delete it (or pass --new) to draw a new split.

The held-out decks are also in raw_decks.json. Anything built from raw_decks.json (new
training questions, a retrieval index) must leave these decks out, or our test scores
will be too high. heldout_decks() below gives the list.
"""
import argparse
import collections
import json
import os
import random

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT = os.path.join(REPO, 'splits', 'heldout_decks.json')


def heldout_decks():
    """The set of held-out deck names."""
    with open(SPLIT, encoding='utf-8') as f:
        return set(json.load(f)['decks'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default=os.path.join(REPO, 'data'))
    ap.add_argument('--fraction', type=float, default=0.10)
    ap.add_argument('--seed', type=int, default=352)
    ap.add_argument('--new', action='store_true', help='draw a new split even if one exists')
    args = ap.parse_args()

    with open(os.path.join(args.data_dir, 'train_questions.json'), encoding='utf-8') as f:
        train = json.load(f)
    decks = sorted({q['deck'] for q in train})

    if os.path.exists(SPLIT) and not args.new:
        held = heldout_decks()
        print(f'reusing {SPLIT}')
    else:
        held = set(random.Random(args.seed).sample(decks, round(len(decks) * args.fraction)))
        os.makedirs(os.path.dirname(SPLIT), exist_ok=True)
        with open(SPLIT, 'w', encoding='utf-8') as f:
            json.dump({'seed': args.seed, 'fraction': args.fraction, 'decks': sorted(held)}, f, indent=1)
        print(f'wrote {SPLIT}')

    test = [q for q in train if q['deck'] in held]
    rest = [q for q in train if q['deck'] not in held]
    for name, qs in (('train_split.json', rest), ('test_split.json', test)):
        with open(os.path.join(args.data_dir, name), 'w', encoding='utf-8') as f:
            json.dump(qs, f)

    print(f'{len(held)} of {len(decks)} decks held out: {len(test)} test questions, {len(rest)} training questions')
    for name, qs in (('train', rest), ('test', test)):
        c = collections.Counter(q['type'] for q in qs)
        print(f'  {name:5s}', '  '.join(f'{t} {c[t]} ({c[t] / len(qs):.0%})' for t in ('mc', 'extract', 'gen', 'complete')))


if __name__ == '__main__':
    main()
