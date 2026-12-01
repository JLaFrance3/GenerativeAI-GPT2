"""Build more training questions from raw_decks.json, in the format of train_questions.json.

    python tools/build_extra_data.py                       # writes data/extra_questions.json
    python tools/train.py --out runs/x --heldout --extra data/extra_questions.json
    python tools/build_extra_data.py --all-decks           # for the final model: data/extra_questions_all.json

Three kinds, all with the same instructions and prompt template as the course questions:
  complete_line  one line of a snippet replaced by <MISSING LINE>; the answer is that line
  ex_count       "How many DEPOSIT statements ..." / "How many resistors are in the netlist ..."
  ex_value       "what is the value of `thickness` in the DEPOSIT of oxide?" and similar

How the course questions are made. We found this by matching them against raw_decks.json,
and format_check() measures the match. Each deck is cleaned: continuation lines are joined,
comments, blank lines and GO lines are dropped, and lines are stripped. A question's input
is a run of consecutive cleaned lines of at most 1,000 characters. In completion questions
the missing line is never the first or last of the snippet, and the answer has its
whitespace collapsed. This script draws snippets the same way.

The held-out decks (splits/heldout_decks.json) are left out unless --all-decks is given.
Use --all-decks only for a final model trained on every deck, never for one scored on
data/test_split.json.
Questions whose prompt is already in train_questions.json, or that repeat one made here,
are dropped. The output is the same for the same --seed.
"""
import argparse
import collections
import json
import os
import random
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from split_decks import heldout_decks  # noqa: E402

HEADER = ('Below is an instruction that describes a task. '
          'Write a response that appropriately completes the request.\n\n')
COMPLETE = ('One line of the code below was replaced by <MISSING LINE>. '
            'Write the missing line. Answer with the one line of code only.')
SNIPPET_CHARS = 1000      # longest snippet in the course questions
LONG_LINE = 400           # longer cleaned lines (huge joined .model cards) are left out
ANSWER_CHARS = (9, 160)   # completion answers in the course questions are 9 to 156 characters

# SPICE element letters, as in score.py
SPICE_ELEMENTS = {'m': 'MOSFET', 'r': 'resistor', 'c': 'capacitor', 'v': 'voltage source',
                  'i': 'current source', 'x': 'subcircuit instance', 'l': 'inductor',
                  'd': 'diode', 'q': 'bipolar transistor (BJT)'}
# Silvaco commands that start with an element letter (score.py keeps the same list)
NOT_ELEMENTS = {'deposit', 'etch', 'implant', 'diffuse', 'solve', 'electrode', 'region', 'doping', 'mesh',
                'models', 'material', 'contact', 'method', 'line', 'init', 'go', 'extract', 'save', 'log',
                'load', 'set', 'probe', 'quit', 'output', 'refine', 'strip', 'mobility', 'interface', 'mask',
                'tonyplot', 'structure', 'beam'}
# read-value questions: command -> keys asked, as in the course questions
VALUE_OF = {'DEPOSIT': ('thickness', 'divisions'), 'ETCH': ('thickness',), 'REGION': ('number',),
            'IMPLANT': ('energy', 'dose', 'tilt', 'rotation', 'n.ion'), 'DOPING': ('concentration',),
            'EPITAXY': ('temperature', 'thickness')}
VALUE_FOR_ELECTRODE = {'ELECTRODE': ('number', 'region'), 'CONTACT': ('workfunction',),
                       'SOLVE': ('vfinal', 'vstep')}
TOKEN_RE = re.compile(r'"[^"]*"|\'[^\']*\'|[^\s"\']+(?:(?:"[^"]*"|\'[^\']*\')[^\s"\']*)*')


def make_prompt(instruction, inp):
    return HEADER + f'### Instruction:\n{instruction}\n\n' + (f'### Input:\n{inp}\n\n' if inp else '') + '### Response:\n'


def is_comment(s):
    return s[0] in '#*' or s.startswith('//') or (s[0] == '$' and not s.startswith("$'"))


def clean(code):
    """The deck's code as the course questions show it: one statement per line."""
    out, cont = [], False
    for raw in code.split('\n'):
        line = raw.rstrip()
        if cont:                                   # previous line ended with a backslash
            out[-1] += ' ' + line
            cont = out[-1].endswith('\\')
            if cont:
                out[-1] = out[-1][:-1]
            continue
        s = line.strip()
        if not s:
            continue
        if s.startswith('+') and out:              # SPICE continuation
            out[-1] = out[-1].rstrip() + ' ' + s[1:].strip()
            continue
        out.append(line)
        if line.endswith('\\'):
            cont, out[-1] = True, line[:-1]
    out = [s.strip() for s in out]
    return [s for s in out if s and not is_comment(s) and not re.match(r'go\b', s, re.I) and len(s) <= LONG_LINE]


def norm(s):
    return ' '.join(s.split())


def snippet(lines, start):
    """Consecutive lines from `start`, at most SNIPPET_CHARS characters joined."""
    out, size = [], -1
    for line in lines[start:]:
        if size + 1 + len(line) > SNIPPET_CHARS:
            break
        out.append(line)
        size += 1 + len(line)
    return out


def tokens(line):
    return TOKEN_RE.findall(re.sub(r'\s*=\s*', '=', line.strip()))


def params(line):
    """key=value pairs of a statement (keys lowercased, first one wins)."""
    kv = {}
    for t in tokens(line)[1:]:
        if '=' in t and not t.startswith('='):
            k, v = t.split('=', 1)
            kv.setdefault(k.lower(), v)
    return kv


def element(line):
    """The SPICE element letter of a line, or None."""
    head = line.split()[0].lower()
    if head[0] in SPICE_ELEMENTS and re.match(r'^[a-z]\w*$', head) and head not in NOT_ELEMENTS \
            and len(line.split()) >= 3:
        return head[0]
    return None


def is_netlist(lines):
    """SPICE netlist: most lines are elements or dot commands."""
    spice = sum(1 for s in lines if s.startswith('.') or element(s))
    return spice >= 0.6 * len(lines)


def complete_question(rng, lines):
    cands = [i for i in range(1, len(lines) - 1)
             if ANSWER_CHARS[0] <= len(norm(lines[i])) <= ANSWER_CHARS[1]
             and sum(norm(x) == norm(lines[i]) for x in lines) == 1]
    if not cands:
        return None
    i = rng.choice(cands)
    inp = '\n'.join(lines[:i] + ['<MISSING LINE>'] + lines[i + 1:])
    return 'complete', 'complete_line', COMPLETE, inp, norm(lines[i])


def count_question(rng, lines):
    if is_netlist(lines):
        counts = collections.Counter(element(s) for s in lines if not s.startswith('.'))
        cands = [(f'How many {SPICE_ELEMENTS[e]}s are in the netlist below? Answer with a number only.', n)
                 for e, n in counts.items() if e and 2 <= n <= 9]
    else:
        counts = collections.Counter(s.split()[0].upper() for s in lines)
        cands = [(f'How many {c} statements are in the code below? Answer with a number only.', n)
                 for c, n in counts.items() if 2 <= n <= 9 and re.match(r'^[A-Z][A-Z0-9_.]*$', c)]
    if not cands:
        return None
    ins, n = rng.choice(sorted(cands))
    return 'extract', 'ex_count', ins, '\n'.join(lines), str(n)


def value_question(rng, lines):
    cands = []
    if is_netlist(lines):
        names = collections.Counter(s.split()[0] for s in lines)
        for s in lines:
            name = s.split()[0]
            if element(s) == 'm' and names[name] == 1:
                kv = params(s)
                cands += [(f'element {name}', k, kv[k]) for k in ('w', 'l') if k in kv]
    else:
        seen = collections.Counter()
        found = []
        for s in lines:
            cmd, kv = s.split()[0].upper(), params(s)
            if cmd in VALUE_OF:
                words = s.split()
                qual = kv.get('material', words[1] if cmd == 'IMPLANT' and len(words) > 1 else '').strip('"\'').lower()
                if qual and '=' not in qual:
                    seen[(cmd, 'of', qual)] += 1
                    found += [((cmd, 'of', qual), k, kv[k]) for k in VALUE_OF[cmd] if k in kv]
            if cmd in VALUE_FOR_ELECTRODE and 'name' in kv:
                qual = kv['name'].strip('"\'')
                seen[(cmd, 'for electrode', qual)] += 1
                found += [((cmd, 'for electrode', qual), k, kv[k]) for k in VALUE_FOR_ELECTRODE[cmd] if k in kv]
        cands = [(f'the {c} {rel} {q}', k, v) for (c, rel, q), k, v in found if seen[(c, rel, q)] == 1]
    if not cands:
        return None
    where, key, value = rng.choice(cands)
    ins = f'In the code below, what is the value of `{key}` in {where}? Answer with the value only.'
    return 'extract', 'ex_value', ins, '\n'.join(lines), value


MAKERS = {'complete': complete_question, 'count': count_question, 'value': value_question}


def format_check(train, decks):
    """Share of course completion questions whose input + answer is a run of cleaned deck lines."""
    cleaned = {d: [norm(s) for s in clean(c)] for d, c in decks.items()}
    hit = n = 0
    for q in train:
        if q['type'] != 'complete' or q['deck'] not in cleaned:
            continue
        lines = [norm(s) for s in q['input'].split('\n')]
        k = lines.index('<MISSING LINE>')
        lines[k] = q['answer']
        L = cleaned[q['deck']]
        n += 1
        hit += any(L[i:i + len(lines)] == lines for i in range(len(L) - len(lines) + 1))
    return hit / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default=os.path.join(REPO, 'data'))
    ap.add_argument('--out', default=None, help='default: DATA_DIR/extra_questions.json')
    ap.add_argument('--seed', type=int, default=352)
    ap.add_argument('--complete', type=float, default=0.5,
                    help='new completion questions per cleaned line of each deck')
    ap.add_argument('--count', type=float, default=0.05, help='new counting questions per cleaned line')
    ap.add_argument('--value', type=float, default=0.05, help='new read-value questions per cleaned line')
    ap.add_argument('--all-decks', action='store_true',
                    help='also use the held-out decks (final model only); default output data/extra_questions_all.json')
    args = ap.parse_args()
    out = args.out or os.path.join(args.data_dir, 'extra_questions_all.json' if args.all_decks else 'extra_questions.json')

    with open(os.path.join(args.data_dir, 'train_questions.json'), encoding='utf-8') as f:
        train = json.load(f)
    with open(os.path.join(args.data_dir, 'raw_decks.json'), encoding='utf-8') as f:
        raw = json.load(f)
    assert all(make_prompt(q['instruction'], q['input']) == q['prompt'] for q in train)
    held = set() if args.all_decks else heldout_decks()
    decks = {d['deck']: d['code'] for d in raw if d['deck'] not in held}
    print(f'format check: {format_check(train, decks):.1%} of course completion questions are runs of cleaned deck lines')

    rng = random.Random(args.seed)
    seen = {q['prompt'] for q in train}
    questions, stats = [], collections.Counter()
    with_questions = {q['deck'] for q in train}
    for deck in sorted(decks):
        lines = clean(decks[deck])
        if len(lines) < 3:
            continue
        for kind, rate in (('complete', args.complete), ('count', args.count), ('value', args.value)):
            want = round(rate * len(lines))
            made = tries = 0
            while made < want and tries < 20 * want:
                tries += 1
                q = MAKERS[kind](rng, snippet(lines, rng.randrange(len(lines))))
                if q is None:
                    continue
                qtype, family, ins, inp, answer = q
                prompt = make_prompt(ins, inp)
                if prompt in seen:
                    stats['duplicate'] += 1
                    continue
                seen.add(prompt)
                questions.append(dict(id=f'extra-{len(questions):05d}', deck=deck, type=qtype, family=family,
                                      instruction=ins, input=inp, prompt=prompt, answer=answer))
                made += 1
                stats[(family, 'new deck' if deck not in with_questions else 'course deck')] += 1

    with open(out, 'w', encoding='utf-8') as f:
        json.dump(questions, f)
    n_new = len({q['deck'] for q in questions} - with_questions)
    print(f'{len(decks)} decks used ({len(held)} held out; {n_new} have no course questions); '
          f'{len(questions)} questions -> {out}')
    for family in ('complete_line', 'ex_count', 'ex_value'):
        print(f'  {family:14s} {stats[(family, "course deck")]:6d} from course decks, '
              f'{stats[(family, "new deck")]:5d} from decks without course questions')
    print(f'  dropped {stats["duplicate"]} duplicates')


if __name__ == '__main__':
    main()
