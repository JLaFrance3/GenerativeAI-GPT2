"""Measure and tune the completion reranker in submission/predict.py (complete_line).

    python tools/check_complete.py coverage data/train_questions.json
        No model. How often some pattern candidate (pattern_candidates) is the missing line
        (exact), close to it (scorer F1 >= 0.8), and the best F1 among the top k, for several k.

    python tools/check_complete.py dump data/test_split.json runs/cands_0.json --shard 0/4
        With the model (CPU, 4 threads). For each completion question: the greedy line, 8 beam
        lines, 8 sampled lines at temperature 0.7 and 8 at 1.0, the top 20 pattern candidates,
        and every candidate's log-probability and scorer F1. Run shards in parallel.

    python tools/check_complete.py tune data/test_split.json 'runs/cands_*.json' [--valid Q 'GLOB']
        No model. Replays rerank() on the dumped candidates: ablations, then a grid over the
        rerank weights with 2-fold cross-validation by deck, and (with --valid) the same
        weights on another dump.

The dump keeps more candidates than predict uses (8 beams, 8 samples); tune takes the first
BEAMS and SAMPLES of them, so its numbers approximate predict (a 4-beam search is not exactly
the top 4 of an 8-beam search). evaluate.py gives the exact numbers.
"""
import argparse
import glob
import itertools
import json
import os
import sys
import time
import zlib

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'submission'))
import predict as P  # noqa: E402


def completion_questions(path):
    with open(path, encoding='utf-8') as f:
        return [q for q in json.load(f) if q['type'] == 'complete']


def coverage(args):
    from score import score_item
    qs = completion_questions(args.questions)
    ks = (1, 2, 3, 6, 10, 20)
    best = dict.fromkeys(ks, 0.0)
    exact = dict.fromkeys(ks, 0)
    close = dict.fromkeys(ks, 0)
    n_cand = 0
    t = time.time()
    for q in qs:
        lines, m = P.completion_lines(q['prompt'])
        cands = P.pattern_candidates(lines, m, top=max(ks))
        n_cand += len(cands)
        scores = [score_item(q, c) for c, _ in cands]
        for k in ks:
            top = scores[:k]
            best[k] += max(top, default=0.0)
            exact[k] += any(s == 1 for s in top)
            close[k] += any(s >= 0.8 for s in top)
    n = len(qs)
    print(f'{n} completion questions, {n_cand / n:.1f} pattern candidates each, {time.time() - t:.1f} s\n')
    print('| Top k | Exact | F1 >= 0.8 | Best F1 |')
    print('| --- | --- | --- | --- |')
    for k in ks:
        print(f'| {k} | {exact[k] / n:.3f} | {close[k] / n:.3f} | {best[k] / n:.3f} |')


def dump(args):
    import torch
    from score import score_item
    torch.set_num_threads(4)
    shard, n_shards = map(int, args.shard.split('/'))
    qs = completion_questions(args.questions)[shard::n_shards]
    tok, model = P._load()
    rows, t0 = [], time.time()
    for n, q in enumerate(qs):
        p = q['prompt']
        greedy = P._generate(tok, model, [P.fit_prompt(tok, p, P.CONTEXT - P.MAX_NEW_TOKENS)])[0]
        beams = P.model_lines(tok, model, p, beams=8, samples=0)
        s07 = P.model_lines(tok, model, p, beams=0, samples=8, temperature=0.7)
        s10 = P.model_lines(tok, model, p, beams=0, samples=8, temperature=1.0)
        lines, m = P.completion_lines(p)
        pattern = P.pattern_candidates(lines, m, top=20)
        union = list(dict.fromkeys(c for c in [greedy] + beams + s07 + s10 + [x for x, _ in pattern] if c))
        lp = P.response_logprobs(tok, model, p, [tok.encode(c) + [tok.eos_token_id] for c in union])
        rows.append(dict(id=q['id'], deck=q['deck'], gold=q['answer'], greedy=greedy, beams=beams,
                         s07=s07, s10=s10, pattern=pattern, lp=dict(zip(union, lp)),
                         ntok={c: len(tok.encode(c)) + 1 for c in union},
                         score={c: score_item(q, c) for c in union}))
        if n % 20 == 0:
            print(f'{n}/{len(qs)} {time.time() - t0:.0f} s', flush=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(rows, f)
    print(f'done {len(rows)} {time.time() - t0:.0f} s')


def load_dump(questions, pattern):
    prompts = {q['id']: q['prompt'] for q in completion_questions(questions)}
    rows = []
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding='utf-8') as f:
            rows += json.load(f)
    for r in rows:
        r['lines'], r['m'] = P.completion_lines(prompts[r['id']])
    return rows


def replay(r, beams=4, samples=4, temperature=0.7, top=6, votes_w=1.0, greedy_w=0.25, logprob_w=0.1,
           no_copies=True):
    """Scorer F1 of the line rerank() would pick from the dumped candidates of question r."""
    greedy = r['greedy']
    sampled = r['beams'][:beams] + r['s07' if temperature == 0.7 else 's10'][:samples]
    pattern = [tuple(x) for x in r['pattern'][:top]]
    votes = dict(pattern)
    keep = list(dict.fromkeys(c for c in [greedy] + sampled + [x for x, _ in pattern] if c and P.parses(c)))
    if no_copies:
        visible = {' '.join(line.split()) for k, line in enumerate(r['lines']) if k != r['m']}
        keep = [c for c in keep if ' '.join(c.split()) not in visible] or keep
    if not keep:
        return r['score'].get(greedy, 0.0)
    evidence = [P.line_parts(x) for x in [greedy] + sampled]

    def score(c):
        parts = P.line_parts(c)
        consensus = sum(P.line_f1(parts, e) for e in evidence) / len(evidence)
        return (consensus + votes_w * votes.get(c, 0.0) + greedy_w * (c == greedy)
                + logprob_w * r['lp'][c] / r['ntok'][c])
    return r['score'][max(keep, key=score)]


def mean(rows, **kw):
    return sum(replay(r, **kw) for r in rows) / len(rows) if rows else 0.0


def tune(args):
    rows = load_dump(args.questions, args.dump)
    valid = load_dump(*args.valid) if args.valid else []
    shipped = dict(beams=P.BEAMS, samples=P.SAMPLES, temperature=P.TEMPERATURE, top=P.PATTERN_TOP,
                   votes_w=P.VOTE_WEIGHT, greedy_w=P.GREEDY_WEIGHT, logprob_w=P.LOGPROB_WEIGHT)
    greedy = lambda R: sum(r['score'].get(r['greedy'], 0.0) for r in R) / len(R) if R else 0.0  # noqa: E731
    oracle = lambda R: sum(max(r['score'].values()) for r in R) / len(R) if R else 0.0  # noqa: E731
    print(f'{len(rows)} questions' + (f', {len(valid)} in --valid' if valid else '') + '\n')
    print('| Candidates and picker | Tuning set | --valid |')
    print('| --- | --- | --- |')
    print(f'| Greedy line (before) | {greedy(rows):.4f} | {greedy(valid):.4f} |')
    variants = [
        ('Pattern only: greedy + pattern', dict(shipped, beams=0, samples=0)),
        ('Best-of-N only: greedy + beams + samples', dict(shipped, top=0)),
        ('Both (shipped)', shipped),
        ('Both, copies of code lines allowed', dict(shipped, no_copies=False)),
        ('Both, highest total log-prob only', dict(shipped, votes_w=0, greedy_w=0, logprob_w=1e6)),
        ('Both, consensus only', dict(shipped, votes_w=0, greedy_w=0, logprob_w=0)),
    ]
    for name, kw in variants:
        print(f'| {name} | {mean(rows, **kw):.4f} | {mean(valid, **kw):.4f} |')
    print(f'| Oracle: best of all dumped candidates | {oracle(rows):.4f} | {oracle(valid):.4f} |')

    fold = [zlib.crc32(r['deck'].encode()) % 2 for r in rows]
    halves = [[r for r, f in zip(rows, fold) if f == h] for h in (0, 1)]
    grid = []
    for v, g, lp in itertools.product((0, 0.25, 0.5, 1, 2), (0, 0.1, 0.25, 0.5), (0, 0.05, 0.1, 0.2)):
        kw = dict(shipped, votes_w=v, greedy_w=g, logprob_w=lp)
        grid.append(((v, g, lp), mean(rows, **kw), [mean(h, **kw) for h in halves], mean(valid, **kw)))
    grid.sort(key=lambda x: -x[1])
    print('\nRerank weights (VOTE_WEIGHT, GREEDY_WEIGHT, LOGPROB_WEIGHT), best 10 on the tuning set:\n')
    print('| Weights | Tuning set | Half A | Half B | --valid |')
    print('| --- | --- | --- | --- | --- |')
    for w, full, (a, b), val in grid[:10]:
        print(f'| {w} | {full:.4f} | {a:.4f} | {b:.4f} | {val:.4f} |')
    best_a = max(grid, key=lambda x: x[2][0])
    best_b = max(grid, key=lambda x: x[2][1])
    cv = (best_a[2][1] * len(halves[1]) + best_b[2][0] * len(halves[0])) / len(rows)
    print(f'\n2-fold by deck: weights {best_a[0]} (best on A) score {best_a[2][1]:.4f} on B; '
          f'{best_b[0]} (best on B) score {best_b[2][0]:.4f} on A; cross-validated {cv:.4f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default=os.path.join(REPO, 'data'), help='folder with score.py')
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('coverage')
    c.add_argument('questions')
    d = sub.add_parser('dump')
    d.add_argument('questions')
    d.add_argument('out')
    d.add_argument('--shard', default='0/1', help='i/n: every n-th question from the i-th')
    t = sub.add_parser('tune')
    t.add_argument('questions')
    t.add_argument('dump', help='glob of dump files')
    t.add_argument('--valid', nargs=2, metavar=('QUESTIONS', 'DUMP'), help='a second dump to check the weights on')
    args = ap.parse_args()
    sys.path.insert(0, args.data_dir)
    dict(coverage=coverage, dump=dump, tune=tune)[args.cmd](args)


if __name__ == '__main__':
    main()
