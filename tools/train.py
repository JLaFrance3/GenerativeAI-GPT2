"""Fine-tune GPT-2 small and save a submission folder, as a script.

Same training as baseline.ipynb (all training questions, loss on answer tokens only,
2 epochs, lr 5e-5, effective batch 8), plus an optional retrieval mode:

    python tools/train.py --out runs/base             # baseline, no retrieval
    python tools/train.py --out runs/rag --rag        # completion prompts get retrieved context
    python tools/train.py --out runs/h --heldout      # leave our test decks (splits/heldout_decks.json) out
    python tools/train.py --out runs/x --heldout --extra data/extra_questions.json   # add generated questions

--extra adds questions from tools/build_extra_data.py (same fields as train_questions.json).
With --heldout, any from the held-out decks are dropped.

With --rag, every completion question in training gets similar lines from raw_decks.json
under "### Context:" (predict.add_context). Its own deck is left out of the search,
because every training deck is in raw_decks.json and the search would otherwise return
the answer itself; the hidden test decks are not in raw_decks.json. raw_decks.json is
copied into the submission's weights/, which turns retrieval on in predict.py.

The output folder holds predict.py and weights/, ready for:
    python tools/run_evaluate.py runs/rag
"""
import argparse
import json
import os
import random
import shutil
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'submission'))
import predict as P  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True, help='output folder (gets predict.py and weights/)')
ap.add_argument('--rag', action='store_true', help='train and answer completion questions with retrieved context')
ap.add_argument('--data-dir', default=None, help='course files (default: data/ or ../final_project_data)')
ap.add_argument('--epochs', type=int, default=2)
ap.add_argument('--lr', type=float, default=5e-5)
ap.add_argument('--batch', type=int, default=8, help='effective batch size')
ap.add_argument('--micro', type=int, default=2, help='examples per micro-batch')
ap.add_argument('--seed', type=int, default=123)
ap.add_argument('--quick', action='store_true', help='smoke test: 400 training questions')
ap.add_argument('--heldout', action='store_true',
                help='leave the decks in splits/heldout_decks.json out of training and out of the retrieval index')
ap.add_argument('--save-each-epoch', action='store_true', help='also save OUT/epoch1, OUT/epoch2, ... after each epoch')
ap.add_argument('--extra', nargs='*', default=[], help='more training questions (JSON files), e.g. data/extra_questions.json')
args = ap.parse_args()

data_dir = args.data_dir or next(p for p in [os.path.join(REPO, 'data'), os.path.join(REPO, '..', 'final_project_data')]
                                 if os.path.exists(os.path.join(p, 'score.py')))
sys.path.insert(0, data_dir)
from score import summarize  # noqa: E402

random.seed(args.seed)
torch.manual_seed(args.seed)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
out_weights = os.path.join(args.out, 'weights')
os.makedirs(out_weights, exist_ok=True)
log_path = os.path.join(args.out, 'train_log.txt')


def log(msg):
    print(msg, flush=True)
    with open(log_path, 'a', encoding='utf-8') as f:
        f.write(time.strftime('%H:%M:%S ') + msg + '\n')


def load(name):
    with open(os.path.join(data_dir, name), encoding='utf-8') as f:
        return json.load(f)


train = load('train_questions.json')
ref = load('reference_questions.json')
raw_decks = load('raw_decks.json')
if args.heldout:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from split_decks import heldout_decks  # noqa: E402
    held = heldout_decks()
    train = [q for q in train if q['deck'] not in held]
    raw_decks = [d for d in raw_decks if d['deck'] not in held]   # test decks' lines must not be retrievable
for path in args.extra:
    with open(path, encoding='utf-8') as f:
        extra = json.load(f)
    if args.heldout:
        extra = [q for q in extra if q['deck'] not in held]
    train += extra
    log(f'added {len(extra)} questions from {path}')
index = P.LineIndex(raw_decks) if args.rag else None
log(f'{vars(args)} | device {device} | {len(train)} training questions | '
    f'retrieval index: {len(index.lines) if index else "off"}')

tok = AutoTokenizer.from_pretrained('gpt2')
tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained('gpt2').to(device)


def pick(questions, n, seed=0):
    """n questions, the same number of each type (same as evaluate.py)."""
    rng = random.Random(seed)
    out = []
    for t in ('mc', 'extract', 'gen', 'complete'):
        out += rng.sample([q for q in questions if q['type'] == t], n // 4)
    return out


def evaluate(questions):
    model.eval()
    preds = P.answer_prompts(tok, model, [q['prompt'] for q in questions], index)
    return summarize(questions, {q['id']: p for q, p in zip(questions, preds)})


def encode(q):
    prompt = P.add_context(tok, q['prompt'], index, exclude_deck=q['deck']) if index else q['prompt']
    a = tok.encode(q['answer']) + [tok.eos_token_id]
    p = P.fit_prompt(tok, prompt, P.CONTEXT - len(a))
    return p + a, [-100] * len(p) + a


def collate(batch):
    n = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), n), tok.eos_token_id)
    lab = torch.full((len(batch), n), -100)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for r, (i, lab_r) in enumerate(batch):
        ids[r, :len(i)] = torch.tensor(i)
        lab[r, :len(lab_r)] = torch.tensor(lab_r)
        att[r, :len(i)] = 1
    return ids.to(device), att.to(device), lab.to(device)


def save(folder):
    """A submission folder: predict.py plus weights/ (with raw_decks.json if retrieval is on)."""
    weights = os.path.join(folder, 'weights')
    os.makedirs(weights, exist_ok=True)
    model.save_pretrained(weights)
    tok.save_pretrained(weights)
    shutil.copy(os.path.join(REPO, 'submission', 'predict.py'), folder)
    if args.rag:
        with open(os.path.join(weights, 'raw_decks.json'), 'w', encoding='utf-8') as f:
            json.dump(raw_decks, f)
    log(f'saved {folder}: {sorted(os.listdir(weights))}')


t0 = time.time()
data = [encode(q) for q in (random.sample(train, 400) if args.quick else train)]
log(f'encoded {len(data)} examples in {time.time() - t0:.0f}s, mean length {sum(len(i) for i, _ in data) / len(data):.0f} tokens')

ref_200 = pick(ref, 40 if args.quick else 200)
use_bf16 = device == 'cuda' and torch.cuda.is_bf16_supported()
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
accum = args.batch // args.micro
steps = (len(data) + args.micro - 1) // args.micro
t0 = time.time()
for ep in range(args.epochs):
    model.train()
    random.shuffle(data)
    running = 0.0
    for step in range(steps):
        ids, att, lab = collate(data[step * args.micro:(step + 1) * args.micro])
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_bf16):
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        (loss / accum).backward()
        if (step + 1) % accum == 0 or step + 1 == steps:
            opt.step()
            opt.zero_grad()
        running += loss.item()
        if (step + 1) % 400 == 0:
            log(f'epoch {ep + 1} step {step + 1}/{steps} loss {running / 400:.3f} ({time.time() - t0:.0f}s)')
            running = 0.0
    res = evaluate(ref_200)
    log(f'--- after epoch {ep + 1} (200 reference questions): ' + str({k: round(v, 3) for k, v in res.items() if k != 'n'}))
    if args.save_each_epoch and ep + 1 < args.epochs:
        save(os.path.join(args.out, f'epoch{ep + 1}'))

save(args.out)
