"""Writes baseline.ipynb from the cells below (easier to review than notebook JSON).

    python tools/build_notebook.py
"""
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CELLS = [
('md', r'''# Baseline: fine-tune GPT-2 small on the training questions

This is our first working model, grown from the course `starter.ipynb`:

1. Load the data and look at the four question types.
2. Score plain GPT-2 (the "before" number).
3. Fine-tune all of GPT-2 small on every training question, with the loss on the answer tokens only (as in Chapter 7).
4. Score again (the "after" number) on `reference_questions.json`, whose decks are not in our training data.
5. Save the model into `submission/weights/` and test it with the course `evaluate.py`, the way the grader runs it.

Long prompts are shortened by `fit_prompt()` in `submission/predict.py`, which drops code lines but never the instruction or `### Response:`. Training and prediction use the same function.

Runs on a local GPU or a Colab T4. Training on all questions takes roughly 10 to 15 minutes per epoch on a T4, and much less on a newer GPU.'''),

('md', '## 0. Settings and data\n\nThe course files (`train_questions.json`, `score.py`, `evaluate.py`, ...) are not in the repo. Put them in `data/`, or leave them in `../final_project_data` next to the repo.'),

('code', r'''import os, sys, json, random, time, collections
import torch

DATA_DIR = next(p for p in ['data', '../final_project_data'] if os.path.exists(os.path.join(p, 'score.py')))
sys.path.insert(0, DATA_DIR)          # score.py
sys.path.insert(0, 'submission')      # predict.py: fit_prompt and generation
from score import score_item, summarize
import predict as P

EPOCHS = 2
BATCH = 8            # effective batch size: MICRO examples at a time, ACCUM times per update
MICRO = 2            # small micro-batches keep a 1,024-token batch inside 16 GB (or a T4's 15 GB)
ACCUM = BATCH // MICRO
LR = 5e-5
MAX_LEN = 1024        # GPT-2 context
SEED = 123
QUICK = os.environ.get('QUICK') == '1'   # QUICK=1: a few-minute smoke test on a small sample

random.seed(SEED); torch.manual_seed(SEED)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('data:', os.path.abspath(DATA_DIR), '| device:', device)

train = json.load(open(os.path.join(DATA_DIR, 'train_questions.json'), encoding='utf-8'))
ref = json.load(open(os.path.join(DATA_DIR, 'reference_questions.json'), encoding='utf-8'))
print(len(train), 'training questions |', len(ref), 'reference questions')
print('train:', collections.Counter(q['type'] for q in train))
print('ref:  ', collections.Counter(q['type'] for q in ref))'''),

('md', '## 1. Look at the questions\n\nEvery `prompt` is in the Alpaca format and every `answer` is one line.'),

('code', r'''for t in ['mc', 'extract', 'gen', 'complete']:
    q = next(q for q in ref if q['type'] == t)
    print('=' * 20, t, '=' * 20)
    print(q['prompt'][:700])
    print('ANSWER:', q['answer'])
    print()'''),

('md', '## 2. Before: plain GPT-2\n\n`answer_all` runs the same code as `predict.py` (shorten the prompt, greedy decoding, keep the first line) with whatever model we pass in. We score a balanced sample of reference questions, picked the same way as `evaluate.py` does.'),

('code', r'''from transformers import AutoTokenizer, AutoModelForCausalLM

tok = AutoTokenizer.from_pretrained('gpt2')
tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained('gpt2').to(device)

def answer_all(model, prompts):
    model.eval()
    ids = [P.fit_prompt(tok, p, MAX_LEN - P.MAX_NEW_TOKENS) for p in prompts]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    answers = [''] * len(prompts)
    for k in range(0, len(order), 16):
        idx = order[k:k + 16]
        for i, a in zip(idx, P._generate(tok, model, [ids[i] for i in idx])):
            answers[i] = a
    return answers

def pick(questions, n, seed=0):
    """n questions, the same number of each type (same as evaluate.py)."""
    rng = random.Random(seed)
    out = []
    for t in ('mc', 'extract', 'gen', 'complete'):
        out += rng.sample([q for q in questions if q['type'] == t], n // 4)
    return out

def evaluate(model, questions):
    preds = answer_all(model, [q['prompt'] for q in questions])
    return summarize(questions, {q['id']: p for q, p in zip(questions, preds)}), preds

ref_200 = pick(ref, 40 if QUICK else 200)    # quick check during training
ref_500 = pick(ref, 40 if QUICK else 500)    # the same 500 questions evaluate.py uses by default

t0 = time.time()
before, _ = evaluate(model, ref_500)
print(f'{time.time() - t0:.0f}s', before)'''),

('md', '## 3. Fine-tune on all training questions\n\nThe prompt tokens get label `-100`, so the loss is on the answer (plus the end-of-text token that teaches the model to stop). We use bfloat16 autocast on GPUs that support it, which is faster and changes nothing else.'),

('code', r'''def encode(q):
    a = tok.encode(q['answer']) + [tok.eos_token_id]
    p = P.fit_prompt(tok, q['prompt'], MAX_LEN - len(a))
    return p + a, [-100] * len(p) + a

def collate(batch):
    n = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), n), tok.eos_token_id)
    lab = torch.full((len(batch), n), -100)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for r, (i, l) in enumerate(batch):
        ids[r, :len(i)] = torch.tensor(i); lab[r, :len(l)] = torch.tensor(l); att[r, :len(i)] = 1
    return ids.to(device), att.to(device), lab.to(device)

t0 = time.time()
data = [encode(q) for q in (random.sample(train, 400) if QUICK else train)]
lengths = [len(i) for i, _ in data]
print(f'encoded {len(data)} examples in {time.time() - t0:.0f}s; '
      f'mean length {sum(lengths) / len(lengths):.0f}, max {max(lengths)} tokens')'''),

('code', r'''use_bf16 = device == 'cuda' and torch.cuda.is_bf16_supported()
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)
steps_per_epoch = (len(data) + MICRO - 1) // MICRO     # micro-batches per epoch
history = []

def log(msg):
    """Print, and also append to train_log.txt so a run can be watched from outside the notebook."""
    print(msg)
    with open('train_log.txt', 'a', encoding='utf-8') as f:
        f.write(time.strftime('%H:%M:%S ') + msg + '\n')

t0 = time.time()
for ep in range(EPOCHS):
    model.train()
    random.shuffle(data)
    running = 0.0
    for step in range(steps_per_epoch):
        ids, att, lab = collate(data[step * MICRO:(step + 1) * MICRO])
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_bf16):
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        (loss / ACCUM).backward()                # gradients add up over ACCUM micro-batches
        if (step + 1) % ACCUM == 0 or step + 1 == steps_per_epoch:
            opt.step(); opt.zero_grad()
        running += loss.item()
        if (step + 1) % 400 == 0:
            mem = torch.cuda.max_memory_allocated() / 1e9 if device == 'cuda' else 0
            log(f'epoch {ep + 1} step {step + 1}/{steps_per_epoch} loss {running / 400:.3f} '
                f'({time.time() - t0:.0f}s, peak GPU {mem:.1f} GB)')
            running = 0.0
    res, _ = evaluate(model, ref_200)
    history.append(res)
    log(f'--- after epoch {ep + 1}: ' + str({k: round(v, 3) for k, v in res.items() if k != 'n'}))'''),

('md', '## 4. After: score again\n\nThis is the before/after table for the report, on the same 500 reference questions that `evaluate.py` uses.'),

('code', r'''after, after_preds = evaluate(model, ref_500)
print(f'{"":10s} {"before":>8s} {"after":>8s}')
for k in ['overall', 'mc', 'extract', 'gen', 'complete']:
    print(f'{k:10s} {before.get(k, 0):8.3f} {after.get(k, 0):8.3f}')'''),

('md', 'A few wrong answers per type, to start the error analysis:'),

('code', r'''for t in ['mc', 'extract', 'gen', 'complete']:
    wrong = [(q, p) for q, p in zip(ref_500, after_preds) if q['type'] == t and score_item(q, p) < 1]
    print('=' * 20, t, f'({len(wrong)} not fully right)', '=' * 20)
    for q, p in wrong[:3]:
        print('Q:   ', q['instruction'].split('\n')[0][:150])
        print('gold:', q['answer'])
        print('ours:', p)
        print()'''),

('md', '## 5. Save the submission and test it like the grader\n\n`tools/run_evaluate.py` runs the course `evaluate.py` unchanged (it only adds a fix so it works on Windows). It runs on CPU with 4 threads, like the grader, and reports the run time.'),

('code', r'''model.save_pretrained('submission/weights')
tok.save_pretrained('submission/weights')
print(sorted(os.listdir('submission/weights')))'''),

('code', r'''# 100 questions (25 per type) on CPU. Drop --n 100 for the full 500 that the grader-sized run uses.
!"{sys.executable}" tools/run_evaluate.py submission --n {20 if QUICK else 100}'''),

('code', r'''import shutil
shutil.make_archive('my_submission', 'zip', 'submission')
print('my_submission.zip', os.path.getsize('my_submission.zip') // 1_000_000, 'MB')'''),
]


def to_cell(kind, src):
    lines = src.splitlines(keepends=True)
    if kind == 'md':
        return {'cell_type': 'markdown', 'metadata': {}, 'source': lines}
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': lines}


nb = {'cells': [to_cell(k, s) for k, s in CELLS],
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 5}
with open(os.path.join(REPO, 'baseline.ipynb'), 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print('wrote baseline.ipynb')
