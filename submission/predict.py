"""Leaderboard submission. The grader imports this file and calls predict(prompts).

Based on the course submission_template/predict.py, with two changes:
  1. fit_prompt() shortens long prompts by cutting lines from the code in the
     Input section, so the instruction and "### Response:" are never cut off.
     The training notebook uses the same function, so training and prediction
     see prompts in the same shape.
  2. Prompts are sorted by length before batching, so batches waste less time on padding.

Runs on CPU with no internet. Everything it loads is in weights/.
"""
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights')
CONTEXT = 1024          # GPT-2 context length
MAX_NEW_TOKENS = 96     # answers are one line
BATCH = 8

_tok = None
_model = None


def fit_prompt(tok, prompt, max_len):
    """Token ids of `prompt`, at most max_len long.

    Short prompts are returned unchanged. For long ones we keep the instruction
    and the "### Response:" marker and drop code lines from the Input section.
    If the input has a <MISSING LINE>, we keep the lines around it; otherwise
    we keep lines from the top.
    """
    ids = tok.encode(prompt)
    if len(ids) <= max_len or '### Input:\n' not in prompt or '\n\n### Response:' not in prompt:
        return ids[-max_len:]
    head, rest = prompt.split('### Input:\n', 1)
    body, tail = rest.rsplit('\n\n### Response:', 1)
    head_ids = tok.encode(head + '### Input:\n')
    tail_ids = tok.encode('\n\n### Response:' + tail)
    budget = max_len - len(head_ids) - len(tail_ids)
    if budget <= 0:
        return ids[-max_len:]

    lines = body.split('\n')
    cost = [len(tok.encode(line + '\n')) for line in lines]
    center = next((i for i, line in enumerate(lines) if '<MISSING LINE>' in line), 0)
    lo, hi, used = center, center, 0       # keep lines[lo:hi]
    while True:                            # grow the window down, then up, one line at a time
        grew = False
        for side in ('down', 'up'):
            j = hi if side == 'down' else lo - 1
            if 0 <= j < len(lines) and used + cost[j] <= budget:
                used += cost[j]
                hi, lo = (hi + 1, lo) if side == 'down' else (hi, lo - 1)
                grew = True
        if not grew:
            break
    body_ids = tok.encode('\n'.join(lines[lo:hi]))
    if hi < len(lines):                    # fill what is left with the start of the next line
        nxt = tok.encode(('\n' if hi > lo else '') + lines[hi])
        body_ids += nxt[:max(0, budget - len(body_ids))]
    return head_ids + body_ids[:budget] + tail_ids


def _load():
    global _tok, _model
    if _model is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        _tok = AutoTokenizer.from_pretrained(WEIGHTS)
        _tok.pad_token = _tok.eos_token
        _model = AutoModelForCausalLM.from_pretrained(WEIGHTS).to(device).eval()
    return _tok, _model


class _StopAtLineEnd(StoppingCriteria):
    """Stop once every answer in the batch has a finished first line (or hit EOS)."""

    def __init__(self, tok, start):
        self.tok, self.start = tok, start

    def __call__(self, input_ids, scores, **kwargs):
        done = []
        for row in input_ids:
            new = row[self.start:]
            text = self.tok.decode(new, skip_special_tokens=True).lstrip()
            done.append('\n' in text or (len(new) > 0 and new[-1].item() == self.tok.eos_token_id))
        return all(done)


def _generate(tok, model, id_lists):
    """Greedy decoding for one batch of token-id lists (left-padded)."""
    n = max(len(ids) for ids in id_lists)
    pad = tok.eos_token_id
    input_ids = torch.tensor([[pad] * (n - len(ids)) + ids for ids in id_lists], device=model.device)
    attn = torch.tensor([[0] * (n - len(ids)) + [1] * len(ids) for ids in id_lists], device=model.device)
    with torch.no_grad():
        out = model.generate(input_ids=input_ids, attention_mask=attn, max_new_tokens=MAX_NEW_TOKENS,
                             do_sample=False, pad_token_id=pad,
                             stopping_criteria=StoppingCriteriaList([_StopAtLineEnd(tok, n)]))
    answers = []
    for row in out:
        text = tok.decode(row[n:], skip_special_tokens=True).strip()
        answers.append(text.split('\n')[0] if text else '')
    return answers


def predict(prompts):
    """prompts: list of full Alpaca-format prompts. Returns one answer string per prompt."""
    tok, model = _load()
    ids = [fit_prompt(tok, p, CONTEXT - MAX_NEW_TOKENS) for p in prompts]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    answers = [''] * len(prompts)
    for k in range(0, len(order), BATCH):
        idx = order[k:k + BATCH]
        for i, a in zip(idx, _generate(tok, model, [ids[i] for i in idx])):
            answers[i] = a
    return answers
