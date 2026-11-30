"""Leaderboard submission. The grader imports this file and calls predict(prompts).

Based on the course submission_template/predict.py, with three changes:
  1. fit_prompt() shortens long prompts by cutting lines from the code in the
     Input section, so the instruction and "### Response:" are never cut off.
     The training notebook uses the same function, so training and prediction
     see prompts in the same shape.
  2. Prompts are sorted by length before batching, so batches waste less time on padding.
  3. Multiple-choice questions are answered by scoring options, not by generating a letter.
     Generating a letter gives "A" almost every time. Instead, pick_option() asks the model
     how likely each option's text is as the response and returns the letter of the most
     likely one.

Runs on CPU with no internet. Everything it loads is in weights/.
"""
import os
import re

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


_OPTION = re.compile(r'^([A-D])\) (.+)$', re.M)


def mc_options(prompt):
    """The four option texts of a multiple-choice prompt, in A-D order, or None if it is not one."""
    instruction = prompt.split('### Input:')[0].split('### Response:')[0]
    if 'Answer with the letter only' not in instruction:
        return None
    found = dict(_OPTION.findall(instruction))
    if sorted(found) != list('ABCD'):
        return None
    return [found[c] for c in 'ABCD']


def pick_option(tok, model, prompt, options):
    """Letter of the option whose text has the highest total log-probability after the prompt.

    The prompt is run once; its cache is copied to the four options, which run as one batch.
    Logits are kept only where they score option tokens, which keeps memory low on CPU."""
    opts = [tok.encode(o) for o in options]
    width = max(len(o) for o in opts)
    ctx = fit_prompt(tok, prompt, CONTEXT - width)
    dev = model.device
    with torch.no_grad():
        first = model(input_ids=torch.tensor([ctx], device=dev), use_cache=True, logits_to_keep=1)
        cache = first.past_key_values
        cache.batch_repeat_interleave(len(opts))
        pad = tok.eos_token_id
        ids = torch.tensor([o + [pad] * (width - len(o)) for o in opts], device=dev)
        attn = torch.tensor([[1] * (len(ctx) + len(o)) + [0] * (width - len(o)) for o in opts], device=dev)
        rest = model(input_ids=ids[:, :-1], attention_mask=attn[:, :-1], past_key_values=cache).logits \
            if width > 1 else ids.new_zeros((len(opts), 0, first.logits.shape[-1]), dtype=first.logits.dtype)
        # row r, step j predicts opts[r][j]: step 0 from the prompt's last logit, step j>0 from rest[:, j-1]
        logits = torch.cat([first.logits[:, -1:].expand(len(opts), -1, -1), rest], dim=1)
        logp = torch.log_softmax(logits.float(), -1).gather(2, ids.unsqueeze(-1)).squeeze(-1)
    mask = attn[:, len(ctx):].to(logp.dtype)
    scores = (logp * mask).sum(1).tolist()
    return 'ABCD'[max(range(4), key=scores.__getitem__)]


def answer_prompts(tok, model, prompts):
    """One answer per prompt: option scoring for multiple choice, greedy decoding for the rest.
    The training notebook calls this too, so its scores match the submission."""
    answers = [''] * len(prompts)
    rest = []
    for i, p in enumerate(prompts):
        options = mc_options(p)
        if options:
            answers[i] = pick_option(tok, model, p, options)
        else:
            rest.append(i)
    ids = {i: fit_prompt(tok, prompts[i], CONTEXT - MAX_NEW_TOKENS) for i in rest}
    order = sorted(rest, key=lambda i: len(ids[i]))
    for k in range(0, len(order), BATCH):
        idx = order[k:k + BATCH]
        for i, a in zip(idx, _generate(tok, model, [ids[i] for i in idx])):
            answers[i] = a
    return answers


def predict(prompts):
    """prompts: list of full Alpaca-format prompts. Returns one answer string per prompt."""
    tok, model = _load()
    return answer_prompts(tok, model, prompts)
