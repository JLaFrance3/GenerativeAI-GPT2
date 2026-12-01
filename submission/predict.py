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
  4. Retrieval for completion questions (only if weights/raw_decks.json exists). LineIndex
     searches the code lines of raw_decks.json for lines like the ones around <MISSING LINE>,
     and add_context() puts the best few in the prompt under "### Context:". Without that file,
     predict behaves exactly as before.

Runs on CPU with no internet. Everything it loads is in weights/.
"""
import collections
import json
import math
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights')
CONTEXT = 1024          # GPT-2 context length
MAX_NEW_TOKENS = 96     # answers are one line
BATCH = 8
CONTEXT_LINES = 5       # retrieved lines per completion question
CONTEXT_TOKENS = 200    # at most this many tokens of retrieved lines
QUERY_WINDOW = 2        # search with this many lines above and below <MISSING LINE>

_tok = None
_model = None
_index = None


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


_WORD = re.compile(r"[a-z_.$][\w.$]*|\d+\.?\d*")


def _words(text):
    return _WORD.findall(text.lower())


class LineIndex:
    """TF-IDF search over the unique code lines of raw_decks.json, in plain Python.

    Kept sparse (word -> list of lines) so it fits easily in the grader's memory.
    Each line remembers which decks it came from, so training can leave out a
    question's own deck (otherwise the search would return the answer itself)."""

    def __init__(self, decks):
        where = {}
        for d in decks:
            for line in d['code'].split('\n'):
                s = ' '.join(line.split())
                if s and not s.startswith(('#', '*', '//')):      # skip blank lines and comments
                    where.setdefault(s, set()).add(d['deck'])
        self.lines = list(where)
        self.decks = [where[s] for s in self.lines]
        n = len(self.lines)
        df = collections.Counter(w for s in self.lines for w in set(_words(s)))
        self.idf = {w: math.log(n / c) for w, c in df.items() if c < 0.2 * n}   # drop very common words
        self.postings = collections.defaultdict(list)
        for i, s in enumerate(self.lines):
            tf = collections.Counter(w for w in _words(s) if w in self.idf)
            norm = math.sqrt(sum((c * self.idf[w]) ** 2 for w, c in tf.items())) or 1.0
            for w, c in tf.items():
                self.postings[w].append((i, c * self.idf[w] / norm))

    def search(self, text, k, exclude_deck=None, skip=()):
        """The k lines most similar to text (cosine of TF-IDF vectors), skipping lines in `skip`
        and lines found only in exclude_deck."""
        scores = collections.Counter()
        for w, c in collections.Counter(_words(text)).items():
            if w in self.idf:
                wq = c * self.idf[w]
                for i, v in self.postings[w]:
                    scores[i] += wq * v
        out = []
        for i, _ in scores.most_common():
            if self.lines[i] in skip or (exclude_deck is not None and self.decks[i] <= {exclude_deck}):
                continue
            out.append(self.lines[i])
            if len(out) == k:
                break
        return out


def completion_query(prompt):
    """The lines around <MISSING LINE> in a completion prompt, or None if it is not one."""
    if '### Input:\n' not in prompt or '\n\n### Response:' not in prompt:
        return None
    body = prompt.split('### Input:\n', 1)[1].rsplit('\n\n### Response:', 1)[0]
    lines = body.split('\n')
    i = next((j for j, line in enumerate(lines) if '<MISSING LINE>' in line), None)
    if i is None:
        return None
    return '\n'.join(lines[max(0, i - QUERY_WINDOW):i] + lines[i + 1:i + 1 + QUERY_WINDOW])


def add_context(tok, prompt, index, exclude_deck=None):
    """prompt with similar lines from other decks under "### Context:", placed before "### Input:".
    Non-completion prompts are returned unchanged. Training passes exclude_deck=the question's deck."""
    query = completion_query(prompt)
    if index is None or query is None:
        return prompt
    body = prompt.split('### Input:\n', 1)[1]
    in_prompt = {' '.join(line.split()) for line in body.split('\n')}   # lines the model already sees
    picked, used = [], 0
    for line in index.search(query, CONTEXT_LINES, exclude_deck, skip=in_prompt):
        cost = len(tok.encode(line + '\n'))
        if used + cost <= CONTEXT_TOKENS:
            picked.append(line)
            used += cost
    if not picked:
        return prompt
    context = '### Context:\nSimilar lines from other decks:\n' + '\n'.join(picked) + '\n\n'
    return prompt.replace('### Input:\n', context + '### Input:\n', 1)


def load_index(path):
    with open(path, encoding='utf-8') as f:
        return LineIndex(json.load(f))


def _load():
    global _tok, _model, _index
    if _model is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        _tok = AutoTokenizer.from_pretrained(WEIGHTS)
        _tok.pad_token = _tok.eos_token
        _model = AutoModelForCausalLM.from_pretrained(WEIGHTS).to(device).eval()
        decks = os.path.join(WEIGHTS, 'raw_decks.json')
        if os.path.exists(decks):
            _index = load_index(decks)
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


def answer_prompts(tok, model, prompts, index=None):
    """One answer per prompt: option scoring for multiple choice, greedy decoding for the rest.
    With an index, completion prompts get retrieved context first.
    The training notebook calls this too, so its scores match the submission."""
    if index is not None:
        prompts = [add_context(tok, p, index) for p in prompts]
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
    return answer_prompts(tok, model, prompts, _index)
