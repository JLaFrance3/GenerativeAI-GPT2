"""Leaderboard submission. The grader imports this file and calls predict(prompts).

Based on the course submission_template/predict.py, with these changes:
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
  5. Rules before the model (template (d) routing). rule_answer() answers six question
     families in plain Python when the prompt matches a known phrasing and the code gives
     a clear answer: counting (count_statements), element kind (element_kind), which
     simulator (tool_option), reading a value (read_value, value_option) and writing a line
     from the fields the instruction lists (write_line). Anything a rule does not match goes
     to the model as before.
  6. Completion questions can get more candidate lines and a reranker (complete_line): lines
     that continue the pattern of the code around <MISSING LINE> (pattern_candidates), beam
     and sampled lines from the model (model_lines), and rerank() picks one by agreement with
     the model's lines, pattern votes and log-probability, skipping lines already in the code.
     Off in the submission (USE_COMPLETION_RERANK): too slow for the grader.

Runs on CPU with no internet. Everything it loads is in weights/.
"""
import collections
import copy
import json
import math
import os
import re

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList,
                          StoppingCriteria, StoppingCriteriaList)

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


def response_logprobs(tok, model, prompt, responses, chunk=8):
    """Total log-probability of each response (a list of token ids) right after the prompt.

    The prompt is run once. Its cache is copied to the responses, which run as batches of
    `chunk` (so memory stays low on CPU however many responses there are). Logits are kept
    only where they score response tokens."""
    width = max(len(r) for r in responses)
    ctx = fit_prompt(tok, prompt, CONTEXT - width)
    dev = model.device
    pad = tok.eos_token_id
    scores = []
    with torch.no_grad():
        first = model(input_ids=torch.tensor([ctx], device=dev), use_cache=True, logits_to_keep=1)
        for k in range(0, len(responses), chunk):
            part = responses[k:k + chunk]
            n, w = len(part), max(len(r) for r in part)
            cache = first.past_key_values if k + chunk >= len(responses) else copy.deepcopy(first.past_key_values)
            cache.batch_repeat_interleave(n)
            ids = torch.tensor([r + [pad] * (w - len(r)) for r in part], device=dev)
            attn = torch.tensor([[1] * (len(ctx) + len(r)) + [0] * (w - len(r)) for r in part], device=dev)
            rest = model(input_ids=ids[:, :-1], attention_mask=attn[:, :-1], past_key_values=cache).logits \
                if w > 1 else ids.new_zeros((n, 0, first.logits.shape[-1]), dtype=first.logits.dtype)
            # row r, step j predicts part[r][j]: step 0 from the prompt's last logit, step j>0 from rest[:, j-1]
            logits = torch.cat([first.logits[:, -1:].expand(n, -1, -1), rest], dim=1)
            logp = torch.log_softmax(logits.float(), -1).gather(2, ids.unsqueeze(-1)).squeeze(-1)
            scores += (logp * attn[:, len(ctx):].to(logp.dtype)).sum(1).tolist()
    return scores


def pick_option(tok, model, prompt, options):
    """Letter of the option whose text has the highest total log-probability after the prompt
    (response_logprobs; the four options run as one batch)."""
    scores = response_logprobs(tok, model, prompt, [tok.encode(o) for o in options])
    return 'ABCD'[max(range(4), key=scores.__getitem__)]


# ---------------------------------------------------------------------------
# Rules: question families that plain Python answers exactly. Each rule returns
# None when it is not sure, and the question then goes to the model.
# ---------------------------------------------------------------------------

# SPICE element kind by the first letter of the element name, in the option wording.
ELEMENT_KINDS = {
    'r': 'resistor', 'c': 'capacitor', 'l': 'inductor', 'v': 'voltage source',
    'i': 'current source', 'm': 'MOSFET', 'q': 'bipolar transistor (BJT)', 'd': 'diode',
    'x': 'subcircuit instance', 'j': 'JFET', 'k': 'mutual inductance',
    'e': 'voltage-controlled voltage source', 'f': 'current-controlled current source',
    'g': 'voltage-controlled current source', 'h': 'current-controlled voltage source',
}
_KIND_LETTER = {kind.lower(): letter for letter, kind in ELEMENT_KINDS.items()}

# Words that mark a line as one simulator's. A word in no list (save, load, quit, set, if, ...)
# is used by several tools and does not vote.
PROCESS_WORDS = {
    'deposit', 'etch', 'diffuse', 'init', 'implant', 'export', 'strip', 'electrodes',
    'specifymaskpoly', 'mask', 'profile', 'cartesian', 'extract3d', 'etchdepoproperties',
    'lithography', 'topographymodel', 'flux', 'epitaxy', 'oxidize', 'stress', 'impurity',
    'polish', 'anneal', 'setstress', 'stressboundaryconditions',
}
MESH_WORDS = {
    'remesh', 'refine', 'tag', 'merge', 'sphere', 'rotate', 'cuboid', 'info', 'crop', 'field',
    'ellipsoid', 'skeleton', 'join', 'cylinder', 'slice', 'cone', 'cutplane', 'splice',
    'combine', 'paraboloid', 'offset', 'layers', 'quality', 'scale',
}
DEVICE_WORDS = {
    'solve', 'log', 'method', 'models', 'model', 'contact', 'mesh', 'x.mesh', 'y.mesh', 'z.mesh',
    'region', 'doping', 'interface', 'impact', 'output', 'probe', 'beam', 'mobility', 'amos',
    'singleeventupset', 'thermcontact', 'intdefects', 'title', 'lens', 'sdde', 'aesd', 'lx.m',
    'ly.m', 'trap', 'defects', 'tonyplot',
}
# Atlas mixed mode embeds a SPICE circuit between .BEGIN and .END; these directives exist only there.
MIXED_MODE_DIRECTIVES = {'.begin', '.numeric', '.log', '.load', '.nodeset'}
SHARED_WORDS = {
    'save', 'load', 'quit', 'victoryvisual', 'set', 'if', 'if.end', 'l.end', 'loop', 'extract',
    'source', 'else', 'material', 'electrode', 'line', 'mirror', 'assign', 'system', 'structure',
}
GO_TOOLS = {'atlas': 'device', 'victorydevice': 'device', 'victoryprocess': 'process',
            'athena': 'process', 'victorymesh': 'mesh'}
TOOL_OPTIONS = {
    'victory process (fabrication steps)': 'process',
    'victory mesh (meshing a structure)': 'mesh',
    'victory device / atlas (electrical simulation)': 'device',
    'spice circuit netlist': 'spice',
}

_SPICE_NAME = re.compile(r'[a-z]\w*', re.I)
_TOKEN = re.compile(r'"[^"]*"|\'[^\']*\'|[^\s"\']+(?:(?:"[^"]*"|\'[^\']*\')[^\s"\']*)*')
_NUMBER = re.compile(r'^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)(meg|mil|[fpnumkgt])?[a-z]*$', re.I)
_SUFFIX = {'f': 1e-15, 'p': 1e-12, 'n': 1e-9, 'u': 1e-6, 'm': 1e-3, 'k': 1e3, 'meg': 1e6,
           'g': 1e9, 't': 1e12, 'mil': 25.4e-6}

_COUNT_STATEMENTS = re.compile(r'How many (\S+) statements are in the code below\?')
_COUNT_ELEMENTS = re.compile(r'How many (.+?)s are in the netlist below\?')
_ELEMENT_KIND = re.compile(r'what kind of element is `([^`]+)`\?')
_WHICH_TOOL = re.compile(r'Which simulator or tool is the code below written for\?')
_VALUE = re.compile(r'what is the value of `([^`]+)` in '
                    r'(?:the (\S+) (?:of|for electrode|named) (.+?)|element (\S+?))\?')


def split_prompt(prompt):
    """(instruction, code) of an Alpaca prompt; code is '' when there is no Input section."""
    body = prompt.split('### Instruction:', 1)[-1].rsplit('### Response:', 1)[0]
    instruction, _, code = body.partition('### Input:')
    return instruction.strip(), code.strip('\n')


def _statement(line):
    """(command, {key: [values]}, [bare words]) of one code line, lower-cased, in the scorer's
    tokenization: spaces around '=' are dropped and quoted strings stay one token."""
    toks = _TOKEN.findall(re.sub(r'\s*=\s*', '=', line.strip()))
    if not toks:
        return '', {}, []
    kv, words = {}, []
    for t in toks[1:]:
        if '=' in t and not t.startswith('='):
            k, v = t.split('=', 1)
            kv.setdefault(k.lower(), []).append(v)
        else:
            words.append(t.strip('"\'').lower())
    return toks[0].lower(), kv, words


def _is_comment(line):
    s = line.strip()
    return not s or s.startswith(('#', '*', '$', '//')) and not s.startswith("$'")


def _value_key(text):
    """A value as the scorer compares it: a number (SPICE suffixes understood) or lower-case text."""
    s = text.strip().strip('"\'').strip()
    m = _NUMBER.match(s)
    if m:
        v = float(m.group(1)) * (_SUFFIX[m.group(2).lower()] if m.group(2) else 1)
        return float('%.6g' % v)
    return s.lower()


def count_statements(instruction, code):
    """ex_count: "How many SOLVE statements ..." or "How many resistors are in the netlist ...".

    A statement is a line whose first word is the keyword (any case), so comments (# or *)
    and continuation lines (+ or a line that starts with a value) never count. An element is
    a line whose first word is a SPICE name: the kind's letter, then only letters, digits and
    '_' (so `i++;` in embedded JavaScript and `C11=90pF` parameter lines are not capacitors).
    Returns the count as text, or None for another phrasing or a count of 0 (the keyword is
    not in the code, so the question was probably read wrong)."""
    m = _COUNT_STATEMENTS.search(instruction)
    if m:
        word = m.group(1).lower()
        n = sum(1 for line in code.split('\n') if line.split() and line.split()[0].lower() == word)
    else:
        m = _COUNT_ELEMENTS.search(instruction)
        letter = _KIND_LETTER.get(m.group(1).lower()) if m else None
        if letter is None:
            return None
        n = sum(1 for line in code.split('\n')
                if line.split() and line.split()[0][0].lower() == letter
                and _SPICE_NAME.fullmatch(line.split()[0]))
    return str(n) if n else None


def element_kind(instruction, options):
    """mc_element: "what kind of element is `C6`?". In SPICE the first letter of an element's
    name sets its kind (R resistor, C capacitor, M MOSFET, X subcircuit, ...). Returns the
    letter of the option with that kind, or None if no option (or more than one) names it."""
    m = _ELEMENT_KIND.search(instruction)
    kind = ELEMENT_KINDS.get(m.group(1)[0].lower()) if m else None
    if kind is None:
        return None
    hits = [i for i, o in enumerate(options) if o.strip().lower() == kind.lower()]
    return 'ABCD'[hits[0]] if len(hits) == 1 else None


def classify_tool(code):
    """Which simulator a snippet is for: 'process', 'mesh', 'device', 'spice' or None.

    Every line votes by its first word: `go atlas` / `go victoryprocess` (5 votes), Atlas
    mixed-mode directives such as .BEGIN or .NUMERIC (5 votes for device), a word only one
    Silvaco tool uses (DEPOSIT, ETCH, IMPLANT for process; REMESH, REFINE for mesh; SOLVE,
    MODELS, X.MESH for device), and for SPICE any other dot directive (.tran, .model, .end)
    or element line (R1 a b 1k). Words several tools share (SAVE, LOAD, LINE, MATERIAL, ...)
    and assignments (`output = ...` in embedded JavaScript) do not vote. Returns the tool with
    the most votes, or None on a tie or no votes."""
    votes = collections.Counter()
    for line in code.split('\n'):
        toks = line.split()
        if not toks or toks[0][0] in '#*$':
            continue
        word = toks[0].lower()
        if len(toks) > 1 and toks[1].startswith(('=', '+=')):
            continue
        if word == 'go':
            first = toks[1].lower() if len(toks) > 1 else ''
            spaced = ' '.join(toks[1:3]).lower()
            tool = GO_TOOLS.get(first) or GO_TOOLS.get(spaced.replace(' ', ''))
            if spaced.startswith(('victory process', 'victory device', 'victory mesh')):
                tool = {'victory process': 'process',
                        'victory device': 'device',
                        'victory mesh': 'mesh'}[spaced]
            if tool:
                votes[tool] += 5
        elif word in MIXED_MODE_DIRECTIVES:
            votes['device'] += 5
        elif word in SHARED_WORDS:
            continue
        elif word in PROCESS_WORDS:
            votes['process'] += 1
        elif word in MESH_WORDS:
            votes['mesh'] += 1
        elif word in DEVICE_WORDS:
            votes['device'] += 1
        elif word.startswith('.'):
            votes['spice'] += 1
        elif _SPICE_NAME.fullmatch(word) and len(toks) >= 3 and '=' not in toks[1] + toks[2]:
            votes['spice'] += 1
    ranked = votes.most_common(2)
    if not ranked:
        lines = [line.strip() for line in code.splitlines()
                 if line.strip() and not line.strip().startswith(('#', '*', '$', '//'))]
        if lines and all(line.split()[0].lower() == 'set' for line in lines if line.split()):
            return 'mesh'
    if not ranked or len(ranked) == 2 and ranked[0][1] == ranked[1][1]:
        return None
    return ranked[0][0]


def tool_option(instruction, code, options):
    """mc_stage: "Which simulator or tool is the code below written for?". Returns the letter
    of the option that names classify_tool(code), or None."""
    if not _WHICH_TOOL.search(instruction):
        return None
    tool = classify_tool(code)
    hits = [i for i, o in enumerate(options) if tool and TOOL_OPTIONS.get(o.strip().lower()) == tool]
    return 'ABCD'[hits[0]] if len(hits) == 1 else None


def read_value(instruction, code):
    """ex_value: "what is the value of `thickness` in the DEPOSIT of oxide?" (also "... in the
    SOLVE for electrode gate", "... in the REGION named x", "... in element M2").

    Finds the statements with that command that name the material, electrode or region, or
    the SPICE line of that element, and returns the key's value in the first one, as written
    in the code. A statement that names it as a key's value (material=oxide, name=gate) wins
    over one that has it as a bare word (DEPOSIT oxide thickness=0). None if the phrasing is
    another one or no matching statement sets the key."""
    m = _VALUE.search(instruction)
    if not m:
        return None
    key, command, name, element = m.group(1).lower(), m.group(2), m.group(3), m.group(4)
    bare_word_match = None
    for line in code.split('\n'):
        if _is_comment(line):
            continue
        head, kv, words = _statement(line)
        if key not in kv:
            continue
        if element:
            if head == element.lower():
                return kv[key][0]
        elif head == command.lower():
            if name.lower() in {v.strip('"\'').lower() for vs in kv.values() for v in vs}:
                return kv[key][0]
            if bare_word_match is None and name.lower() in words:
                bare_word_match = kv[key][0]
    return bare_word_match


def value_option(instruction, code, options):
    """mc_value: the letter of the one option equal (as the scorer compares values) to
    read_value(), or None."""
    value = read_value(instruction, code)
    if value is None:
        return None
    hits = [i for i, o in enumerate(options) if _value_key(o) == _value_key(value)]
    return 'ABCD'[hits[0]] if len(hits) == 1 else None


# write_line: the field phrasings of "Write the ... statement with: a; b; c." and the part of
# the statement each one becomes, from the gold lines of data/train_split.json. The scorer
# ignores the order of flags and key=value pairs, case, quotes, key aliases (thick, temp,
# conc) and number spelling (1e+14 = 1.0e14), so one spelling per field scores 1.
_GEN_FIELDS = [(re.compile(pattern, re.I), part) for pattern, part in (
    (r'material (\S+)', 'material={}'),
    (r'thickness (\S+) um', 'thickness={}'),
    (r'left\.to (\S+)', 'left.to={}'),
    (r'(\S+) grid divisions', 'divisions={}'),
    (r'conformal', 'conformal'),
    (r'max mode', 'max'),
    (r'dry etch', 'dry'),
    (r'minutes', 'min'),
    (r'seconds', 'sec'),
    (r'hours', 'hour'),
    (r'species (\S+)', '{}'),
    (r'dose (\S+) cm\^-2', 'dose={}'),
    (r'energy (\S+) keV', 'energy={}'),
    (r'tilt (\S+) degrees', 'tilt={}'),
    (r'rotation (\S+) degrees', 'rotation={}'),
    (r'Monte Carlo \(BCA\) model', 'bca'),
    (r'(\S+) simulated ions', 'n.ion={}'),
    (r'(dry|wet) (\w+) ambient', '{}{}'),       # dry O2 ambient becomes dryo2
    (r'(\w+) ambient', '{}'),                   # nitrogen ambient becomes nitrogen
    (r'temperature (\S+) C', 'temperature={}'),
    (r'final temperature (\S+) C', 't.final={}'),
    (r'time (\S+)', 'time={}'),
    (r'(\w+) flow (\S+)', 'f.{}={}'),           # O2 flow 10 becomes f.o2=10
    (r'pressure (\S+) atm', 'pressure={}'),
    (r'electrode (\S+)', 'name={}'),
    (r'(\w+) bias (\S+) V', 'v{}={}'),          # drain bias 0.5 V becomes vdrain=0.5
    (r'final voltage (\S+) V', 'vfinal={}'),
    (r'voltage step (\S+) V', 'vstep={}'),
    (r'start from the previous solution', 'previous'),
    (r'initial \(equilibrium\) solution', 'init'),
    (r'([np])-type', '{}.type'),
    (r'uniform profile', 'uniform'),
    (r'concentration (\S+) cm\^-3', 'concentration={}'),
    (r'region (\S+)', 'region={}'),
    (r'number (\S+)', 'number={}'),
    (r'work function (\S+) eV', 'workfunction={}'),
    (r'([np])\+ polysilicon gate', '{}.poly'),
)]
_END = r'\.(?: Answer.*)?$'
_GEN_STATEMENT = re.compile(r'Write the (?:Victory \w+ )?([A-Z]+)(?: \([^)]*\))? statement with: (.+?)' + _END)
_GEN_SPICE = [(re.compile('Write the SPICE line for ' + pattern + _END), line) for pattern, line in (
    (r'(?:resistor|capacitor|inductor) (\S+) between nodes (\S+) and (\S+) with value (\S+?)', '{} {} {} {}'),
    (r'MOSFET (\S+): drain (\S+), gate (\S+), source (\S+), bulk (\S+), model (\S+?), (\w+=\S+?), (\w+=\S+?)',
     '{} {} {} {} {} {} {} {}'),
    (r'a transient analysis with time step (\S+) and stop time (\S+?)', '.tran {} {}'),
    (r'a DC sweep of source (\S+) from (\S+) to (\S+) in steps of (\S+?)', '.dc {} {} {} {}'),
    (r'an AC analysis with (\S+) points per decade, from (\S+) to (\S+?)', '.ac dec {} {} {}'),
    (r'an AC analysis with (\S+) points per octave, from (\S+) to (\S+?)', '.ac oct {} {} {}'),
)]


def write_line(instruction):
    """gen_line: "Write the SPICE line for resistor R1 between nodes 1 and 2 with value 1k." or
    "Write the Victory Device SOLVE statement with: electrode gate; gate bias 0 V; ...". Every
    field is in the instruction, so the line is built from it. None for an unknown phrasing or
    field."""
    first = instruction.split('\n')[0].strip()
    for pattern, line in _GEN_SPICE:
        m = pattern.match(first)
        if m:
            return line.format(*m.groups())
    m = _GEN_STATEMENT.match(first)
    if not m:
        return None
    parts = [m.group(1)]
    for field in m.group(2).split('; '):
        for pattern, part in _GEN_FIELDS:
            f = pattern.fullmatch(field.strip())
            if f:
                parts.append(part.format(*f.groups()))
                break
        else:
            return None
    return ' '.join(parts)


def rule_answer(prompt):
    """The router: the answer of the first rule that matches the prompt, or None to ask the model."""
    instruction, code = split_prompt(prompt)
    options = mc_options(prompt)
    if options:
        return (element_kind(instruction, options) or tool_option(instruction, code, options)
                or value_option(instruction, code, options))
    return count_statements(instruction, code) or read_value(instruction, code) or write_line(instruction)


# ---------------------------------------------------------------------------
# Completion: candidate lines from the code's own patterns and best-of-N model lines,
# and a reranker that picks one of them (complete_line).
# ---------------------------------------------------------------------------

# Off for the submission. With the final weights the reranker gained only +0.010 on the 998
# reference completion questions (95% interval -0.000 to +0.021) and lost 0.009 on the default
# 500, but made the CPU run 6x slower (73 s -> 442 s on Spark). The grader's CPU is about 15x
# slower than Spark (plain GPT-2: 874 s there against 59 s per 500 here), so 442 s would be
# about 110 min, over the 30-minute limit. Without it, 63-73 s here is about 16-18 min there.
USE_COMPLETION_RERANK = False
PATTERN_WINDOW = 8      # analogies use lines at most this far from <MISSING LINE>
PATTERN_TOP = 6         # pattern candidates kept per question, by votes (0 turns them off)
BEAMS = 4               # beam-search lines per completion question (0 turns beams off)
SAMPLES = 4             # sampled lines per completion question (0 turns sampling off)
TEMPERATURE = 0.7       # sampling temperature
SEED = 352              # sampling seed
VOTE_WEIGHT = 1.0       # rerank(): weight of a pattern candidate's votes
GREEDY_WEIGHT = 0.25    # rerank(): bonus for the greedy line
LOGPROB_WEIGHT = 0.1    # rerank(): weight of the mean log-probability per token

_HEAD = re.compile(r'^\.?[a-z][\w.]*$')
# score.py's tables, used by line_parts() to compare lines the way the scorer does.
_SCORER_ELEMENTS = set('mrcvixldq')
_SCORER_COMMANDS = {'deposit', 'etch', 'implant', 'diffuse', 'solve', 'electrode', 'region', 'doping', 'mesh',
                    'models', 'material', 'contact', 'method', 'line', 'init', 'go', 'extract', 'save', 'log',
                    'load', 'set', 'probe', 'quit', 'output', 'refine', 'strip', 'mobility', 'interface',
                    'mask', 'tonyplot', 'structure', 'beam'}
_SCORER_KEY_ALIAS = {'thick': 'thickness', 'temp': 'temperature', 'num': 'number', 'reg': 'region',
                     'conc': 'concentration', 'charac': 'characteristic', 'x.min': 'x.minimum',
                     'x.max': 'x.maximum', 'y.min': 'y.minimum', 'y.max': 'y.maximum',
                     'z.min': 'z.minimum', 'z.max': 'z.maximum', 'mat': 'material'}
_SCORER_FLAG_ALIAS = {'prev': 'previous', 'n.poly': 'n.polysilicon', 'p.poly': 'p.polysilicon',
                      'minutes': 'min', 'minute': 'min', 'seconds': 'sec', 'second': 'sec', 'hours': 'hour'}
_NUMBER_PIECE = re.compile(r'(?<![\w.])-\d+(?:\.\d+)?|\d+(?:\.\d+)?')


def parses(line):
    """True if the scorer's parse_statement() accepts `line`: not a comment, and the first token
    is a command or element name. A line it rejects scores 0 whatever the gold line is."""
    s = line.strip()
    if _is_comment(s):
        return False
    toks = _TOKEN.findall(re.sub(r'\s*=\s*', '=', s))
    return bool(toks) and bool(_HEAD.match(toks[0].lower()))


def completion_lines(prompt):
    """(stripped code lines, index of <MISSING LINE>) of a completion prompt, or None if the
    prompt has no <MISSING LINE>."""
    _, code = split_prompt(prompt)
    lines = [line.strip() for line in code.split('\n')]
    m = next((i for i, line in enumerate(lines) if line == '<MISSING LINE>'), None)
    return None if m is None else (lines, m)


def _pieces(line):
    """line split into alternating text and number pieces: even indices text, odd numbers.
    Digits inside names count as numbers too, so `anode5` and `NET13` can be stepped."""
    out, pos = [], 0
    for mt in _NUMBER_PIECE.finditer(line):
        out += [line[pos:mt.start()], mt.group()]
        pos = mt.end()
    return out + [line[pos:]]


def _step_number(a, b, c):
    """c + (b - a), written with as many decimals as the inputs use."""
    if a == b:
        return c
    dec = max(len(s.partition('.')[2]) for s in (a, b, c))
    v = float(c) + float(b) - float(a)
    return f'{v:.{dec}f}' if dec else str(int(round(v)))


def _step_text(a, b, c):
    """The text piece x with a : b :: c : x, or None if there is no clear one.
    Same text maps to itself; a changed part of a (after common prefix and suffix) is
    replaced in c when c contains it, so `ne_` : `mob_` :: `ne_x` : `mob_x`."""
    if a == b:
        return c
    if a == c:
        return b
    p = 0
    while p < min(len(a), len(b)) and a[p] == b[p]:
        p += 1
    s = 0
    while s < min(len(a), len(b)) - p and a[-1 - s] == b[-1 - s]:
        s += 1
    old, new = a[p:len(a) - s], b[p:len(b) - s]
    return c.replace(old, new, 1) if old and old in c else None


def analogy(a, b, c):
    """The line x with a : b :: c : x, piece by piece (see _pieces), or None when the three
    lines do not have the same shape. Numbers step by b - a; text changes like a -> b."""
    pa, pb, pc = _pieces(a), _pieces(b), _pieces(c)
    if not len(pa) == len(pb) == len(pc):
        return None
    out = []
    for i, (x, y, z) in enumerate(zip(pa, pb, pc)):
        piece = _step_number(x, y, z) if i % 2 else _step_text(x, y, z)
        if piece is None:
            return None
        out.append(piece)
    return ''.join(out)


def midpoint(a, c):
    """The line halfway between a and c: same text, numbers averaged, or None if the shapes or
    texts differ or a number would not stay whole (`anode5`, `anode7` -> `anode6`)."""
    pa, pc = _pieces(a), _pieces(c)
    if len(pa) != len(pc) or any(x != z for x, z in zip(pa[::2], pc[::2])):
        return None
    out = list(pa)
    for i in range(1, len(pa), 2):
        x, z = pa[i], pc[i]
        if x == z:
            continue
        dec = max(len(x.partition('.')[2]), len(z.partition('.')[2]))
        v = (float(x) + float(z)) / 2
        if not dec and v != int(v):
            return None
        out[i] = f'{v:.{dec}f}' if dec else str(int(v))
    return ''.join(out)


def _line_analogy(a, b, c):
    """analogy() on the lines as written (keeps column spacing, which the model scores better),
    else on the lines with whitespace collapsed (spacing need not line up)."""
    x = analogy(a, b, c)
    return x if x is not None else analogy(' '.join(a.split()), ' '.join(b.split()), ' '.join(c.split()))


def pattern_candidates(lines, m, window=PATTERN_WINDOW, top=PATTERN_TOP):
    """Lines that continue the pattern of the code around <MISSING LINE> (lines[m]), best first.

    Each visible line k near m proposes lines[k] moved by the change between two other lines
    i, j with i - j = m - k, by analogy(): lines[j] : lines[i] :: lines[k] : x. In a run like
    `ELECTRODE number=4 x.min=200`, `number=5 x.min=260`, <MISSING LINE>, the line above
    stepped like the two above it gives `number=6 x.min=320`; in `PROBE ne_10n`,
    `PROBE mob_10n`, <MISSING LINE>, `PROBE mob_20n` the line below changed like the two
    above gives `PROBE ne_20n`. midpoint() of the two neighbours and the neighbours
    themselves are candidates too. A candidate earns one vote per analogy that makes it,
    more for nearer lines; the `top` with most votes are returned, as (line, votes).
    Lines that differ only in spacing count as one candidate."""
    lo, hi = max(0, m - window), min(len(lines), m + window + 1)
    near = [k for k in range(lo, hi) if k != m and parses(lines[k])]
    votes, written = collections.Counter(), {}

    def vote(x, v):
        if x and parses(x):
            key = ' '.join(x.split())
            written.setdefault(key, x)
            votes[key] += v

    for k in near:
        d = m - k
        for j in near:
            i = j + d
            if i != j and i != m and i in near:
                vote(_line_analogy(lines[j], lines[i], lines[k]), 1 / (abs(d) + abs(m - i) + abs(m - j)))
    if m - 1 in near and m + 1 in near:
        vote(midpoint(lines[m - 1], lines[m + 1]) or midpoint(' '.join(lines[m - 1].split()),
                                                              ' '.join(lines[m + 1].split())), 0.5)
    for k in (m - 1, m + 1):
        if k in near:
            vote(lines[k], 0.1)
    return [(written[key], v) for key, v in votes.most_common(top)]


class _BanTokens(LogitsProcessor):
    """Never pick the given tokens. Used to keep generated answers on one line."""

    def __init__(self, ids):
        self.ids = torch.tensor(ids)

    def __call__(self, input_ids, scores):
        scores[:, self.ids.to(scores.device)] = -float('inf')
        return scores


_newline_tokens = None


def newline_tokens(tok):
    """Ids of the tokens whose text contains a line break (computed once)."""
    global _newline_tokens
    if _newline_tokens is None:
        _newline_tokens = [i for i in range(len(tok)) if '\n' in tok.decode([i])]
    return _newline_tokens


def model_lines(tok, model, prompt, beams=BEAMS, samples=SAMPLES, temperature=TEMPERATURE, seed=SEED):
    """Extra answers from the model for one prompt: the `beams` best lines of a beam search, then
    `samples` lines sampled at `temperature`. Line breaks are banned, so each answer ends at EOS
    (as in training). Sampling uses its own seed, so the result does not depend on batching or
    on anything run before. Returns the distinct non-empty beam lines, then the distinct sampled
    lines (a line found by both is in both lists, so it counts twice in rerank's consensus)."""
    ids = torch.tensor([fit_prompt(tok, prompt, CONTEXT - MAX_NEW_TOKENS)], device=model.device)
    common = dict(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_NEW_TOKENS,
                  pad_token_id=tok.eos_token_id,
                  logits_processor=LogitsProcessorList([_BanTokens(newline_tokens(tok))]))
    groups = []
    with torch.no_grad():
        if beams > 1:
            groups.append(model.generate(**common, num_beams=beams, num_return_sequences=beams,
                                         do_sample=False, early_stopping=True))
        if samples:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                groups.append(model.generate(**common, do_sample=True, temperature=temperature, top_k=0,
                                             num_return_sequences=samples))
    out = []
    for rows in groups:
        texts = [tok.decode(row[ids.shape[1]:], skip_special_tokens=True).strip() for row in rows]
        out += [t for i, t in enumerate(texts) if t and t not in texts[:i]]
    return out


def line_parts(line):
    """(command, set of parts) of a line as the scorer compares lines (score.py parse_statement
    and canon_parts, same rules: command, flags, key=value pairs, positional values), or None
    when the scorer cannot parse it."""
    if not parses(line):
        return None
    toks = _TOKEN.findall(re.sub(r'\s*=\s*', '=', line.strip()))
    head = toks[0].lower()
    kv, flags, pos = {}, set(), []
    if head[0] in _SCORER_ELEMENTS and re.match(r'^[a-z]\w*$', head) and head not in _SCORER_COMMANDS:
        cmd = head[0]
        pos.append(head)
        for t in toks[1:]:
            if '=' in t:
                k, v = t.split('=', 1)
                kv[k.lower()] = _value_key(v)
            else:
                pos.append(t.lower())
    else:
        cmd = head
        for t in toks[1:]:
            if '=' in t and not t.startswith('='):
                k, v = t.split('=', 1)
                kv[_SCORER_KEY_ALIAS.get(k.lower(), k.lower())] = _value_key(v)
            elif head.startswith('.'):
                pos.append(_value_key(t.lower()))
            else:
                flags.add(_SCORER_FLAG_ALIAS.get(t.lower(), t.lower()))
    parts = {('cmd', cmd)} | {('flag', f) for f in flags} | {('kv', k, v) for k, v in kv.items()}
    return cmd, frozenset(parts | {('pos', i, p) for i, p in enumerate(pos)})


def line_f1(a, b):
    """The scorer's score for answer a when the gold line is b: 1 for the same parts, else the
    F1 of their parts, 0 if either does not parse or the commands differ. a, b: line_parts()."""
    if a is None or b is None or a[0] != b[0]:
        return 0.0
    if a[1] == b[1]:
        return 1.0
    return 2 * len(a[1] & b[1]) / (len(a[1]) + len(b[1]))


def rerank(tok, model, prompt, greedy, sampled, pattern, visible):
    """Pick the answer to a completion prompt from the greedy line, the model's other lines
    (`sampled`) and the pattern candidates (`pattern`, (line, votes) pairs).

    Lines the scorer cannot parse are dropped. So are copies of a line already in the code
    (`visible`), unless every candidate is one: the missing line is a copy in about 5% of
    questions, while the greedy line is one in about a third, and those score 0.30 against
    0.47. Each remaining candidate c then scores
        consensus(c)                     mean scorer F1 (line_f1) of c against the greedy and
                                         sampled lines, the minimum-Bayes-risk choice
      + VOTE_WEIGHT * votes(c)           pattern votes, 0 for model lines
      + GREEDY_WEIGHT * [c is greedy]
      + LOGPROB_WEIGHT * mean log-prob   per token of c and EOS as the response (response_logprobs)
    and the best is returned. The weights were tuned on our held-out decks (see PLAN.md)."""
    votes = dict(pattern)
    keep, seen = [], set()
    for c in [greedy] + sampled + [line for line, _ in pattern]:
        key = ' '.join(c.split())
        if key not in seen and parses(c):
            seen.add(key)
            keep.append(c)
    fresh = [c for c in keep if ' '.join(c.split()) not in visible]
    keep = fresh or keep
    if len(keep) <= 1:
        return keep[0] if keep else greedy
    evidence = [line_parts(x) for x in [greedy] + sampled]
    ids = [tok.encode(c) + [tok.eos_token_id] for c in keep]
    lp = response_logprobs(tok, model, prompt, ids) if LOGPROB_WEIGHT else [0.0] * len(keep)

    def score(r):
        c, parts = keep[r], line_parts(keep[r])
        consensus = sum(line_f1(parts, e) for e in evidence) / len(evidence)
        return (consensus + VOTE_WEIGHT * votes.get(c, 0.0) + GREEDY_WEIGHT * (c == greedy)
                + LOGPROB_WEIGHT * lp[r] / len(ids[r]))
    return keep[max(range(len(keep)), key=score)]


def complete_line(tok, model, prompt, greedy):
    """Answer to a completion prompt: the greedy line, BEAMS + SAMPLES more lines from the model
    (model_lines) and PATTERN_TOP pattern candidates (pattern_candidates), chosen by rerank().
    Other prompts (no <MISSING LINE>) keep the greedy line."""
    found = completion_lines(prompt)
    if found is None:
        return greedy
    lines, m = found
    pattern = pattern_candidates(lines, m, top=PATTERN_TOP) if PATTERN_TOP else []
    sampled = model_lines(tok, model, prompt, BEAMS, SAMPLES, TEMPERATURE, SEED) if BEAMS or SAMPLES else []
    visible = {' '.join(line.split()) for k, line in enumerate(lines) if k != m}
    return rerank(tok, model, prompt, greedy, sampled, pattern, visible)


def answer_prompts(tok, model, prompts, index=None):
    """One answer per prompt: a rule if one matches (rule_answer), else option scoring for
    multiple choice, greedy decoding for the rest, and with USE_COMPLETION_RERANK the greedy
    completion line reranked against more candidates (complete_line).
    With an index, completion prompts get retrieved context first.
    The training notebook calls this too, so its scores match the submission."""
    answers = [rule_answer(p) for p in prompts]
    if index is not None:
        prompts = [p if a is not None else add_context(tok, p, index) for p, a in zip(prompts, answers)]
    rest = []
    for i, p in enumerate(prompts):
        if answers[i] is not None:
            continue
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
    if USE_COMPLETION_RERANK:
        for i in rest:
            answers[i] = complete_line(tok, model, prompts[i], answers[i])
    return answers


def predict(prompts):
    """prompts: list of full Alpaca-format prompts. Returns one answer string per prompt."""
    tok, model = _load()
    return answer_prompts(tok, model, prompts, _index)
