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
  5. Rules before the model (template (d) routing). rule_answer() answers four question
     families in plain Python when the prompt matches a known phrasing and the code gives
     a clear answer: counting (count_statements), element kind (element_kind), which
     simulator (tool_option) and reading a value (read_value, value_option). Anything a rule
     does not match goes to the model as before.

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


def rule_answer(prompt):
    """The router: the answer of the first rule that matches the prompt, or None to ask the model."""
    instruction, code = split_prompt(prompt)
    options = mc_options(prompt)
    if options:
        return (element_kind(instruction, options) or tool_option(instruction, code, options)
                or value_option(instruction, code, options))
    return count_statements(instruction, code) or read_value(instruction, code)


def answer_prompts(tok, model, prompts, index=None):
    """One answer per prompt: a rule if one matches (rule_answer), else option scoring for
    multiple choice and greedy decoding for the rest.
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
    return answers


def predict(prompts):
    """prompts: list of full Alpaca-format prompts. Returns one answer string per prompt."""
    tok, model = _load()
    return answer_prompts(tok, model, prompts, _index)
