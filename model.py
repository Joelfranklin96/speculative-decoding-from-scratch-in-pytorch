"""
Speculative Decoding from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - make_corpus
import numpy as np

WORDS = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
         "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon",
         "phi", "chi", "psi", "omega", "tensor", "kernel", "cache", "token", "batch", "decode",
         "prefill", "draft", "verify", "accept", "reject", "sample", "layer", "head", "logit", "stream"]

def make_corpus(n_sentences=400, seed=0):
    # TODO: successor table, then sentences from the chain; return one string
    rng = np.random.default_rng(seed)
    hashmap = {}
    for word in WORDS:
        hashmap[word] = rng.choice(len(WORDS), size=3, replace=False)

    ans_string = ""
    for i in range(n_sentences):
        sentence = ""
        last_word = WORDS[rng.integers(len(WORDS))]
        sentence += last_word
        l = rng.integers(5, 10)
        for j in range(l):
            if rng.random() < 0.9:
                last_word = WORDS[hashmap[last_word][rng.integers(3)]]
            else:
                last_word = WORDS[rng.integers(len(WORDS))]
            sentence += " " + last_word
        if i == n_sentences - 1:
            sentence += "."
        else:
            sentence += ". "
        ans_string += sentence
    return ans_string


class CharTokenizer:
    def __init__(self, text):
        # TODO: sorted character set, stoi/itos
        self.itos = list(sorted(set(text)))
        self.stoi = {s : i for i,s in enumerate(self.itos)}

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join([self.itos[i] for i in ids])

    @property
    def vocab(self):
        return len(self.itos)

# Step 2 - TinyGPT
import math
import torch
import torch.nn as nn

class Block(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        # TODO: ln1, ln2, qkv, proj, mlp, n_heads
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.n_heads = n_heads

    def forward(self, x, kv=None):
        # TODO: pre-norm attention with cached k/v and an absolute-position causal mask, then the MLP
        B, T, d = x.shape
        x_norm = self.ln1(x)
        qkv = self.qkv(x_norm)
        d_head = d // self.n_heads
        if kv is None:
            q, k, v = torch.split(qkv, d, dim=-1)
            q = q.reshape(B, T, self.n_heads, d_head).transpose(1, 2)
            k = k.reshape(B, T, self.n_heads, d_head).transpose(1, 2)
            v = v.reshape(B, T, self.n_heads, d_head).transpose(1, 2)
        else:
            q, k_new, v_new = torch.split(qkv, d, dim=-1)
            k_new = k_new.reshape(B, T, self.n_heads, d_head).transpose(1, 2)
            v_new = v_new.reshape(B, T, self.n_heads, d_head).transpose(1, 2)
            k_old, v_old = kv
            k = torch.cat((k_old, k_new), dim=2)
            v = torch.cat((v_old, v_new), dim=2)
            q = q.reshape(B, T, self.n_heads, d_head).transpose(1, 2)
            
        raw_scores = torch.matmul(q, torch.transpose(k, 2, 3))/d_head**0.5
        if kv is None:
            mask = torch.tril(torch.ones(T, T)) == 0
            raw_scores = raw_scores.masked_fill(mask, float('-inf'))
        else:
            a1 = q.shape[2]
            a2 = kv[0].shape[2]
            mask = torch.tril(torch.ones(a1, a1 + a2), diagonal=a2) == 0
            raw_scores = raw_scores.masked_fill(mask, float('-inf'))
        attention_scores = torch.softmax(raw_scores, dim = -1)
        output = torch.matmul(attention_scores, v)
        output = output.transpose(1, 2).reshape(B, T, -1)
        attention_output = self.proj(output)
        layer_one_output = x + attention_output
        layer_two_output = layer_one_output + self.mlp(self.ln2(layer_one_output))
        return (layer_two_output, (k, v))

class TinyGPT(nn.Module):
    def __init__(self, vocab, d, n_layers, n_heads, max_len=512):
        super().__init__()
        # TODO: tok, pos, blocks, ln, head
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, n_heads) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.vocab = vocab
        self.d = d

    def forward(self, idx, cache=None, return_hidden=False):
        # TODO: positions offset by the cached length; return (logits, new_cache[, hidden])
        # idx is a 2-D tensor of shape (B, T)
        new_cache = []
        T = idx.shape[-1]
        if cache is None:
            offset = 0
        else:
            offset = cache[0][0].shape[2]
        x = self.tok(idx) + self.pos(torch.arange(offset, offset + T))
        if cache is None:
            for block in self.blocks:
                (x, (k, v)) = block.forward(x, None)
                new_cache.append((k, v))
        else:
            for i, block in enumerate(self.blocks):
                (x, (k, v)) = block.forward(x, kv=cache[i])
                new_cache.append((k,v))
        hidden = self.ln(x)
        logits = self.head(hidden)

        if return_hidden:
            return logits, new_cache, hidden
        else:
            return logits, new_cache

# Step 3 - train_lm
import torch
import torch.nn as nn

def get_batch(data, batch, seq_len, gen):
    # TODO: random offsets; x and y shifted by one
    ids = torch.randint(0, len(data) - seq_len - 1, (batch, ), generator=gen)
    x = torch.empty(batch, seq_len, dtype=torch.long)
    y = torch.empty(batch, seq_len, dtype=torch.long)
    for i, id_ in enumerate(ids):
        x[i] = data[id_:id_ + seq_len]
        y[i] = data[id_ + 1:id_ + 1 + seq_len]
    return (x, y)

def train_lm(model, data, steps, lr=3e-3, batch=32, seq_len=64, seed=0):
    # TODO: AdamW, cross-entropy, clip at 1.0, return losses
    gen = torch.Generator(device='cpu').manual_seed(seed)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    for step in range(steps):
        x, y = get_batch(data, batch, seq_len, gen)
        optimizer.zero_grad()
        logits, _ = model(x)
        loss = criterion(logits.reshape(-1, logits.shape[2]), y.reshape(-1))
        losses.append(loss.item())
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return losses

def make_models(seed=0, target_steps=300, draft_steps=300):
    # TODO: corpus, tokenizer, data tensor; target (64, 2, 4) and draft (32, 1, 2); train; eval
    
    corpus = make_corpus(400, seed)
    tok = CharTokenizer(corpus)
    data = torch.tensor(tok.encode(corpus), dtype=torch.long)
    vocab = tok.vocab
    torch.manual_seed(seed)
    target_model = TinyGPT(vocab, 64, 2, 4, max_len=512)
    torch.manual_seed(seed + 1)
    draft_model = TinyGPT(vocab, 32, 1, 2)
    train_lm(target_model, data, target_steps, seed=seed)
    train_lm(draft_model, data, draft_steps, seed=seed)
    target_model.eval()
    draft_model.eval()
    return (tok, data, target_model, draft_model)

# Step 4 - generate
import torch
import torch.nn.functional as F

def sample_from(probs, gen):
    # TODO: multinomial draw as an int
    # probs is a 1-d tensor
    return torch.multinomial(probs, 1, generator=gen).item()

def next_probs(logits_row, temperature):
    # TODO: softmax at temperature, or one-hot argmax at temperature 0
    # logits_row is a 1-d tensor
    if temperature == 0:
        max_id = torch.argmax(logits_row)
        return F.one_hot(max_id, num_classes=len(logits_row)).float()
    else:
        return torch.softmax(logits_row/temperature, dim=-1)


@torch.no_grad()
def generate(model, prompt, n, temperature=1.0, gen=None):
    # TODO: prompt pass, then n sampled tokens through the cache; return (tokens, passes) with passes == n
    tokens = []
    passes = 0
    kv_cache = None
    prompt = prompt.reshape(1, -1)
    while passes < n:
        if passes == 0:
            prompt_ids = prompt
        else:
            prompt_ids = next_id
        logits, cache = model.forward(prompt_ids, kv_cache)
        kv_cache = cache
        last_logit = logits[0, -1, :]
        probs = next_probs(last_logit, temperature)
        next_id = sample_from(probs, gen)
        tokens.append(next_id)
        next_id = torch.tensor([[next_id]])
        passes += 1
    return (tokens, passes)

# Step 5 - draft_tokens
import torch

@torch.no_grad()
def draft_tokens(draft, prefix, gamma, temperature=1.0, gen=None):
    # TODO: gamma sequential samples from the draft; return (ids (gamma,), probs (gamma, vocab))
    count = 0
    draft_ids = torch.empty(0, dtype=torch.long)
    draft_probs = torch.empty((0, draft.vocab), dtype=torch.float32)
    reshaped_prefix = prefix.reshape(1, -1)
    cache = None
    while count < gamma:
        #reshaped_prefix = prefix.reshape(1, -1)
        logits, cache = draft(reshaped_prefix, cache)
        last_logit = logits[0, -1, :]
        probs = next_probs(last_logit, temperature)
        new_token_id = sample_from(probs, gen)
        draft_ids = torch.cat((draft_ids, torch.tensor([new_token_id])), dim=0)
        draft_probs = torch.cat((draft_probs, probs.reshape(1, -1)), dim=0)
        reshaped_prefix = torch.tensor([[new_token_id]])
        count += 1
    return (draft_ids, draft_probs)


def model_draft_fn(draft, temperature=1.0, gen=None):
    # TODO: closure f(prefix, gamma)
    def f(prefix, gamma):
        return draft_tokens(draft, prefix, gamma, temperature, gen)
    return f

# Step 6 - verify_tokens
import torch

def verify_tokens(target_probs, draft_ids, draft_probs, gen=None):
    # TODO: accept with prob min(1, p/q); on first rejection resample from max(0, p - q) and stop;
    # if all accepted, sample a bonus from the last row. Return (tokens, n_accepted).
    # draft_ids - 1-d tensor
    # draft_probs - 2-d tensor
    n_accepted = 0
    tokens = []
    gamma, vocab = draft_probs.shape
    for pos, index in enumerate(draft_ids):
        p = target_probs[pos][index.item()].item()
        q = draft_probs[pos][index.item()].item()
        u = torch.rand((), generator=gen)
        if u < min(1, p/q):
            tokens.append(index.item())
            n_accepted += 1
        else:
            diff = target_probs[pos] - draft_probs[pos]
            probs = torch.where(diff > 0, diff, 0)
            probs = probs/(probs.sum())
            replacement_token = sample_from(probs, gen)
            tokens.append(replacement_token)
            break
    if n_accepted == gamma:
        probs = target_probs[gamma]
        bonus_token = sample_from(probs, gen)
        tokens.append(bonus_token)
    
    return (tokens, n_accepted)

# Step 7 - speculative_generate
import torch
import torch.nn.functional as F

@torch.no_grad()
def speculative_generate(target, draft_fn, prompt, n, gamma=4, temperature=1.0, gen=None):
    # TODO: rounds of draft -> one target pass -> verify; count target passes; return (tokens[:n], stats)
    total_tokens = 0
    ans_tokens = []
    initial_prompt_len = len(prompt)
    target_passes = 0
    rounds = 0
    examined = 0
    accepted = 0
    while total_tokens < n:
        draft_ids, draft_probs = draft_fn(prompt, gamma)
        new_prompt = torch.cat((prompt, draft_ids), dim=0)
        logits, _ = target(new_prompt.reshape(1, -1))
        logits = logits[0, len(prompt)-1:, :]
        if temperature == 0:
            indices = torch.argmax(logits, dim=-1)
            target_probs = torch.nn.functional.one_hot(indices, num_classes=logits.shape[1]).float()
        else:
            target_probs = torch.softmax(logits / temperature, dim=-1)
        tokens, n_accepted = verify_tokens(target_probs, draft_ids, draft_probs, gen)
        accepted += n_accepted
        if n_accepted == gamma:
            examined += n_accepted
        else:
            examined += n_accepted + 1
        tokens = torch.tensor(tokens)
        prompt = torch.cat((prompt, tokens), dim=0)
        total_tokens += n_accepted + 1
        target_passes += 1
        rounds += 1
    
    final_generated_tokens = prompt[initial_prompt_len:initial_prompt_len + n].tolist()
    drafted = gamma * rounds
    stats = {'target_passes': target_passes, 'rounds': rounds, 'drafted': drafted,
    'examined': examined, 'accepted': accepted}
    return (final_generated_tokens, stats)


def tokens_per_pass(tokens, stats):
    return len(tokens) / stats['target_passes']

def acceptance_rate(stats):
    return stats['accepted'] / stats['examined']

# Step 8 - check_distribution
import torch

@torch.no_grad()
def exact_next_probs(model, prefix, temperature=1.0):
    # prefix is a 1-d tensor
    logits, _ = model(prefix.reshape(1, -1))
    logits = logits[0, -1, :]
    probs = next_probs(logits, temperature)
    return probs

def total_variation(p, q):
    return (0.5 * torch.sum(torch.abs(p - q))).item()

@torch.no_grad()
def first_token_histogram(target, draft, prefix, n_samples, gen, accept_all=False):
    # TODO: n_sa
    hashmap = {}
    sample = 0
    while sample < n_samples:
        draft_ids, draft_probs = draft_tokens(draft, prefix, gamma=1, gen=gen)
        if accept_all:
            token_id = draft_ids[0].item()
            hashmap[token_id] = hashmap.get(token_id, 0) + 1
        else:
            new_prefix = torch.cat((prefix, draft_ids), dim=0)
            logits, _ = target(new_prefix.reshape(1, -1))
            logits = logits[0, -2:, :]
            vocab = logits.shape[1]
            target_probs = torch.empty(0, vocab)
            for i in range(2):
                logits_row = logits[i, :]
                probs = next_probs(logits_row, temperature=1.0)
                target_probs = torch.cat((target_probs, probs.reshape(1, -1)), dim=0)
            tokens, _ = verify_tokens(target_probs, draft_ids, draft_probs, gen=gen)
            hashmap[tokens[0]] = hashmap.get(tokens[0], 0) + 1

        sample += 1
    
    emp_dist = torch.tensor([hashmap.get(i, 0) / n_samples for i in range(target.vocab)])
    return emp_dist
    

@torch.no_grad()
def hardest_prefix(target, draft, data, length=20, stride=50):
    i = 0
    max_index = i
    max_var = 0
    prefix = data[i:i + length]
    while len(prefix) >= length:
        p = exact_next_probs(target, prefix, temperature=1.0)
        q = exact_next_probs(draft, prefix, temperature=1.0)
        var = total_variation(p, q)
        if var > max_var:
            max_index = i
            max_var = var
        i += stride
        prefix = data[i:i + length]
    return data[max_index:max_index + length]


def check_distribution(target, draft, prefix, n_samples=2000, gen=None):
    # TODO: {'tv_speculative', 'tv_accept_all', 'tv_draft'}
    hashmap = {}

    target_dist = exact_next_probs(target, prefix, temperature=1.0)
    speculative_emp = first_token_histogram(target, draft, prefix, n_samples, gen, accept_all=False)
    hashmap['tv_speculative'] = total_variation(target_dist, speculative_emp)

    accept_all_emp = first_token_histogram(target, draft, prefix, n_samples, gen, accept_all=True)
    hashmap['tv_accept_all'] = total_variation(target_dist, accept_all_emp)

    draft_dist = exact_next_probs(draft, prefix, temperature=1.0)
    hashmap['tv_draft'] = total_variation(target_dist, draft_dist)

    return hashmap

# Step 9 - expected_tokens_per_pass
import torch

def expected_tokens_per_pass(alpha, gamma):
    if alpha == 1:
        return gamma + 1
    return (1 - ((alpha)**(gamma + 1))) / (1-alpha)

def acceptance_by_gamma(target, draft, prompt, n, gammas, gen_seed=0):
    # TODO: gamma -> {'alpha', 'measured', 'formula'}
    ans = {}
    for gamma in gammas:
        g = torch.Generator().manual_seed(gen_seed)
        draft_fn = model_draft_fn(draft, temperature=1.0, gen=g)
        (speculated_tokens, stats) = speculative_generate(target, draft_fn, prompt, n, gamma=gamma, temperature=1.0, gen=g)
        alpha = acceptance_rate(stats)
        ans[gamma] = {'alpha' : alpha, 'measured': tokens_per_pass(speculated_tokens, stats),
        'formula': expected_tokens_per_pass(alpha, gamma)}
    return ans

# Step 10 - NgramModel
import torch

class NgramModel:
    def __init__(self, n, vocab, k=0.1):
        self.n, self.vocab, self.k = n, vocab, k
        self.counts = {}

    def fit(self, ids):
        # TODO: count next tokens per (n-1)-token context
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        l = len(ids)
        for i in range(l - self.n + 1):
            context = tuple(ids[i: i + self.n - 1])
            value = ids[i + self.n - 1]
            self.counts.setdefault(context, {})
            self.counts[context][value] = self.counts[context].get(value, 0) + 1
            self.counts[context]['total'] = self.counts[context].get('total', 0) + 1

    def probs(self, context):
        # TODO: smoothed distribution, uniform when unseen or context too short
        prob = [0 for i in range(self.vocab)]
        if isinstance(context, torch.Tensor):
            context = context.tolist()

        if len(context) < self.n - 1:
            prob = [1/self.vocab for i in range(self.vocab)]
            return torch.tensor(prob)

        context = tuple(context[-(self.n - 1):]) 
        count_hash = self.counts.get(context, {})
        for i in range(self.vocab):
            prob[i] = (count_hash.get(i, 0) + self.k) / ((count_hash.get('total', 0) + (self.k * self.vocab)))
        
        return torch.tensor(prob)



    def draft(self, prefix, gamma, gen=None, greedy=False):
        # TODO: (ids (gamma,), probs (gamma, vocab))
        count = 0
        draft_ids = torch.empty(0, dtype=torch.long)
        draft_probs = torch.empty(0, self.vocab)
        while count < gamma:
            prob = self.probs(prefix)
            if greedy:
                draft_id = torch.argmax(prob)
            else:
                draft_id = torch.tensor(sample_from(prob, gen))
            draft_id = draft_id.unsqueeze(0)
            prefix = torch.cat((prefix, draft_id), dim=-1)
            draft_ids = torch.cat((draft_ids, draft_id), dim=-1)
            draft_probs = torch.cat((draft_probs, prob.reshape(1, -1)), dim=0)
            count += 1
        return (draft_ids, draft_probs)

    def draft_fn(self, gen=None, greedy=False):
        
        def f(prefix, gamma):
            return self.draft(prefix, gamma, gen, greedy)
        return f

# Step 11 - ngram_speculation
import torch

def ngram_speculation(target, ngram, prompt, n, gamma=4, gen=None):
    # prompt is a 1-d tensor
    draft_fn = ngram.draft_fn(gen=gen, greedy=False)
    return speculative_generate(target, draft_fn, 
    prompt, n, gamma, temperature=1.0, gen=gen)


def prompt_lookup_model(prompt, n, vocab):
    ngram_model = NgramModel(n, vocab)
    ngram_model.fit(prompt)
    return ngram_model

def compare_drafters(target, draft, ngram, prompt, n, gamma=4, seed=0):
    # TODO: {'model': tokens_per_pass, 'ngram': tokens_per_pass}
    g1 = torch.Generator().manual_seed(seed)
    generated_tokens_ngram, ngram_stats = ngram_speculation(target, ngram, prompt, n, gamma, g1)
    g2 = torch.Generator().manual_seed(seed)
    draft_fn = model_draft_fn(draft, temperature=1.0, gen=g2)
    generated_tokens_model, model_stats = speculative_generate(target, draft_fn, prompt, n, gamma=gamma, temperature=1.0, gen=g2)

    ngram_tokens_per_pass = tokens_per_pass(generated_tokens_ngram, ngram_stats)
    model_tokens_per_pass = tokens_per_pass(generated_tokens_model, model_stats)

    return {'model': model_tokens_per_pass, 'ngram': ngram_tokens_per_pass}

# Step 12 - MedusaHeads
import torch
import torch.nn as nn

class MedusaHeads(nn.Module):
    def __init__(self, d, vocab, k):
        super().__init__()
        # TODO: k heads Linear(d, d) -> SiLU -> Linear(d, vocab)
        self.d = d 
        self.vocab = vocab
        self.k = k
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, vocab)) for _ in range(k)])

    def forward(self, hidden):
        # TODO: stack head outputs -> (k, ..., vocab)
        # hidden is of shape (B, T, d) during training and (B, d) during inference
        # final output is of shape (k, B, T, vocab) during training and (k, B, vocab) during inference
        output = []
        for head in self.heads:
            output.append(head(hidden))
        
        return torch.stack(output, dim=0)


def get_medusa_batch(data, batch, seq_len, k, gen):
    # TODO: x (batch, seq_len); ys (k, batch, seq_len) with ys[j, :, t] = token at t + 2 + j
    # x is of shape (B, T). ys is of shape (k, B, T)
    ids = torch.randint(0, len(data) - seq_len - k - 2, (batch,), generator=gen)
    x = torch.empty(0, seq_len, dtype=torch.long)
    ys = torch.empty((k, 0, seq_len), dtype=torch.long)
    for i in ids:
        new_x = data[i: i + seq_len]
        x = torch.cat((x, new_x.reshape(1, -1)), dim=0)
        y = []
        for j in range(1, k + 1):
            new_y = data[i + 1 + j: i + 1 + j + seq_len]
            y.append(new_y.reshape(1, -1))
        y = torch.stack(y, dim=0)
        ys = torch.cat((ys, y), dim=1)
    return (x, ys)

        
def train_medusa(target, heads, data, steps, lr=3e-3, batch=32, seq_len=64, seed=0):
    # TODO: frozen target hidden states; train heads on mean cross-entropy; return losses
    gen = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(heads.parameters(), lr=lr)
    cache = None
    losses = []
    for step in range(steps):
        x, ys = get_medusa_batch(data, batch, seq_len, heads.k, gen)
        with torch.no_grad():
            logits, _, hidden = target(x, cache, return_hidden=True)
        d, vocab = target.d, target.vocab
        output = heads(hidden)
        loss = nn.functional.cross_entropy(output.reshape(-1, vocab), ys.reshape(-1))
        losses.append(loss.item())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return losses

# Step 13 - medusa_generate
import torch

@torch.no_grad()
def medusa_draft(heads, hidden_row, temperature=1.0, gen=None):
    # TODO: sample one token from each head; (ids (k,), probs (k, vocab))
    output = heads(hidden_row.reshape(1, -1)) # output is of shape (k, 1, vocab)
    draft_ids = torch.empty(0, dtype=torch.long)
    draft_probs = torch.empty(0, heads.vocab)
    for i in range(heads.k):
        probs = next_probs(output[i, 0, :], temperature)
        draft_probs = torch.cat((draft_probs, probs.reshape(1, -1)), dim=0)
        idx = sample_from(probs, gen)
        draft_ids = torch.cat((draft_ids, torch.tensor([idx])), dim=0)
    return (draft_ids, draft_probs)

@torch.no_grad()
def medusa_generate(target, heads, prompt, n, temperature=1.0, gen=None):
    # TODO: one target pass per round; carry ids, x_next and hidden between rounds
    vocab = target.vocab
    k = heads.k
    hidden = None
    initial_l = len(prompt)
    total_tokens_gen = 0
    target_passes = 0
    rounds = 0
    examined = 0
    accepted = 0
    while total_tokens_gen < n:
        l = len(prompt)
        if hidden is None:
            logits, _, hidden = target(prompt.reshape(1, -1), return_hidden=True)
            logits_row = logits[0, -1, :]
            probs = next_probs(logits_row, temperature)
            next_id = sample_from(probs, gen)
            target_passes += 1
        else:
            next_id = verified_tokens[-1]
        
        hidden_row = hidden[0, -1, :]
        draft_ids, draft_probs = medusa_draft(heads, hidden_row, temperature=temperature, gen=gen)
        
        target_prompt = torch.cat((prompt, torch.tensor([next_id]), draft_ids), dim=0)
        logits, _, hidden = target(target_prompt.reshape(1, -1), return_hidden=True)
        target_prompt_l = len(target_prompt)
        target_probs = torch.empty((0, vocab))
        for i in range(l, target_prompt_l):
            logits_row = logits[0, i, :]
            probs_row = next_probs(logits_row, temperature)
            target_probs = torch.cat((target_probs, probs_row.reshape(1, -1)), dim=0)

        verified_tokens, n_accepted = verify_tokens(target_probs, draft_ids, draft_probs, gen=gen)
        verified_tokens = torch.tensor(verified_tokens)

        prompt = torch.cat((prompt, torch.tensor([next_id]), verified_tokens[:-1]), dim=0)
        new_prompt_l = len(prompt)
        hidden = hidden[:, :new_prompt_l, :]
        total_tokens_gen += n_accepted + 1
        target_passes += 1
        rounds += 1
        accepted += n_accepted
        if n_accepted == k:
            examined += n_accepted
        else:
            examined += n_accepted + 1

    drafted = k * rounds
    final_generated_tokens = prompt[initial_l:initial_l + n].tolist()
    stats = {'target_passes': target_passes, 'rounds': rounds, 'drafted': drafted,
    'examined': examined, 'accepted': accepted}
    return (final_generated_tokens, stats)

# Step 14 - speedup_table
import torch

def simulated_speedup(tokens_per_pass, gamma, draft_cost):
    return tokens_per_pass / (1 + (gamma * draft_cost))

def speedup_table(rows, draft_costs):
    output = []
    for row in rows:
        name, tokens, stats, gamma = row
        tpp = tokens_per_pass(tokens, stats)
        c = draft_costs[name]
        s = simulated_speedup(tpp, gamma, c)
        output.append(f"{name:12s} tokens/pass {tpp:5.2f}  draft cost {gamma * c:4.2f}  speedup {s:4.2f}x")
    return output

def best_method(lines):
    best_name = None
    best_speedup = float("-inf")

    for line in lines:
        parts = line.split()
        name = parts[0]
        speedup = float(parts[-1].rstrip("x"))

        if speedup > best_speedup:
            best_speedup = speedup
            best_name = name

    return best_name

def run_all_methods(target, draft, ngram, heads, prompt, n, gamma=4, seed=0):
    # TODO: rows (name, tokens, stats, gamma) for plain, draft-target, ngram, medusa
    
    gen = torch.Generator().manual_seed(seed)
    plain_tokens, passes = generate(target, prompt, n, gen=gen)
    plain_stats = {'target_passes': passes, 'rounds': passes, 'drafted': 0,
    'examined': 0, 'accepted': 0}

    gen = torch.Generator().manual_seed(seed)
    draft_fn = model_draft_fn(draft, gen=gen)
    draft_tokens, draft_stats = speculative_generate(target, draft_fn, prompt, n, gamma=gamma, gen=gen)

    gen = torch.Generator().manual_seed(seed)
    ngram_tokens, ngram_stats = ngram_speculation(target, ngram, prompt, n, gamma=gamma, gen=gen)

    gen = torch.Generator().manual_seed(seed)
    medusa_tokens, medusa_stats = medusa_generate(target, heads, prompt, n, gen=gen)

    rows = [
    ("plain", plain_tokens, plain_stats, 0),
    ("draft-target", draft_tokens, draft_stats, gamma),
    ("ngram", ngram_tokens, ngram_stats, gamma),
    ("medusa", medusa_tokens, medusa_stats, heads.k)]

    return rows

