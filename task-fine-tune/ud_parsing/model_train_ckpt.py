import argparse
import csv
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from conllu import parse_incr
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoConfig, AutoModel, PreTrainedTokenizerFast
UDEPRELS = [
    "acl", "advcl", "advmod", "amod", "appos", "aux", "case", "cc", "ccomp", "clf",
    "compound", "conj", "cop", "csubj", "dep", "det", "discourse", "dislocated",
    "expl", "fixed", "flat", "goeswith", "iobj", "list", "mark", "nmod", "nsubj",
    "nummod", "obj", "obl", "orphan", "parataxis", "punct", "reparandum", "root",
    "vocative", "xcomp",
]
rel2id = {r: i for i, r in enumerate(UDEPRELS)}

# Word subsets for evaluation, selected by the gold relation of the dependent.
# CONTENT_RELS is CONTENT_DEPRELS from the official CoNLL 2018 script (conll18_ud_eval.py).
CONTENT_RELS = [
    "nsubj", "obj", "iobj", "csubj", "ccomp", "xcomp", "obl", "vocative", "expl",
    "dislocated", "advcl", "advmod", "discourse", "nmod", "appos", "nummod", "acl",
    "amod", "compound",  "root"
]
CORE_RELS = ["nsubj", "obj", "iobj", "csubj", "ccomp", "xcomp", "root"]
EVAL_SUBSETS = {
    "clas": [rel2id[r] for r in CONTENT_RELS],
    "core": [rel2id[r] for r in CORE_RELS],
}
MAX_LEN = 128


# ============================================================
# Utilities
# ============================================================

def append_csv(file_path, row):
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ============================================================
# 1. Encode: gold syntactic words, natural spacing, no token across a word boundary
#    (same scheme as the POS tagger)
# ============================================================

def word_chunks(sentence):
    """[(syntactic word token, preceding whitespace)] in sentence order.

    Multiword tokens are split into their syntactic words (French du -> "de le"); the parts are
    separated by a space. Other words keep the original whitespace (SpaceAfter).
    Empty nodes (8.1) and MWT range lines are skipped.
    """
    mwt_last, mwt_inner = {}, set()
    for tok in sentence:
        tid = tok["id"]
        if isinstance(tid, tuple) and tid[1] == "-":
            mwt_last[tid[2]] = tok.get("misc") or {}
            mwt_inner.update(range(tid[0], tid[2]))      # all parts except the last
    chunks, space_before = [], ""
    for t in sentence:
        if not isinstance(t["id"], int):
            continue
        chunks.append((t, space_before))
        if t["id"] in mwt_inner:
            space_before = " "
        else:
            misc = mwt_last.get(t["id"], t.get("misc") or {})
            space_before = "" if misc.get("SpaceAfter") == "No" else " "
    return chunks


def _is_metaspace(pre_tok):
    return pre_tok is not None and "Metaspace" in repr(pre_tok)


def chunk_ids(tokenizer, text, first):
    """Token ids for one word, tokenized exactly as it would be inside the running sentence."""
    bt = tokenizer.backend_tokenizer
    if bt.normalizer is not None:
        text = bt.normalizer.normalize_str(text)
    if _is_metaspace(bt.pre_tokenizer):
        piece = text.replace(" ", "▁")
        if first and not piece.startswith("▁") and "never" not in repr(bt.pre_tokenizer):
            piece = "▁" + piece
        pieces = [piece]
    elif bt.pre_tokenizer is not None:
        pieces = [p for p, _ in bt.pre_tokenizer.pre_tokenize_str(text)]
    else:
        pieces = [text]
    return [t.id for p in pieces for t in bt.model.tokenize(p)]


def encode_sentence(sentence, tokenizer, max_length, rel_counter):
    chunks = word_chunks(sentence)
    if not chunks:
        return None
    id2idx = {t["id"]: i for i, (t, _) in enumerate(chunks)}

    # heads as positions in the parser's sequence: 0 = ROOT, word i -> i + 1
    heads, rel_ids = [], []
    for t, _ in chunks:
        h = t["head"]
        if h is None or (h != 0 and h not in id2idx):
            return None
        heads.append(0 if h == 0 else id2idx[h] + 1)
        r = (t["deprel"] or "dep").split(":")[0]
        if r not in rel2id:
            rel_counter[r] += 1
            r = "dep"
        rel_ids.append(rel2id[r])

    input_ids, word_token_idx = [], []
    for k, (t, space) in enumerate(chunks):
        ids = chunk_ids(tokenizer, space + t["form"], first=(k == 0))
        if not ids:
            return None
        input_ids += ids
        word_token_idx.append(len(input_ids) - 1)       # last subword of the word (causal LM)
    if len(input_ids) > max_length:
        return None                                     # never truncate: heads refer to every word

    return {"input_ids": input_ids, "word_token_idx": word_token_idx,
            "heads": heads, "rels": rel_ids}

class DepDataset(Dataset):

    def __init__(self, path, tokenizer, max_length=MAX_LEN):
        self.data = []
        self.skipped = 0
        unknown_rels = Counter()
        with open(path, encoding="utf-8") as f:
            for sentence in tqdm(parse_incr(f), desc=str(path)):
                ex = encode_sentence(sentence, tokenizer, max_length, unknown_rels)
                if ex is None:
                    self.skipped += 1
                else:
                    self.data.append(ex)
        n_words = sum(len(x["heads"]) for x in self.data)
        print(f"{path}: loaded {len(self.data)} sentences ({n_words} words); skipped {self.skipped}")
        if unknown_rels:
            print(f"  non-universal relations mapped to 'dep': {dict(unknown_rels)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]


class DepCollator:

    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        B = len(batch)
        T = max(len(x["input_ids"]) for x in batch)
        W = max(len(x["heads"]) for x in batch)

        input_ids = torch.full((B, T), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((B, T), dtype=torch.long)
        word_token_idx = torch.zeros((B, W), dtype=torch.long)
        word_mask = torch.zeros((B, W), dtype=torch.bool)
        heads = torch.zeros((B, W), dtype=torch.long)
        rels = torch.zeros((B, W), dtype=torch.long)

        for i, ex in enumerate(batch):
            n_tok, n_w = len(ex["input_ids"]), len(ex["heads"])
            input_ids[i, :n_tok] = torch.tensor(ex["input_ids"])
            attention_mask[i, :n_tok] = 1
            word_token_idx[i, :n_w] = torch.tensor(ex["word_token_idx"])
            word_mask[i, :n_w] = True
            heads[i, :n_w] = torch.tensor(ex["heads"])
            rels[i, :n_w] = torch.tensor(ex["rels"])

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "word_token_idx": word_token_idx,
            "word_mask": word_mask,
            "heads": heads,
            "rels": rels,
        }


# ============================================================
# 3. Model
# ============================================================

class MLP(nn.Module):

    def __init__(self, n_in, n_out, dropout=0.33):
        super().__init__()
        self.linear = nn.Linear(n_in, n_out)
        self.activation = nn.LeakyReLU(0.1)
        self.dropout = nn.Dropout(dropout)
        nn.init.orthogonal_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        return self.dropout(self.activation(self.linear(x)))


class Biaffine(nn.Module):
    """s[b, o, i, j] = [x_i; 1]^T W_o [y_j; 1]  (same parameterisation as SuPar)."""

    def __init__(self, n_in, n_out=1, bias_x=True, bias_y=True):
        super().__init__()
        self.n_out, self.bias_x, self.bias_y = n_out, bias_x, bias_y
        self.weight = nn.Parameter(torch.zeros(n_out, n_in + bias_x, n_in + bias_y))

    def forward(self, x, y):
        if self.bias_x:
            x = torch.cat((x, torch.ones_like(x[..., :1])), -1)
        if self.bias_y:
            y = torch.cat((y, torch.ones_like(y[..., :1])), -1)
        s = torch.einsum("bxi,oij,byj->boxy", x, self.weight, y)
        return s.squeeze(1) if self.n_out == 1 else s


class GPT2BiaffineParser(nn.Module):

    def __init__(self, checkpoint, n_rels, revision, random_init=False,
                 n_arc_mlp=500, n_rel_mlp=100, mlp_dropout=0.33):
        super().__init__()

        if random_init:
            self.backbone = AutoModel.from_config(AutoConfig.from_pretrained(checkpoint, revision=revision))
        else:
            self.backbone = AutoModel.from_pretrained(checkpoint, revision=revision)
        hidden = self.backbone.config.hidden_size

        # ---- same word representation as the POS tagger ----
        self.context = nn.LSTM(hidden, hidden // 2, num_layers=1,
                               batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.1)

        # ---- biaffine scorer (Dozat & Manning 2017) ----
        self.root = nn.Parameter(torch.zeros(hidden))
        self.arc_mlp_d = MLP(hidden, n_arc_mlp, mlp_dropout)
        self.arc_mlp_h = MLP(hidden, n_arc_mlp, mlp_dropout)
        self.rel_mlp_d = MLP(hidden, n_rel_mlp, mlp_dropout)
        self.rel_mlp_h = MLP(hidden, n_rel_mlp, mlp_dropout)
        self.arc_attn = Biaffine(n_arc_mlp, bias_x=True, bias_y=False)
        self.rel_attn = Biaffine(n_rel_mlp, n_out=n_rels, bias_x=True, bias_y=True)
        self.criterion = nn.CrossEntropyLoss()

    def head_modules(self):
        return [self.context, self.arc_mlp_d, self.arc_mlp_h,
                self.rel_mlp_d, self.rel_mlp_h, self.arc_attn, self.rel_attn]

    def forward(self, input_ids, attention_mask, word_token_idx, word_mask):
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

        lengths = attention_mask.sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(hidden, lengths, batch_first=True,
                                                   enforce_sorted=False)
        out, _ = self.context(packed)
        hidden, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True,
                                                     total_length=hidden.size(1))

        B, _, H = hidden.shape
        words = torch.gather(hidden, 1, word_token_idx.unsqueeze(-1).expand(-1, -1, H))

        # Prepend ROOT at position 0: [B, W + 1, H]
        x = torch.cat((self.root.expand(B, 1, H), words), 1)
        x = self.dropout(x)
        mask = torch.cat((word_mask.new_ones(B, 1), word_mask), 1)

        # s_arc[b, dependent, head]; s_rel[b, dependent, head, rel]
        s_arc = self.arc_attn(self.arc_mlp_d(x), self.arc_mlp_h(x))
        s_rel = self.rel_attn(self.rel_mlp_d(x), self.rel_mlp_h(x)).permute(0, 2, 3, 1)

        s_arc = s_arc.masked_fill(~mask.unsqueeze(1), -1e9)             # padded heads
        eye = torch.eye(s_arc.size(1), dtype=torch.bool, device=s_arc.device)
        s_arc = s_arc.masked_fill(eye.unsqueeze(0), -1e9)                # no self-loops
        return s_arc, s_rel

    def loss(self, s_arc, s_rel, heads, rels, word_mask):
        s_arc, s_rel = s_arc[:, 1:], s_rel[:, 1:]                      # dependents = words
        s_arc, s_rel = s_arc[word_mask], s_rel[word_mask]
        heads, rels = heads[word_mask], rels[word_mask]
        s_rel = s_rel[torch.arange(len(heads), device=heads.device), heads]
        return self.criterion(s_arc, heads) + self.criterion(s_rel, rels)


# ============================================================
# 4. Tree decoding: Chu-Liu-Edmonds with a single root
#    (scores[d, h] are log-probabilities; position 0 is ROOT)
# ============================================================

def _tarjan(tree):
    n = len(tree)
    indices, lowlinks = -np.ones(n, dtype=int), -np.ones(n, dtype=int)
    onstack = np.zeros(n, dtype=bool)
    stack, counter, cycles = [], [0], []

    def strong_connect(i):
        indices[i] = lowlinks[i] = counter[0]
        counter[0] += 1
        stack.append(i)
        onstack[i] = True
        for j in np.where(tree == i)[0]:
            if indices[j] == -1:
                strong_connect(j)
                lowlinks[i] = min(lowlinks[i], lowlinks[j])
            elif onstack[j]:
                lowlinks[i] = min(lowlinks[i], indices[j])
        if lowlinks[i] == indices[i]:
            cycle = np.zeros(n, dtype=bool)
            while True:
                j = stack.pop()
                onstack[j] = False
                cycle[j] = True
                if j == i:
                    break
            if cycle.sum() > 1:
                cycles.append(cycle)

    for i in range(n):
        if indices[i] == -1:
            strong_connect(i)
    return cycles


def _chu_liu_edmonds(scores):
    scores = scores.copy()
    np.fill_diagonal(scores, -np.inf)
    scores[0] = -np.inf
    scores[0, 0] = 0
    tree = np.argmax(scores, axis=1)
    cycles = _tarjan(tree)
    if not cycles:
        return tree

    cycle = cycles.pop()
    cycle_locs = np.where(cycle)[0]
    cycle_scores = scores[cycle, tree[cycle]]
    cycle_score = cycle_scores.sum()
    noncycle = ~cycle
    noncycle_locs = np.where(noncycle)[0]

    # entering the cycle at node c from head h: replace c's cycle arc
    metanode_head_scores = scores[cycle][:, noncycle] - cycle_scores[:, None] + cycle_score
    metanode_dep_scores = scores[noncycle][:, cycle]
    metanode_heads = np.argmax(metanode_head_scores, axis=0)
    metanode_deps = np.argmax(metanode_dep_scores, axis=1)

    subscores = scores[noncycle][:, noncycle]
    subscores = np.pad(subscores, ((0, 1), (0, 1)), "constant")
    subscores[-1, :-1] = metanode_head_scores[metanode_heads, np.arange(len(noncycle_locs))]
    subscores[:-1, -1] = metanode_dep_scores[np.arange(len(noncycle_locs)), metanode_deps]

    contracted = _chu_liu_edmonds(subscores)
    cycle_head = contracted[-1]
    contracted = contracted[:-1]

    new_tree = -np.ones_like(tree)
    to_noncycle = contracted < len(contracted)
    new_tree[noncycle_locs[to_noncycle]] = noncycle_locs[contracted[to_noncycle]]
    to_cycle = ~to_noncycle
    new_tree[noncycle_locs[to_cycle]] = cycle_locs[metanode_deps[to_cycle]]
    new_tree[cycle_locs] = tree[cycle_locs]
    new_tree[cycle_locs[metanode_heads[cycle_head]]] = noncycle_locs[cycle_head]
    return new_tree


def mst_one_root(scores):
    """scores: [n+1, n+1] log-probs, scores[d, h]. Returns heads (index 0 unused)."""
    scores = scores.astype(np.float64)
    tree = _chu_liu_edmonds(scores)
    roots = np.where(tree[1:] == 0)[0] + 1
    if len(roots) == 1:
        return tree

    best_score, best_tree = -np.inf, tree
    for root in roots:
        s = scores.copy()
        s[1:, 0] = -np.inf
        s[root] = -np.inf
        s[root, 0] = scores[root, 0]
        t = _chu_liu_edmonds(s)
        total = s[np.arange(1, len(t)), t[1:]].sum()
        if total > best_score:
            best_score, best_tree = total, t
    return best_tree


# ============================================================
# 5. Evaluation
# ============================================================

@torch.no_grad()
def evaluate(model, dataloader, device, tree=False):
    model.eval()
    loss_sum, n_words = 0.0, 0
    c = Counter()
    subsets = {k: torch.tensor(v, dtype=torch.long, device=device) for k, v in EVAL_SUBSETS.items()}

    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        heads, rels, word_mask = batch.pop("heads"), batch.pop("rels"), batch["word_mask"]
        s_arc, s_rel = model(**batch)

        n = word_mask.sum().item()
        loss_sum += model.loss(s_arc, s_rel, heads, rels, word_mask).item() * n
        n_words += n

        if tree:
            log_p = s_arc.log_softmax(-1).cpu().numpy()
            lens = word_mask.sum(1).tolist()
            pred_heads = torch.zeros_like(heads)
            for b, L in enumerate(lens):
                t = mst_one_root(log_p[b, :L + 1, :L + 1])
                pred_heads[b, :L] = torch.as_tensor(t[1:], device=heads.device)
        else:
            pred_heads = s_arc[:, 1:].argmax(-1)

        # relation predicted on the predicted head
        rel_scores = s_rel[:, 1:].gather(
            2, pred_heads.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, s_rel.size(-1))
        ).squeeze(2)
        pred_rels = rel_scores.argmax(-1)

        arc_ok = (pred_heads == heads) & word_mask
        rel_ok = arc_ok & (pred_rels == rels)
        c["n"] += n
        c["uas"] += arc_ok.sum().item()
        c["las"] += rel_ok.sum().item()
        for name, ids in subsets.items():
            keep = word_mask & torch.isin(rels, ids)
            c[f"n_{name}"] += keep.sum().item()
            c[f"uas_{name}"] += (arc_ok & keep).sum().item()
            c[f"las_{name}"] += (rel_ok & keep).sum().item()

    div = lambda a, b: a / b if b else 0.0
    out = {"loss": div(loss_sum, n_words),
           "uas": div(c["uas"], c["n"]), "las": div(c["las"], c["n"]), "n": c["n"]}
    for name in EVAL_SUBSETS:
        out[f"uas_{name}"] = div(c[f"uas_{name}"], c[f"n_{name}"])
        out[f"las_{name}"] = div(c[f"las_{name}"], c[f"n_{name}"])
        out[f"n_{name}"] = c[f"n_{name}"]
    return out


METRIC_KEYS = ["uas", "las"] + [f"{m}_{s}" for s in EVAL_SUBSETS for m in ("uas", "las")]
def train(args):
    if args.strategy != "full":
        raise NotImplementedError(f"strategy={args.strategy} not implemented for parsing yet")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_name = args.model_name.rstrip("/").split("/")[-1]
    init = "random" if args.random_init else "pretrained"

    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.model_name)
    if "<pad>" in tokenizer.get_vocab():
        tokenizer.pad_token = "<pad>"
    elif tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer needs a valid pad token.")

    data_dir = Path(args.data_root) / f'fold{args.folder}' / args.language
    train_set = DepDataset(data_dir / "train.conllu", tokenizer)
    dev_set = DepDataset(data_dir / "dev.conllu", tokenizer)
    test_set = DepDataset(data_dir / "test.conllu", tokenizer)
    if test_set.skipped:
        raise RuntimeError(f"{test_set.skipped} test sentences could not be encoded within {MAX_LEN} tokens")

    collator = DepCollator(tokenizer.pad_token_id)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    dev_loader = DataLoader(dev_set, batch_size=args.batch_size, shuffle=False, collate_fn=collator)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, collate_fn=collator)
    # one fine-tuning run per pretraining checkpoint (None = the final model on the main branch)
    revisions = [f'checkpoint-{x}' for x in range(1, 11)]
    for c in revisions:
        set_seed(args.seed)
        ckpt_tag = "final" if c is None else str(c)
        model = GPT2BiaffineParser(args.model_name, len(UDEPRELS),revision=c, random_init=args.random_init).to(device)

        if len(tokenizer) > model.backbone.get_input_embeddings().num_embeddings:
            raise ValueError("Tokenizer vocabulary is larger than the checkpoint's embedding matrix.")

        head_params = [p for m in model.head_modules() for p in m.parameters()] + [model.root]
        head_ids = {id(p) for p in head_params}
        backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
        optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": args.lr},
            {"params": head_params, "lr": args.head_lr},
        ], weight_decay=0.01)

        best_loss, best_epoch, best_state, bad_epoch = float("inf"), 0, None, 0
        run_tag = (f"{model_name}_ckpt{ckpt_tag}_{args.language}_{args.folder}_lr{args.lr}_hlr{args.head_lr}"
                   f"_bs{args.batch_size}_{init}_s{args.seed}")
        log_file = f"{args.log_dir}/train/{run_tag}.csv"

        for epoch in range(args.epochs):
            start = time.perf_counter()
            model.train()
            total_loss = 0.0

            for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}"):
                batch = {k: v.to(device) for k, v in batch.items()}
                heads, rels = batch.pop("heads"), batch.pop("rels")
                optimizer.zero_grad()
                s_arc, s_rel = model(**batch)
                loss = model.loss(s_arc, s_rel, heads, rels, batch["word_mask"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # same as POS
                optimizer.step()
                total_loss += loss.item()

            if device.type == "cuda":
                torch.cuda.synchronize()
            train_time = time.perf_counter() - start
            dev = evaluate(model, dev_loader, device, tree=False)

            print(f"Epoch {epoch + 1} | train loss {total_loss / len(train_loader):.4f} | "
                  f"dev loss {dev['loss']:.4f} | LAS {dev['las']:.4f} | CLAS {dev['las_clas']:.4f} | "
                  f"core LAS {dev['las_core']:.4f} | {train_time:.1f}s", flush=True)

            # log first, then decide whether to stop
            row = {
                "language": args.language,
                "folder": args.folder,
                "model_name": model_name,
                "checkpoint": ckpt_tag,
                "init": init,
                "seed": args.seed,
                "learning_rate": args.lr,
                "head_lr": args.head_lr,
                "batch_size": args.batch_size,
                "epoch": epoch + 1,
                "train_loss": f"{total_loss / len(train_loader):.4f}",
                "val_loss": f"{dev['loss']:.4f}",
            }
            row.update({f"val_{k}": f"{dev[k]:.4f}" for k in METRIC_KEYS})
            row.update({"train_time": f"{train_time:.1f}", "strategy": args.strategy})
            append_csv(log_file, row)

            if dev["loss"] < best_loss:
                best_loss, best_epoch, bad_epoch = dev["loss"], epoch + 1, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad_epoch += 1
                print(f"{bad_epoch} epoch(s) without improvement")
                if bad_epoch >= args.patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

        model.load_state_dict(best_state)
        test = evaluate(model, test_loader, device, tree=True)

        row = {
            "model_name": model_name,
            "checkpoint": ckpt_tag,
            "language": args.language,
            "folder": args.folder,
            "init": init,
            "seed": args.seed,
            "lr": args.lr,
            "head_lr": args.head_lr,
            "batch_size": args.batch_size,
            "best_epoch": best_epoch,
            "best_val_loss": f"{best_loss:.4f}",
            "test_loss": f"{test['loss']:.4f}",
        }
        row.update({f"test_{k}": f"{test[k]:.4f}" for k in METRIC_KEYS})
        # word counts behind each metric, useful when comparing languages
        row.update({"n_all": test["n"], "n_clas": test["n_clas"], "n_core": test["n_core"]})
        append_csv(f"{args.log_dir}/test/{model_name}_ckpt{ckpt_tag}_s{args.seed}.csv", row)

        print(f"Best epoch {best_epoch} | test UAS/LAS {test['uas']:.4f}/{test['las']:.4f} | "
              f"CLAS {test['las_clas']:.4f} | core UAS/LAS {test['uas_core']:.4f}/{test['las_core']:.4f}")

        del model, optimizer, best_state
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("language", type=str)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument('--folder', type=str, required=True)
    parser.add_argument("--data_root", type=str, default="ud_data")
    parser.add_argument("--log_dir", type=str, default="logs")
    parser.add_argument("--strategy", default="full")
    parser.add_argument("--random_init", action="store_true")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--head_lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())
