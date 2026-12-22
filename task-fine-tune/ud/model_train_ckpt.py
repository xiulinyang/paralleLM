import argparse
import csv
import os
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from conllu import parse_incr
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoConfig, AutoModel, PreTrainedTokenizerFast



UPOS = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON",
        "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X"]
label2id = {label: i for i, label in enumerate(UPOS)}
EXCLUDE_TAGS = ["PUNCT", "SYM", "X"]
EXCLUDE_IDS = [label2id[t] for t in EXCLUDE_TAGS]
MAX_LEN = 128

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
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def word_chunks(sentence):

    mwt_last = {}
    for tok in sentence:
        if isinstance(tok["id"], tuple) and tok["id"][1] == ".":
            continue
        if isinstance(tok["id"], tuple) and tok["id"][1] == "-":
            mwt_last[tok["id"][2]] = tok.get("misc") or {}
    mwt_inner = {i for tok in sentence if isinstance(tok["id"], tuple) and tok["id"][1] == "-"
                 for i in range(tok["id"][0], tok["id"][2])}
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
    bt = tokenizer.backend_tokenizer
    if bt.normalizer is not None:
        text = bt.normalizer.normalize_str(text)
    if _is_metaspace(bt.pre_tokenizer):
        # Metaspace would prepend "▁" to every chunk; do the space->▁ mapping ourselves
        # (and the sentence-initial ▁, as the pre-tokenizer does for the whole sentence).
        piece = text.replace(" ", "▁")
        if first and not piece.startswith("▁") and "never" not in repr(bt.pre_tokenizer):
            piece = "▁" + piece
        pieces = [piece]
    elif bt.pre_tokenizer is not None:
        pieces = [p for p, _ in bt.pre_tokenizer.pre_tokenize_str(text)]
    else:
        pieces = [text]
    return [t.id for p in pieces for t in bt.model.tokenize(p)]


def encode_sentence(sentence, tokenizer, max_length=MAX_LEN):
    chunks = word_chunks(sentence)
    if not chunks or any(t["upos"] not in label2id for t, _ in chunks):
        return None
    input_ids, idx = [], []
    for k, (t, space) in enumerate(chunks):
        ids = chunk_ids(tokenizer, space + t["form"], first=(k == 0))
        if not ids:
            return None
        input_ids += ids
        idx.append(len(input_ids) - 1)
    if len(input_ids) > max_length:
        return None
    return {"input_ids": input_ids, "word_token_idx": idx,
            "labels": [label2id[t["upos"]] for t, _ in chunks]}



class POSDataset(Dataset):
    def __init__(self, path, tokenizer, max_length=MAX_LEN):
        self.data, self.skipped = [], 0
        with open(path, encoding="utf-8") as f:
            for sentence in tqdm(parse_incr(f), desc=str(path)):
                ex = encode_sentence(sentence, tokenizer, max_length)
                if ex is None:
                    self.skipped += 1
                else:
                    self.data.append(ex)
        n_words = sum(len(x["labels"]) for x in self.data)
        print(f"{path}: loaded {len(self.data)} sentences ({n_words} words); skipped {self.skipped}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]


class POSCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        B = len(batch)
        T = max(len(x["input_ids"]) for x in batch)
        W = max(len(x["labels"]) for x in batch)
        input_ids = torch.full((B, T), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((B, T), dtype=torch.long)
        word_token_idx = torch.zeros((B, W), dtype=torch.long)
        labels = torch.full((B, W), -100, dtype=torch.long)
        for i, ex in enumerate(batch):
            n_t, n_w = len(ex["input_ids"]), len(ex["labels"])
            input_ids[i, :n_t] = torch.tensor(ex["input_ids"])
            attention_mask[i, :n_t] = 1
            word_token_idx[i, :n_w] = torch.tensor(ex["word_token_idx"])
            labels[i, :n_w] = torch.tensor(ex["labels"])
        return {"input_ids": input_ids, "attention_mask": attention_mask,
                "word_token_idx": word_token_idx, "labels": labels}



class GPT2POSTagger(nn.Module):
    def __init__(self, checkpoint, revision, num_labels, random_init=False):
        super().__init__()
        if random_init:
            self.backbone = AutoModel.from_config(AutoConfig.from_pretrained(checkpoint, revision=revision))
        else:
            self.backbone = AutoModel.from_pretrained(checkpoint, revision=revision)
        hidden = self.backbone.config.hidden_size
        self.context = nn.LSTM(hidden, hidden // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden, num_labels)
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    def head_parameters(self):
        return list(self.context.parameters()) + list(self.classifier.parameters())

    def forward(self, input_ids, attention_mask, word_token_idx, labels=None):
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        lengths = attention_mask.sum(dim=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(hidden, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.context(packed)
        hidden, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=hidden.size(1))
        H = hidden.size(-1)
        word_hidden = torch.gather(hidden, 1, word_token_idx.unsqueeze(-1).expand(-1, -1, H))
        logits = self.classifier(self.dropout(word_hidden))
        loss = None
        if labels is not None:
            loss = self.loss_fn(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
        return loss, logits


@torch.no_grad()
def evaluate(model, dataloader, device, exclude_ids=EXCLUDE_IDS):
    model.eval()
    correct = total = correct_f = total_f = 0
    loss_sum = 0.0
    exclude = torch.tensor(list(exclude_ids), device=device, dtype=torch.long)
    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        loss, logits = model(**batch)
        preds, gold = logits.argmax(-1), batch["labels"]
        mask = gold != -100
        n = mask.sum().item()
        hit = (preds == gold) & mask
        correct += hit.sum().item()
        total += n
        loss_sum += loss.item() * n
        keep = mask & ~torch.isin(gold, exclude)
        correct_f += (hit & keep).sum().item()
        total_f += keep.sum().item()
    return (loss_sum / total if total else 0.0,
            correct / total if total else 0.0,
            correct_f / total_f if total_f else 0.0)


def train(args):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = args.model_name.split("/")[-1]
    init = "random" if args.random_init else "pretrained"
    os.makedirs(f'{args.log_dir}/test', exist_ok=True)
    os.makedirs(f'{args.log_dir}/train', exist_ok=True)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer needs a valid pad token.")

    data_dir = Path(args.data_dir) / f"fold{args.folder}" / args.language
    train_ds = POSDataset(data_dir / "train.conllu", tokenizer)
    dev_ds = POSDataset(data_dir / "dev.conllu", tokenizer)
    test_ds = POSDataset(data_dir / "test.conllu", tokenizer)

    collator = POSCollator(tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collator)
    for ckpt in args.revisions:
        set_seed(args.seed)                 # same head init / data order for every checkpoint
        model = GPT2POSTagger(args.model_name, ckpt, len(UPOS), random_init=args.random_init).to(device)
        if len(tokenizer) != model.backbone.get_input_embeddings().num_embeddings:
            raise ValueError("Tokenizer vocabulary size does not match the checkpoint.")

        head_params = model.head_parameters()
        head_ids = {id(p) for p in head_params}
        backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
        optimizer = torch.optim.AdamW([{"params": backbone_params, "lr": args.lr},
                                       {"params": head_params, "lr": args.head_lr}], weight_decay=0.01)

        tag = f"{model_name}_{ckpt}_{args.language}_fold{args.folder}_lr{args.lr}_hlr{args.head_lr}_{init}_s{args.seed}"
        best_loss, bad_epochs, best_state, best_epoch = float("inf"), 0, None, 0

        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            model.train()
            total_loss = 0.0
            for batch in tqdm(train_loader, desc=f"Epoch {epoch}"):
                batch = {k: v.to(device) for k, v in batch.items()}
                optimizer.zero_grad()
                loss, _ = model(**batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()

            val_loss, val_acc_nf, val_acc = evaluate(model, dev_loader, device)
            train_loss = total_loss / len(train_loader)
            print(f"Epoch {epoch} | train {train_loss:.4f} | dev loss {val_loss:.4f} | "
                  f"dev acc {val_acc:.4f} (incl. punct {val_acc_nf:.4f})")
            append_csv(f"{args.log_dir}/train/{tag}.csv", {
                "language": args.language, "model_name": model_name, "checkpoint": ckpt,
                "fold": args.folder, "init": init,
                "learning_rate": args.lr, "batch_size": args.batch_size, "head_lr": args.head_lr, "seed": args.seed, "epoch": epoch,
                "train_loss": f"{train_loss:.4f}", "val_loss": f"{val_loss:.4f}",
                "val_accuracy": f"{val_acc:.4f}", "val_accuracy_nf": f"{val_acc_nf:.4f}",
                "train_time": f"{time.perf_counter() - start:.1f}"})

            if val_loss < best_loss:
                best_loss, bad_epochs, best_epoch = val_loss, 0, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= args.patience:
                    print(f"early stopping at epoch {epoch} (best epoch {best_epoch})")
                    break

        model.load_state_dict(best_state)
        test_loss, test_acc_nf, test_acc = evaluate(model, test_loader, device)
        append_csv(f"{args.log_dir}/test/{model_name}_{ckpt}_s{args.seed}.csv", {
            "model_name": model_name, "checkpoint": ckpt, "language": args.language, "fold": args.folder, "init": init,
            "seed": args.seed, "learning_rate": args.lr, "head_lr": args.head_lr, "batch_size": args.batch_size,
            "best_epoch": best_epoch, "best_val_loss": best_loss,
            "n_test_sents": len(test_ds), "n_test_words": sum(len(x["labels"]) for x in test_ds.data),
            "test_loss": test_loss, "test_accuracy": test_acc, "test_accuracy_nf": test_acc_nf})
        print(f"[{ckpt}] Test loss {test_loss:.4f} | test acc {test_acc:.4f} (incl. punct {test_acc_nf:.4f})")

        del model, optimizer, best_state
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("language", type=str)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--folder", type=int, required=True)
    parser.add_argument("--data_dir", type=str, default="ud_data")
    parser.add_argument("--log_dir", type=str, default="logs/ckpt")
    parser.add_argument("--random_init", action="store_true")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--head_lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revisions", nargs="+", default=[f"checkpoint-{c}" for c in range(1, 11)],
                        help="pretraining checkpoints (Hub branch/tag names) to fine-tune, one after another")
    train(parser.parse_args())
