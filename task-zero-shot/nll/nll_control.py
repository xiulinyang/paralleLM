import torch
import os
import re
from pathlib import Path
import csv
import pandas as pd
from minicons import scorer
from tqdm import tqdm
from transformers import PreTrainedTokenizerFast


MODELS_FILE = "/root/parallel-finetune/models_bs.txt"   # one model per line, e.g. parallelm/gpt2_small_AR_unigram_32768_parallel10-bs_42
DATA_DIR = "data"
eval_datasets = ['flores_plus']
BATCH_SIZE = 8
BLOCK = 128
MODEL_RE = re.compile(r"gpt2_[a-z]+_([A-Za-z]+)_[a-z]+_\d+_.+_\d+$")


def append_csv(file_path, row):
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)

@torch.no_grad()
def nll_sliding(model, ids, n_pos, stride):
    """Summed NLL of ids[1:] for a sequence longer than the context window.
    Windows of n_pos tokens, moved by `stride`; each token is scored once, with
    at least n_pos - stride tokens of left context (except in the first window)."""
    ids = torch.tensor(ids, device=next(model.parameters()).device)
    total, scored_to = 0.0, 1                 # ids[0] = CLS/BOS is never scored
    for start in range(0, len(ids), stride):
        end = min(start + n_pos, len(ids))
        x = ids[start:end].unsqueeze(0)
        logp = torch.log_softmax(model(x).logits[0, :-1].float(), dim=-1)
        lp = logp.gather(1, x[0, 1:, None])[:, 0]      # lp[k] = log p(ids[start + 1 + k])
        first = max(scored_to, start + 1)
        total -= lp[first - start - 1:].sum().item()
        scored_to = end
        if end == len(ids):
            break
    return total


def test_file_of(eval_data, la):
    if 'parallel' in eval_data:
        return f"{DATA_DIR}/{eval_data}_filtered/{la}.txt"
    if eval_data == "flores":
        return f"{DATA_DIR}/flores_filtered/{la}.txt"
    if eval_data == 'flores_plus':
        return f"{DATA_DIR}/flores_plus_filtered/{la}.txt"
    if eval_data == "pud":
        return f"{DATA_DIR}/pud_filtered/{la}.txt"
    raise ValueError(eval_data)


def sentence_ids(text):
    return tokenizer(text, add_special_tokens=False).input_ids


model_paths = [l.strip() for l in Path(MODELS_FILE).read_text().splitlines()
               if l.strip() and not l.strip().startswith("#")]

for model_path in model_paths:
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_path)
    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    assert cls_id is not None, "no [CLS]/BOS token"
    for eval_data in eval_datasets:
        model_name = model_path.split("/")[-1]
        m = MODEL_RE.search(model_name)
        if not m:
            print(f"cannot parse model name: {model_path}")
            continue
        lang_code = m.group(1).upper()

        directory = f"nll_results_model_control_{eval_data}"
        os.makedirs(directory, exist_ok=True)
        test_texts = Path(test_file_of(eval_data, lang_code)).read_text(encoding="utf-8").strip().split("\n")


        ppl_df = pd.DataFrame({"Sentences": test_texts})
        texts = ppl_df["Sentences"].tolist()

        ilm_model = scorer.IncrementalLMScorer(model_path, device="cuda", tokenizer=tokenizer)
        N_POS = ilm_model.model.config.n_positions
        STRIDE = N_POS // 2
        nll, n_tok, n_long = [], [], 0
        for i in tqdm(range(0, len(texts), BATCH_SIZE)):
            ids = [[cls_id] + sentence_ids(t) for t in texts[i:i + BATCH_SIZE]]
            n_tok.extend(len(x) - 1 for x in ids)
            out = [None] * len(ids)
            short = [k for k, x in enumerate(ids) if len(x) <= N_POS]
            if short:
                enc = tokenizer.pad({"input_ids": [ids[k] for k in short]}, return_tensors="pt")
                enc.pop("token_type_ids", None)
                for k, s in zip(short, ilm_model.sequence_score(enc, reduction=lambda x: -x.sum(0).item())):
                    out[k] = s
            for k, x in enumerate(ids):
                if out[k] is None:  # longer than the context window
                    out[k] = nll_sliding(ilm_model.model, x, N_POS, STRIDE)
                    n_long += 1
            nll.extend(out)
        print(f"{model_name}: {n_long} sentences > {N_POS} tokens, scored with a sliding window")
        assert len(nll) == len(ppl_df)
        ppl_df[f"best"] = nll
        ppl_df["n_tokens"] = n_tok
        nll_mean = sum(nll) / len(nll)
        sum_tok = sum(n_tok)
        print()
        row = {'model_name': model_name, 'nll': nll_mean, 'n_tokens': sum_tok, 'n_long': n_long}
        append_csv(f'{directory}/nll_results_{eval_data}.csv', row)
        del ilm_model
        torch.cuda.empty_cache()

        file = f"{directory}/{model_name}.csv"
        print(f"Writing results to CSV: {file}")
        ppl_df.to_csv(file, index=False)