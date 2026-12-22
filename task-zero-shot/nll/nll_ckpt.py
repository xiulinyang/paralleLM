import torch
import os
from pathlib import Path
import csv
import pandas as pd
from minicons import scorer
from tqdm import tqdm
from transformers import PreTrainedTokenizerFast

CHECKPOINTS = range(1,11)
HF_REPO = "parallelm"
DATA_DIR = "data"

COMBOS = [
    ("FR", "unigram", 8192),
    ("EN", "unigram", 81920),
    ("DE", "unigram", 8192),
    ("RU", "superbpe", 8192),
    ("PL", "unigram", 8192),
    ("ZH", "unigram", 8192),
    ("FI", "unigram", 8192),
    ("KO", "unigram", 32768),
    ("TR", "unigram", 32768),
    ("AR", "unigram", 32768),
]

experiments=['parallel10']
sizes=['small']
eval_datas=['flores_plus']
BATCH_SIZE = 8
BLOCK = 128
# experiments=['parallel3-100']
# sizes=['small', 'medium']

def append_csv(file_path, row):
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)

def test_file_of(eval_data, experiment, la):
    if "parallel" in eval_data:
        return f"{DATA_DIR}/{experiment}_filtered/{la}.txt"
    if eval_data == "flores":
        return f"{DATA_DIR}/flores_filtered/{la}.txt"
    if eval_data=='flores_plus':
        return f"{DATA_DIR}/flores_plus_filtered/{la}.txt"
    if eval_data == "pud":
        return f"{DATA_DIR}/pud_filtered/{la}.txt"
    raise ValueError(eval_data)


def sentence_ids(text):
    return tokenizer(text).input_ids


for lang, tok, vocab in COMBOS:
    for eval_data in eval_datas:
            for size in sizes:
                for experiment in experiments:
                    directory = f"nll_results_{size}_{experiment}_{eval_data}_ckpt"
                    os.makedirs(directory, exist_ok=True)
                    model_name= f'gpt2_{size}_{lang}_{tok}_{vocab}_{experiment}_42'
                    la = lang
                    model_path = f"{HF_REPO}/{model_name}"

                    test_texts = Path(test_file_of(eval_data, experiment, la)).read_text(encoding="utf-8").strip().split("\n")

                    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_path)
                    eos_id = tokenizer.eos_token_id
                    assert eos_id is not None, f"{model_name}: no eos_token"

                    ppl_df = pd.DataFrame({"Sentences": test_texts})
                    texts = ppl_df["Sentences"].tolist()

                    # guard: the tokenizer must not add its own special tokens around the text
                    probe = tokenizer(texts[0]).input_ids
                    assert probe == tokenizer.encode(texts[0], add_special_tokens=False), \
                        f"{model_name}: tokenizer adds special tokens itself: {probe[:5]} ... {probe[-5:]}"



                    for ckpt in CHECKPOINTS:
                        print(f"Epoch:{ckpt}")
                        ilm_model = scorer.IncrementalLMScorer(model_path, device="cuda", tokenizer=tokenizer,
                                                               revision=f"checkpoint-{ckpt}")
                        nll, n_tok = [], []
                        for i in tqdm(range(0, len(texts), BATCH_SIZE)):
                            ids = [[eos_id] + sentence_ids(t) for t in texts[i:i + BATCH_SIZE]]
                            n_tok.extend(len(x) - 1 for x in ids)                 # scored tokens (EOS prefix is context only)
                            enc = tokenizer.pad({"input_ids": ids}, return_tensors="pt")
                            enc.pop("token_type_ids", None)

                            nll.extend(ilm_model.sequence_score(enc, reduction=lambda x: -x.sum(0).item()))
                        assert len(nll) == len(ppl_df)
                        ppl_df[f"Epoch-{ckpt}"] = nll
                        ppl_df["n_tokens"] = n_tok
                        nll_mean = sum(nll)/len(nll)
                        sum_tok = sum(n_tok)
                        print(nll_mean)
                        row={'model_name': model_name, 'checkpoint': ckpt, 'nll': nll_mean, 'n_tokens': sum_tok}
                        append_csv(f'{directory}/results_{eval_data}.csv', row)
                        del ilm_model
                        torch.cuda.empty_cache()

                    file = f"{directory}/{model_name}.csv"
                    print(f"Writing results to CSV: {file}")
                    ppl_df.to_csv(file, index=False)
