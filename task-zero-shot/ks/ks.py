import argparse
from random import sample as py_sample, seed as py_seed
import numpy as np
import os
import pandas as pd
import torch
from pathlib import Path
from collections import Counter
import json
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
from transformers import PreTrainedTokenizerFast
import csv
MODEL_HUB = 'parallelm'
DATA_DIR = 'data/'
SAMPLE_SIZE = 40000
CHECKPOINTS= [10]
# languages = ['AR', 'DE', 'EN', 'FI', 'FR', 'KO', 'PL', 'RU', 'TR', 'ZH']
languages = ['EN']
tokenizers =['unigram', 'superbpe']
vocab_sizes = [32768]



def append_csv(file_path, row):
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)



def rank_freq_p(tokens, max_rank=10000):
    counts = Counter(tokens)
    freqs = np.array(sorted(counts.values(), reverse=True), dtype=float)
    freqs = freqs[:max_rank]
    assert freqs.sum()>0, "The sum of frequencies is zero. Check the token list."
    p = freqs / freqs.sum()
    return p

def set_seeds(seed=42):
    py_seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_model(model_name, ckpt, device):
    tok = PreTrainedTokenizerFast.from_pretrained(f'{MODEL_HUB}/{model_name}',padding_side='left')
    if "<pad>" in tok.get_vocab():
        tok.pad_token = "<pad>"
    if "<|endoftext|>" in tok.get_vocab():
        tok.bos_token = "<|endoftext|>"
    mdl = AutoModelForCausalLM.from_pretrained(f'{MODEL_HUB}/{model_name}', revision = f'checkpoint-{ckpt}').to(device)
    mdl.eval()

    return tok, mdl


@torch.inference_mode()
def generate_words_batch(tok, mdl, device, b, batch_size=512, max_len=100, input_txt=None):
    tok.padding_side = "left"
    if input_txt is not None:
        enc = tok(
            input_txt[b:b+batch_size],
            truncation=True,
            padding=True,
            max_length=10,
            return_tensors="pt",
        ).to(device)

        input_ids = enc["input_ids"][:, :10]
        attention_mask = enc["attention_mask"][:, :10]
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
    else:
        input_ids = torch.full((batch_size, 1), tok.eos_token_id, dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)

    ids = mdl.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_len,
        do_sample=True,
        top_k=50,
        eos_token_id=tok.eos_token_id,
        temperature=1.0,
        pad_token_id=tok.pad_token_id,
    )

    texts = tok.batch_decode(ids, skip_special_tokens=True)
    return [' '.join(t.lower().strip().split()) for t in texts]

def sample_generated_text(tok, mdl, lang, device, input_texts=None, n=SAMPLE_SIZE, batch_size=512):
    words = []
    if input_texts:
        n_batches = len(input_texts)// batch_size + int(len(input_texts) % batch_size != 0)
    else:
        n_batches = n // batch_size + int(n % batch_size != 0)
    for b in tqdm(range(n_batches)):
        texts = generate_words_batch(tok, mdl, device, b, batch_size=batch_size, input_txt=input_texts)
        if b in [0,1]:
            print(texts)
        for text in texts:
            if lang == 'ZH':
                words.extend([c for c in text if not c.isspace()])
            else:
                words.extend(text.split())

    return words

def get_test_text(experiment, lang, n=SAMPLE_SIZE):
    if 'parallel' in experiment:
        path = Path(f'{DATA_DIR}/{experiment}/{lang}/test/{lang}.txt')
        lines = path.read_text(encoding='utf-8').strip().lower().split('\n')
        assert len(lines) >= n
        chosen = py_sample(lines, n)
    elif 'flores' in experiment:
        chosen= [x["text"].strip() for x in json.loads(Path(f'ctc/flores/devtest/{lang}.json').read_text())]
    else:
        raise ValueError('The experiment name is not supported!')

    words = []
    topk_sents = []
    for line in chosen:
        if lang =='ZH':
            words.extend(list(line))
            topk_sents.append(line)
        else:
            words.extend(line.split())
            topk_sents.append(line)
    return words, topk_sents



seed = 42
set_seeds(seed)
experiment_n = 'parallel10'
output_p = f'ks_results/{experiment_n}_{seed}/'
os.makedirs(output_p, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
for language in languages:
    for vocab in vocab_sizes:
        for tok in tokenizers:
            set_seeds(seed)

            model_n = f'gpt2_small_{language}_{tok}_{vocab}_parallel10_42'
            ks_results_checkpoints = {}
            test_words, test_sents = get_test_text(experiment_n, language, n=SAMPLE_SIZE)
            if len(test_words) == 0:
                raise ValueError("Empty token list encountered. Check test.txt data/LANG/test/LANG.txt.")
            p_test = rank_freq_p(test_words)
            for ckpt in tqdm(CHECKPOINTS):
                tok, mdl = load_model(model_n, ckpt, device)
                if 'parallel' in experiment_n:
                    model_words = sample_generated_text(tok, mdl, language, device, n=SAMPLE_SIZE)
                elif 'flores' in experiment_n:
                    model_words = sample_generated_text(tok, mdl, language, device, test_sents, n=SAMPLE_SIZE)
                if len(model_words) == 0:
                    raise ValueError("Empty token list encountered. Check model generation.")

                p_model = rank_freq_p(model_words)

                K = min(len(p_model), len(p_test))
                cdf_model = np.cumsum(p_model[:K])
                cdf_test = np.cumsum(p_test[:K])

                D = float(np.max(np.abs(cdf_model - cdf_test)))
                ks_results_checkpoints[f'ckpt-{ckpt}']= D
                print(f"KS distance (explicit ECDF) for checkpoint {ckpt}:", float(D))
                test_results = {'model_name': model_n, 'checkpoint': ckpt, 'KS': D, 'seed': seed}
                append_csv('ks_results/test.csv', test_results)
                del mdl, tok
                if device.type == 'cuda':
                    torch.cuda.empty_cache()

            with open(f'{output_p}/{model_n}.tsv', 'w') as f:
                df = pd.DataFrame.from_dict(ks_results_checkpoints,orient="index",columns=["ks_distance"])
                df.index.name = 'checkpoint'
                df.to_csv(f, sep='\t', header=True)