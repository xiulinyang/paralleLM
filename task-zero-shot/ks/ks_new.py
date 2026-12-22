import argparse
import json
import os
from collections import Counter
from pathlib import Path
from random import sample as py_sample, seed as py_seed, shuffle as py_shuffle
import csv
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

MODEL_HUB = 'parallelm'
DATA_DIR = 'data/'
SAMPLE_SIZE = 40000
CHECKPOINTS = [10]
MAX_RANK = 10000
languages = ['EN']
tokenizers =[ 'superbpe']
vocab_sizes = [32768]

def append_csv(file_path, row):
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)



def normalize(text):
    # same normalisation for reference and generations.
    # No lowercasing: str.lower() is wrong for Turkish (I -> i instead of ı, İ -> i + U+0307).
    return ' '.join(text.strip().split())


def to_units(text, lang):
    text = normalize(text)
    if lang == 'ZH':
        return [c for c in text if not c.isspace()]   # characters, without the spaces
    return text.split()


def rank_freq_p(units, max_rank=MAX_RANK):
    counts = Counter(units)
    freqs = np.array(sorted(counts.values(), reverse=True), dtype=float)[:max_rank]
    assert freqs.sum() > 0, "The sum of frequencies is zero. Check the token list."
    return freqs / freqs.sum()


def ks_distance(units_a, units_b, max_rank=MAX_RANK):
    p_a, p_b = rank_freq_p(units_a, max_rank), rank_freq_p(units_b, max_rank)
    K = min(len(p_a), len(p_b))
    return float(np.max(np.abs(np.cumsum(p_a[:K]) - np.cumsum(p_b[:K]))))


def take_n_units(sents, lang, n_units):
    """Shuffle sentences, then take whole sentences until n_units units (trimmed to exactly n_units)."""
    sents = list(sents)
    py_shuffle(sents)
    out = []
    for s in sents:
        out.extend(to_units(s, lang))
        if len(out) >= n_units:
            break
    return out[:n_units]


# ---------------------------------------------------------------- model
def set_seeds(seed=42):
    py_seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(model_name, ckpt, device):
    tok = PreTrainedTokenizerFast.from_pretrained(f'{MODEL_HUB}/{model_name}', padding_side='left')
    if "<pad>" in tok.get_vocab():
        tok.pad_token = "<pad>"
    if "<|endoftext|>" in tok.get_vocab():
        tok.bos_token = "<|endoftext|>"
    mdl = AutoModelForCausalLM.from_pretrained(f'{MODEL_HUB}/{model_name}',
                                               revision=f'checkpoint-{ckpt}').to(device)
    mdl.eval()
    return tok, mdl


@torch.inference_mode()
def generate_batch(tok, mdl, device, b, batch_size=512, max_len=100, input_txt=None):
    tok.padding_side = "left"
    if input_txt is not None:
        # prompt = EOS + first 9 tokens of the sentence: in training every sentence follows an EOS
        prompts = [[tok.eos_token_id] + tok(t).input_ids[:9]
                   for t in input_txt[b * batch_size:(b + 1) * batch_size]]
        enc = tok.pad({"input_ids": prompts}, return_tensors="pt").to(device)
        input_ids, attention_mask = enc["input_ids"], enc["attention_mask"]
    else:
        input_ids = torch.full((batch_size, 1), tok.eos_token_id, dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)

    ids = mdl.generate(input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=max_len,
                       do_sample=True, top_k=50, temperature=1.0, pad_token_id=tok.pad_token_id,
                       # explicit: a default GPT2Config has eos_token_id=50256, which for vocab >= 65536
                       # is an ordinary token -> generation would stop at a random word
                       eos_token_id=tok.eos_token_id)
    # keep only the continuation: the prompt is copied from the reference text and would
    # otherwise be counted as "generated" words
    new_ids = ids[:, input_ids.shape[1]:]
    return tok.batch_decode(new_ids, skip_special_tokens=True)


def generate_texts(tok, mdl, device, lang, input_texts=None, n=SAMPLE_SIZE, batch_size=512,
                   target_units=None, max_sequences=400_000):
    """Prompted (flores): one generation per prompt.
    Unconditional: generate until `target_units` words/chars are collected (or n sequences if no target)."""
    texts, n_units, b = [], 0, 0
    if input_texts:
        n_batches = len(input_texts) // batch_size + int(len(input_texts) % batch_size != 0)
        for b in tqdm(range(n_batches)):
            texts.extend(generate_batch(tok, mdl, device, b, batch_size=batch_size, input_txt=input_texts))
        return texts
    pbar = tqdm(total=target_units or n, desc="units" if target_units else "sequences")
    while True:
        out = generate_batch(tok, mdl, device, b, batch_size=batch_size)
        if b == 0:
            print(out[:3])
        texts.extend(out)
        b += 1
        if target_units:
            new = sum(len(to_units(t, lang)) for t in out)
            n_units += new
            pbar.update(new)
            if n_units >= target_units:
                break
            if len(texts) >= max_sequences:
                print(f"WARNING: stopped at {len(texts)} sequences with {n_units}/{target_units} units")
                break
        else:
            pbar.update(len(out))
            if len(texts) >= n:
                break
    pbar.close()
    return texts


def get_test_sents(experiment, lang):
    if 'parallel' in experiment:
        lines = Path(f'{DATA_DIR}/{experiment}/{lang}/test/{lang}.txt').read_text(
            encoding='utf-8').strip().split('\n')
        print(len(lines))
        return lines
    if 'flores' in experiment:
        return [x["text"].strip() for x in json.loads(Path(f'ctc/flores/devtest/{lang}.json').read_text())]
    raise ValueError('The experiment name is not supported!')


seed=42
set_seeds(seed)
experiments = ['parallel10']
model_sizes = ['small']
# experiment_n = 'parallel10'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
for lang in languages:
    for vocab in vocab_sizes:
        for toke in tokenizers:
            for model_size in model_sizes:
                for experiment_n in experiments:
                    output_p = f'ks_results/{experiment_n}_{seed}_n/'
                    os.makedirs(output_p, exist_ok=True)
                    model_name = f'gpt2_{model_size}_{lang}_{toke}_{vocab}_{experiment_n}_42'
                    set_seeds(seed)
                    language = lang
                    test_sents = get_test_sents(experiment_n, language)
                    n_test_units = sum(len(to_units(s, language)) for s in test_sents)

                    rows = {}
                    for ckpt in tqdm(CHECKPOINTS):
                        tok, mdl = load_model(model_name, ckpt, device)
                        prompts = test_sents if 'flores' in experiment_n else None
                        # N = all reference words/chars of this language (same for every tokenizer and vocab;
                        # the reference is parallel, so N also corresponds to the same content in every language).
                        # Unconditional generation runs until it has N units, so nothing is cut from the reference.
                        target = n_test_units
                        gen_texts = generate_texts(tok, mdl, device, language, input_texts=prompts, n=SAMPLE_SIZE,
                                                   target_units=None if prompts else target)
                        n_gen_units = sum(len(to_units(t, language)) for t in gen_texts)

                        # equal sample size on both sides: KS on a rank-frequency curve depends on sample size
                        N = min(target, n_gen_units, n_test_units)
                        if N < target:
                            print(f"WARNING: N={N} < target {target} (not enough generated / reference units)")
                        model_units = take_n_units(gen_texts, language, N)
                        test_units = take_n_units(test_sents, language, N)
                        D = ks_distance(model_units, test_units)

                        # noise floor: KS between two disjoint halves of the reference, each of N units.
                        # (needs >= 2N reference units; otherwise uses the largest possible equal halves)
                        half = len(test_sents) // 2
                        sh = list(test_sents); py_shuffle(sh)
                        n_floor = min(N, sum(len(to_units(s, language)) for s in sh[:half]),
                                      sum(len(to_units(s, language)) for s in sh[half:]))
                        D_floor = ks_distance(take_n_units(sh[:half], language, n_floor),
                                              take_n_units(sh[half:], language, n_floor))

                        rows[f'ckpt-{ckpt}'] = dict(ks_distance=D, ks_floor=D_floor, ks_adj=D - D_floor,
                                                    n_units=N, n_floor_units=n_floor,
                                                    n_gen_units=n_gen_units, n_test_units=n_test_units)
                        print(f"ckpt {ckpt}: KS={D:.4f}  floor={D_floor:.4f}  adj={D - D_floor:.4f}  N={N}")
                        test_results={'model_name': model_name, 'checkpoint':ckpt, 'KS': D, 'N': N, 'seed': seed}
                        append_csv('ks_results/test_scale_n.csv', test_results)
                        del mdl, tok
                        if device.type == 'cuda':
                            torch.cuda.empty_cache()


                    df = pd.DataFrame.from_dict(rows, orient="index")
                    df.index.name = 'checkpoint'
                    df.to_csv(f'{output_p}/{model_name}_n.tsv', sep='\t')
