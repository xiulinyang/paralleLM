from minicons import scorer
import argparse
import re
from transformers import AutoModelForCausalLM,PreTrainedTokenizerFast
from tqdm import tqdm
import pandas as pd
import os
import csv
from pathlib import Path

MODELS_FILE = '/root/parallel-finetune/models_bs.txt'
MODEL_RE = re.compile(r"gpt2_[a-z]+_([A-Za-z]+)_[a-z]+_\d+_.+_\d+$")


def append_csv(file_path, row):
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)



def read_data(lang):
    lang_lower = lang.lower()
    sentences = pd.read_csv(f'data/{lang_lower}_multiblimp.tsv', sep='\t').to_dict(orient='records')
    sent_pair = [[sent['sent_correct'], sent['sent_wrong']] for sent in sentences if not pd.isna(sent['sent_wrong'])]
    return sent_pair

def eval_sent_pair(ilm_model, sent_pair):
    correct = 0
    sent_all = 0
    for sent in tqdm(sent_pair):
        num_token0 = len(tokenizer.encode(sent[0], add_special_tokens=False))
        num_token1 = len(tokenizer.encode(sent[1], add_special_tokens=False))
        if num_token0 > 128 or num_token1 > 128:
            print(tokenizer.tokenize(sent[1], add_special_tokens=False))
            print(sent[0])
            print(sent[1])
            print(
                f"Warning: sentence is too long and will be skipped. num_token0={num_token0}, num_token1={num_token1}")
            continue
        nll0, nll1 = ilm_model.sequence_score(sent,  reduction=lambda x: -x.sum(0).item())
        if nll0 < nll1:
            correct+=1
        sent_all+=1
    acc = correct/sent_all
    return acc



if __name__ == '__main__':
    result_dir = 'multiblimp_results'
    os.makedirs(f'{result_dir}', exist_ok=True)

    model_paths = [l.strip() for l in Path(MODELS_FILE).read_text().splitlines()
                   if l.strip() and not l.strip().startswith("#")]

    for model_path in model_paths:
        model_name = model_path.split("/")[-1]
        m = MODEL_RE.search(model_name)
        if not m:
            print(f"cannot parse model name: {model_path}")
            continue
        lang_code = m.group(1).lower()
        if not Path(f'data/{lang_code}_multiblimp.tsv').exists():   # no MultiBLiMP for KO
            print(f"skip {model_name}: no data/{lang_code}_multiblimp.tsv")
            continue
        test = read_data(lang_code)

        f_results = {}
        model = AutoModelForCausalLM.from_pretrained(model_path)
        tokenizer = PreTrainedTokenizerFast.from_pretrained(model_path)
        print("embedding size:", model.get_input_embeddings().num_embeddings)
        tokenizer.eos_token = tokenizer.eos_token
        ilm_model = scorer.IncrementalLMScorer(model_path, device= 'cuda',tokenizer=tokenizer,)

        acc = eval_sent_pair(ilm_model, test)
        results={'model_name': model_name, 'value': acc}
        append_csv('models_control_multiblimp.csv', results)