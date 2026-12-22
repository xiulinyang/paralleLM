from minicons import scorer
import argparse
from transformers import AutoModelForCausalLM,PreTrainedTokenizerFast
from tqdm import tqdm
import pandas as pd
import os
import csv
from pathlib import Path

HF_REPO = 'goldfish-models'
languages = ['eng_latn','zho_hans','tur_latn','pol_latn' ,'fin_latn', 'rus_cyrl', 'fra_latn', 'deu_latn', 'arb_arab']

language_name = {
    "eng_latn": "en",
    "zho_hans": "zh",
    "tur_latn": "tr",
    "pol_latn": "pl",
    "fin_latn": "fi",
    "kor_hang": "ko",
    "rus_cyrl": "ru",
    "fra_latn": "fr",
    "deu_latn": "de",
    "arb_arab": "ar",
}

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
        nll0, nll1 = ilm_model.sequence_score(sent,  reduction=lambda x: -x.sum(0).item())
        if nll0 < nll1:
            correct+=1
        sent_all+=1
    acc = correct/sent_all
    return acc



if __name__ == '__main__':
    result_dir = 'multiblimp_results'
    os.makedirs(f'{result_dir}', exist_ok=True)

    for lang in languages:
        lang_code = language_name[lang]
        test = read_data(lang_code)
        model_name = f'{lang}_1000mb'

        f_results = {}
        model = AutoModelForCausalLM.from_pretrained(f'{HF_REPO}/{model_name}')
        tokenizer = PreTrainedTokenizerFast.from_pretrained(f'{HF_REPO}/{model_name}')
        print("embedding size:", model.get_input_embeddings().num_embeddings)
        tokenizer.eos_token = tokenizer.eos_token
        ilm_model = scorer.IncrementalLMScorer(f'{HF_REPO}/{model_name}', device= 'cuda',tokenizer=tokenizer,)

        acc = eval_sent_pair(ilm_model, test)
        results={'model_name': model_name, 'value': acc}
        append_csv('goldfish_multiblimp.csv', results)
