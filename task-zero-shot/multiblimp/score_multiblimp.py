from minicons import scorer
from transformers import AutoModelForCausalLM,PreTrainedTokenizerFast
from tqdm import tqdm
import pandas as pd
import csv
import os
from pathlib import Path

HF_REPO = 'parallelm'
CHECKPOINTS= [10]

def read_data(lang):
    lang_lower = lang.lower()
    sentences = pd.read_csv(f'data/{lang_lower}_multiblimp.tsv', sep='\t').to_dict(orient='records')
    sent_pair = [[sent['sent_correct'], sent['sent_wrong']] for sent in sentences if not pd.isna(sent['sent_wrong'])]
    return sent_pair

def append_csv(file_path, row):
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)



def eval_sent_pair(ilm_model, tokenizer, sent_pair):
    correct = 0
    sent_all = 0
    for sent in tqdm(sent_pair):
        # distribution = []
        num_token0 = len(tokenizer.encode(sent[0], add_special_tokens=False))
        num_token1 = len(tokenizer.encode(sent[1], add_special_tokens=False))
        if num_token0>128 or num_token1>128:
            print(tokenizer.tokenize(sent[1], add_special_tokens=False))
            print(sent[0])
            print(sent[1])
            print(f"Warning: sentence is too long and will be skipped. num_token0={num_token0}, num_token1={num_token1}")
            continue
        nll0, nll1 = ilm_model.sequence_score(sent,  reduction=lambda x: -x.sum(0).item())
        # distribution.append([(0, ppl0), (1, ppl1)])
        if nll0 < nll1:
            correct+=1
        sent_all+=1
    acc = correct/sent_all
    return acc



if __name__ == '__main__':
    result_dir = 'multiblimp_results_scale'
    os.makedirs(f'{result_dir}', exist_ok=True)
    languages = ['EN',  'ZH',  'AR']
    tokenizers = ['unigram', 'superbpe', 'bpe']
    vocab_size = [32768, 65536]
    sizes=['small', 'medium']
    exps = ['parallel3-100', 'parallel3']
    # languages=['EN']
    # tokenizers=['superbpe']
    # vocab_size=[32768]
    for lang in languages:
        for token in tokenizers:
            for vocab in vocab_size:
                for size in sizes:
                    for exp in exps:
                        model_name = f'gpt2_{size}_{lang}_{token}_{vocab}_{exp}_42'
                        test = read_data(lang)
                        print(model_name)
                        f_results = {}
                        model = AutoModelForCausalLM.from_pretrained(f'{HF_REPO}/{model_name}')
                        tokenizer = PreTrainedTokenizerFast.from_pretrained(f'{HF_REPO}/{model_name}')
                        print("embedding size:", model.get_input_embeddings().num_embeddings)
                        tokenizer.eos_token = tokenizer.eos_token
                        for checkpoint in tqdm(CHECKPOINTS):

                            revision = f"checkpoint-{checkpoint}"
                            print(model_name, checkpoint)
                            ilm_model = scorer.IncrementalLMScorer(f'{HF_REPO}/{model_name}', device= 'cuda',revision=revision,tokenizer=tokenizer)

                            acc = eval_sent_pair(ilm_model, tokenizer, test)
                            f_results[checkpoint] = acc
                            results_all={'language': lang, 'vocab_size': vocab, 'data_size': exp, 'model_size': size, 'tokenization': token, 'value': acc}
                            append_csv(f'{result_dir}/results_all_en.csv', results_all)
                        df = pd.DataFrame(
                            [{"checkpoint": f'ckpt-{ckpt}', "accuracy": acc} for ckpt, acc in f_results.items()]
                        )
                        df.to_csv(f'{result_dir}/results_{model_name}.csv')

