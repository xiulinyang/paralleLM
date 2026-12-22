from minicons import scorer
import argparse
from transformers import AutoModelForCausalLM,PreTrainedTokenizerFast
from tqdm import tqdm
import pandas as pd
import os

HF_REPO = 'parallelm'
CHECKPOINTS= range(1,11)
COMBOS = [
#    ("FR", "unigram", 8192),
    ("EN", "unigram", 81920),
#    ("DE", "unigram", 8192),
#    ("RU", "superbpe", 8192),
#    ("PL", "unigram", 8192),
#    ("ZH", "unigram", 8192),
#    ("FI", "unigram", 8192),
#    ("KO", "unigram", 32768),
#    ("TR", "unigram", 32768),
#    ("AR", "unigram", 32768),
]


def read_data(lang):
    lang_lower = lang.lower()
    sentences = pd.read_csv(f'data/{lang_lower}_multiblimp.tsv', sep='\t').to_dict(orient='records')
    sent_pair = [[sent['sent_correct'], sent['sent_wrong']] for sent in sentences if not pd.isna(sent['sent_wrong'])]
    return sent_pair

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
    # args = argparse.ArgumentParser('eval language models')
    # args.add_argument('model_name', type=str, help='model name')
    # args.add_argument('lang', type=str, help='language')
    # args = args.parse_args()
    result_dir = 'multiblimp_results'
    os.makedirs(f'{result_dir}', exist_ok=True)
    for lang, tokenizer, vocab in COMBOS:
        test = read_data(lang)
        model_name = f'gpt2_small_{lang}_{tokenizer}_{vocab}_parallel10_42'
        f_results = {}
        model = AutoModelForCausalLM.from_pretrained(f'{HF_REPO}/{model_name}')
        tokenizer = PreTrainedTokenizerFast.from_pretrained(f'{HF_REPO}/{model_name}')
        print("embedding size:", model.get_input_embeddings().num_embeddings)
        tokenizer.eos_token = tokenizer.eos_token
        print(len(tokenizer))
        for checkpoint in tqdm(CHECKPOINTS):
            revision = f"checkpoint-{checkpoint}"
            print(model_name, checkpoint)
            ilm_model = scorer.IncrementalLMScorer(f'{HF_REPO}/{model_name}', device= 'cuda',revision=revision,tokenizer=tokenizer,)

            acc = eval_sent_pair(ilm_model, tokenizer, test)
            f_results[checkpoint] = acc
        df = pd.DataFrame(
            [{"checkpoint": f'ckpt-{ckpt}', "accuracy": acc} for ckpt, acc in f_results.items()]
        )
        df.to_csv(f'{result_dir}/results_{model_name}_ckpt.csv')

