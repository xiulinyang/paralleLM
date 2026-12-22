import math
import sys
from minicons import scorer
sys.path.append("..")
from pathlib import Path
from transformers import GPT2LMHeadModel,AutoTokenizer
from tqdm import tqdm
import pandas as pd
import argparse
import os
from transformers import PreTrainedTokenizerFast

CHECKPOINTS = [10]
HF_REPO = 'parallelm'
DATA_DIR = 'data/'


parser = argparse.ArgumentParser(
    prog='Edge probing',
    description='Edge probing experiments')
parser.add_argument('experiment', help='experiment name', choices=['parallel10', 'parallel3', 'parallel3-100'])
parser.add_argument('model_name', type=str, help="model names")
parser.add_argument('ppl_type', help='Type of perplexity')
parser.add_argument('eval_data', help='Evaluation data', choices=['parallel10', 'parallel3', 'parallel3-100', 'pud', 'flores'])
# Get args
args = parser.parse_args()
model_name = args.model_name
experiment = args.experiment
ppl_type = args.ppl_type
la = model_name.split('_')[2]
# Get path to model
model_path = f"{HF_REPO}/{model_name}"
tokenizer = PreTrainedTokenizerFast.from_pretrained(f'{model_path}', use_fast=True)
eval_data = args.eval_data
if 'parallel' in eval_data:
    test_file = f"{DATA_DIR}/{experiment}/{la}/test/{la}.txt"
elif eval_data =='flores':
    test_file = f"{DATA_DIR}/flores_sents/test/{la}.txt"
elif eval_data =='pud':
    test_file = f"{DATA_DIR}/pud_texts/{la.lower()}_pud-ud-test.txt"
elif eval_data =='boquet':
    test_file = f"{DATA_DIR}/pud_texts/{la.lower()}_pud-ud-test.txt"

test_texts = Path(test_file).read_text().strip().split('\n')
BATCH_SIZE = 8

ppl_df = pd.DataFrame({
    "Sentences": test_texts,
    # "Original": file_text_sequences, # to debug
})

device = "cuda"
for j, ckpt in enumerate(CHECKPOINTS):
    print(f"Epoch:{ckpt}")
    ilm_model = scorer.IncrementalLMScorer(f'{model_path}', device = 'cuda', tokenizer=tokenizer, revision=f'checkpoint-{ckpt}')

    perplexities = []
    failed_batch=0

    for i in tqdm(range(0, len(test_texts), BATCH_SIZE)):
        batch_text = test_texts[i:i+BATCH_SIZE]
        batch_text = [tokenizer.decode(tokenizer.encode(x, add_special_tokens=False)) for x in batch_text]
        ppls = ilm_model.sequence_score(batch_text, reduction=lambda x: -x.sum(0).item())
        perplexities.extend(ppls)

    ppl_df[f"Epoch-{ckpt}"] = perplexities

# Write results to CSV
directory = f"nll_results_{experiment}_{ppl_type}_{eval_data}"
file = directory + \
       f"/{model_name}.csv"

if not os.path.exists(directory):
    os.makedirs(directory)

print(f"Writing results to CSV: {file}")
ppl_df.to_csv(file)
