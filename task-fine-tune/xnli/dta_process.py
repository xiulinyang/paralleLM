from pathlib import Path
import json
from collections import defaultdict
from transformers import PreTrainedTokenizerFast
from collections import Counter
import random
import os
SEED = 42

LANGS = ['en', 'de', 'ar', 'zh', 'ru', 'tr', 'fr']
TOKENIZERS = ['unigram', 'bpe', 'superbpe']
MAX_LEN = 128
SEP = 1

lines = (Path('xnli.dev.jsonl').read_text(encoding='utf-8').strip().split('\n')
         + Path('xnli.test.jsonl').read_text(encoding='utf-8').strip().split('\n'))

data = defaultdict(dict)
for line in lines:
    info = json.loads(line)
    if info['language'] in LANGS:
        data[info['language']][info['pairID']] = info

fits = {}
for lang in LANGS:
    ok = set(data[lang])
    name = f'parallelm/gpt2_small_{lang.upper()}_bpe_8192_parallel10_42'
    tokenizer = PreTrainedTokenizerFast.from_pretrained(name)
    keep = set()
    for pid, info in data[lang].items():
        n = (len(tokenizer.encode(info['sentence1']))
             + len(tokenizer.encode(info['sentence2'])) + SEP)
        if n <= MAX_LEN:
            keep.add(pid)
    print(f'{lang}: {len(keep)}/{len(data[lang])} fit')
    ok &= keep
    fits[lang] = ok

#
# common = set.intersection(*fits.values())
# print(f'Pairs fitting in all languages and tokenizers: {len(common)}')
#
#
# prompts = {data['en'][pid]['promptID'] for pid in common}
# print(f'Unique promptIDs: {len(prompts)}')
#
#
#
# RATIOS = {'train': 0.7, 'dev': 0.1, 'test': 0.2}
#
# for pid in common:
#     p = data['en'][pid]['promptID']
#     assert all(data[lang][pid]['promptID'] == p for lang in LANGS), pid
#
#
# prompt_list = sorted(prompts)
# random.Random(SEED).shuffle(prompt_list)
#
# n = len(prompt_list)
# n_train = int(n * RATIOS['train'])
# n_dev = int(n * RATIOS['dev'])
# prompt2split = {}
# for i, p in enumerate(prompt_list):
#     if i < n_train:
#         prompt2split[p] = 'train'
#     elif i < n_train + n_dev:
#         prompt2split[p] = 'dev'
#     else:
#         prompt2split[p] = 'test'
#
#
# pair2split = {pid: prompt2split[data['en'][pid]['promptID']] for pid in common}
#
#
#
# for lang in LANGS:
#     os.makedirs(f'xnli_data/{lang}', exist_ok=True)
#     for split in RATIOS:
#         pids = sorted(pid for pid, s in pair2split.items() if s == split)
#         with open(f'xnli_data/{lang}/{split}.jsonl', 'w', encoding='utf-8') as f:
#             for pid in pids:
#                 info = data[lang][pid]
#                 f.write(json.dumps({
#                     'pairID': pid,
#                     'promptID': info['promptID'],
#                     'sentence1': info['sentence1'],
#                     'sentence2': info['sentence2'],
#                     'label': info['gold_label'],
#                     'genre': info['genre'],
#                 }, ensure_ascii=False) + '\n')
#
#
# with open('xnli_data/split_map.json', 'w') as f:
#     json.dump(pair2split, f, indent=1)
#
#
#
# for split in RATIOS:
#     pids = [pid for pid, s in pair2split.items() if s == split]
#     labels = Counter(data['en'][pid]['gold_label'] for pid in pids)
#     print(split, len(pids), dict(labels))