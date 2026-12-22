from pathlib import Path
import json
from collections import defaultdict
from transformers import PreTrainedTokenizerFast
from pathlib import Path
import json
LANGS = ['en', 'de', 'ar', 'zh', 'ru', 'tr', 'fr', 'ko', 'fi', 'pl']

for lang in LANGS:
    langs_id =[]
    lang_j = Path(f'xnli_data/{lang}/test.jsonl').read_text().strip().split('\n')
    name = f'parallelm/gpt2_small_{lang.upper()}_unigram_8192_parallel10_42'
    tokenizer = PreTrainedTokenizerFast.from_pretrained(name)
    for sent in lang_j:

        sent = json.loads(sent)
        sent_pair = sent['sentence1']+sent['sentence2']
        if len(tokenizer.encode(sent_pair))>128:
            print(lang)
            print(len(tokenizer.encode(sent_pair)))