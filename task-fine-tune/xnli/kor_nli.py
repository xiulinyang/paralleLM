import csv, json
from pathlib import Path

def load_ko(path):
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f, delimiter='\t', quoting=csv.QUOTE_NONE))

def load_en(path):
    rows = [json.loads(l) for l in Path(path).read_text(encoding='utf-8').splitlines()]
    return [r for r in rows if r['language'] == 'en']

for split in ['dev', 'test']:
    ko = load_ko(f'xnli.{split}.ko.tsv')
    en = load_en(f'xnli.{split}.jsonl')
    print(split, len(ko), len(en), ko[0].keys())
    assert len(ko) == len(en)
    lab_mis = [i for i, (k, e) in enumerate(zip(ko, en)) if k['gold_label'] != e['gold_label']]
    print(f'  label mismatches: {len(lab_mis)}  {lab_mis[:10]}')
    ko_b = {i for i in range(1, len(ko)) if ko[i]['sentence1'] != ko[i-1]['sentence1']}
    en_b = {i for i in range(1, len(en)) if en[i]['promptID'] != en[i-1]['promptID']}
    diff = sorted(ko_b ^ en_b)
    print(f'  boundary mismatches: {len(diff)}  {diff[:10]}')

from transformers import PreTrainedTokenizerFast

OUT = Path('xnli_data')
SPLITS = ['train', 'dev', 'test']
MAX_LEN = 128

ko_by_pid = {}
for split in ['dev', 'test']:
    ko = load_ko(f'xnli.{split}.ko.tsv')
    en = load_en(f'xnli.{split}.jsonl')
    for k, e in zip(ko, en):
        ko_by_pid[e['pairID']] = {
            'sentence1': k['sentence1'],
            'sentence2': k['sentence2'],
            'gold_label': k['gold_label'],
        }
print(f'{len(ko_by_pid)} Korean pairs with IDs')


(OUT / 'ko').mkdir(parents=True, exist_ok=True)
for split in SPLITS:
    en_rows = [json.loads(l) for l in (OUT / 'en' / f'{split}.jsonl').read_text(encoding='utf-8').splitlines()]
    with open(OUT / 'ko' / f'{split}.jsonl', 'w', encoding='utf-8') as f:
        for e in en_rows:
            k = ko_by_pid[e['pairID']]
            assert k['gold_label'] == e['label'], e['pairID']
            f.write(json.dumps({
                'pairID': e['pairID'],
                'promptID': e['promptID'],
                'sentence1': k['sentence1'],
                'sentence2': k['sentence2'],
                'label': e['label'],
                'genre': e['genre'],
            }, ensure_ascii=False) + '\n')
    print(f'ko {split}: {len(en_rows)} pairs')


tok = PreTrainedTokenizerFast.from_pretrained('parallelm/gpt2_small_KO_bpe_8192_parallel10_42')
too_long = []
for split in SPLITS:
    for l in (OUT / 'ko' / f'{split}.jsonl').read_text(encoding='utf-8').splitlines():
        x = json.loads(l)
        n = len(tok.encode(x['sentence1'])) + 1 + len(tok.encode(x['sentence2']))
        if n > MAX_LEN:
            too_long.append((split, x['pairID'], n))
print(f'Korean pairs over {MAX_LEN} tokens: {len(too_long)}  {too_long[:10]}')

# import json
# from pathlib import Path
#
# DROP = {'2102', '2103'}
# OUT = Path('xnli_data')
#
# for lang_dir in sorted(p for p in OUT.iterdir() if p.is_dir()):
#     path = lang_dir / 'train.jsonl'
#     if not path.exists():
#         continue
#     rows = [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines()]
#     kept = [r for r in rows if r['pairID'] not in DROP]
#     with open(path, 'w', encoding='utf-8') as f:
#         for r in kept:
#             f.write(json.dumps(r, ensure_ascii=False) + '\n')
#     print(f'{lang_dir.name}: {len(rows)} -> {len(kept)}')