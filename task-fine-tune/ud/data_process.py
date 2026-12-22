import json
import os
from glob import glob
from conllu import parse
from pathlib import Path
from tqdm import tqdm
import random
from transformers import PreTrainedTokenizerFast
random.seed(42)

langs = ['English','Arabic',  'Chinese', 'Turkish', 'German',
         'French', 'Russian', 'Polish', 'Korean', 'Finnish']


lang_pair = {
    'English': 'en',
    'Arabic': 'ar',
    'Chinese': 'zh',
    'Turkish': 'tr',
    'German': 'de',
    'French': 'fr',
    'Russian': 'ru',
    'Polish': 'pl',
    'Korean': 'ko',
    'Finnish': 'fi'
}
#
# lang_word_map = {}
# lang_token_map = {}
# for lang in langs:
#     lang_code = lang_pair[lang]
#     lang_code_upper = lang_code.upper()
#     tokenizer = PreTrainedTokenizerFast.from_pretrained(f'parallelm/gpt2_small_{lang_code_upper}_bpe_8192_parallel10_42')
#     os.makedirs(f'ud_data/{lang_code}', exist_ok=True)
#     lang_split = []
#     lang_token_map[lang]=0
#     lang_word_map[lang]=0
#     lang_files = sorted(glob(f'/Users/xiulinyang/Desktop/UD/UD_{lang}-*/*conllu'))
#     for lf in tqdm(lang_files):
#         texts = Path(lf).read_text().strip().split('\n\n')
#         random.shuffle(texts)
#         if 'GSD' in lf:
#             for t in texts:
#
#                 sent_t = parse(t)[0]
#                 res = get_word_spans(sent_t)
#                 if res is None:
#                     continue
#                 sent = ' '.join([token['form'] for token in parse(t)[0]])
#                 n_tokens = len(tokenizer.encode(sent))
#                 n_words = len([token['id'] for token in parse(t)[0] if type(token['id'])==int])
#                 if n_tokens<100:
#
#                     lang_token_map[lang]+=n_tokens
#                     lang_word_map[lang]+=n_words
#                     lang_split.append((t,n_words))
#                 if lang_word_map[lang]>113000:
#                     break
#         else:
#             for t in texts:
#                 sent_t = parse(t)[0]
#                 res = get_word_spans(sent_t)
#                 if res is None:
#                     continue
#
#                 sent = ' '.join([token['form'] for token in parse(t)[0]])
#                 n_words = len([token['id'] for token in parse(t)[0] if type(token['id'])==int])
#                 n_tokens = len(tokenizer.encode(sent))
#                 if 'GUM' in lf:
#                     if parse(t)[0].metadata['sent_id'].split('_')[1] in ['interview', 'podcast', 'reddit', 'speech', 'vlog',
#                                                                          'letter', 'court', 'poetry', 'threat',
#                                                                          'dictionary', 'conversation', 'voyage', 'whow']:
#                         continue
#
#                 if n_tokens<100:
#                     lang_token_map[lang]+=n_tokens
#                     lang_word_map[lang]+=n_words
#                     lang_split.append((t,n_words))
#
#                 if lang_word_map[lang]>113000:
#                     break
#
#
#
#
#     with open(f'ud_data/{lang_code}/train.conllu', 'w') as train, open(f'ud_data/{lang_code}/dev.conllu', 'w') as dev:
#         random.shuffle(lang_split)
#         dev_length = 0
#         train_split = []
#         dev_split = []
#         train_length = 0
#         for text, text_length in lang_split:
#             if dev_length<15000:
#                 dev_split.append(text)
#                 dev_length+=text_length
#             else:
#                 train_split.append(text)
#                 train_length+=text_length
#
#         train.write('\n\n'.join(train_split))
#         dev.write('\n\n'.join(dev_split))
#
#     print(lang, dev_length, train_length)
#
# print(lang_word_map)
langs=['en', 'ar', 'de', 'tr', 'fr', 'ru', 'zh', 'fi', 'pl', 'ko' ]
for lang in tqdm(langs):
    lang_code = lang.upper()
    tokenizer = PreTrainedTokenizerFast.from_pretrained(
        f'parallelm/gpt2_small_{lang_code}_bpe_8192_parallel10_42')

    test = Path(f'ud_data/{lang}/test.conllu').read_text().strip().split('\n\n')
    for t in test:
        sent_t = parse(t)[0]
        sent = ' '.join([token['form'] for token in parse(t)[0]])
        n_tokens = len(tokenizer.encode(sent))
        if n_tokens>128:
            # print(t)
            # print(tokenizer.encode(sent))
            # print(tokenizer.decode(tokenizer.encode(sent)))
            print(lang)
            # print(n_tokens)
langs = ['ar', 'de', 'en', 'fi', 'fr', 'ko', 'pl', 'ru', 'tr', 'zh']
too_long = set()
for lang in tqdm(langs):
    tok = PreTrainedTokenizerFast.from_pretrained(
        f'parallelm/gpt2_small_{lang.upper()}_unigram_8192_parallel10_42')
    for block in Path(f'ud_data/{lang}/test.conllu').read_text(encoding='utf-8').strip().split('\n\n'):
        sent = parse(block)[0]
        words = [t['form'] for t in sent if isinstance(t['id'], int)]       # syntactic words only
        n = len(tok(words, is_split_into_words=True, add_special_tokens=False)['input_ids'])
        if n > 128:
            sid = sent.metadata.get('parallel_id', sent.metadata['sent_id']).split('/')[-1]
            too_long.add(sid)
            print(lang, sid, n)
print(len(too_long), sorted(too_long))