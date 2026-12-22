

for lang in LANGS:
    ok = set(data[lang])
    name = f'parallelm/gpt2_small_{lang.upper()}_superbpe_8192_parallel10_42'
    tokenizer = PreTrainedTokenizerFast.from_pretrained(name)
    keep = set()
    for pid, info in data[lang].items():
        n = (len(tokenizer.encode(info['sentence1']))
             + len(tokenizer.encode(info['sentence2'])) + SEP)
        if n <= MAX_LEN:
            keep.add(pid)
    print(f'{lang}: {len(keep)}/{len(data[lang])} fit')