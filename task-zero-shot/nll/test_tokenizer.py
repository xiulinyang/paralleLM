from transformers import PreTrainedTokenizerFast
tok = PreTrainedTokenizerFast.from_pretrained("parallelm/gpt2_small_EN_superbpe_32768_parallel10_42")
lines = open("data/flores_filtered/EN.txt", encoding="utf-8").read().strip().split("\n")
print(len(tok), sum(len(tok(l).input_ids) for l in lines))