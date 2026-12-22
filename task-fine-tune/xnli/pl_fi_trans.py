import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from glob import glob
from google.cloud import translate_v3 as translate
from tqdm import tqdm


# PROJECT = 'translate-511903'
# LOCATION = "global"
# PARENT = f"projects/{PROJECT}/locations/{LOCATION}"
# MODEL = f"{PARENT}/models/general/nmt"
#
# DATA = Path("xnli_data")
# os.makedirs('xnli_data/fi', exist_ok=True)
# os.makedirs('xnli_data/pl', exist_ok=True)
# SPLITS = ["train", "dev", "test"]
# TARGETS = ["fi", "pl"]
# BATCH_SIZE = 100
# MAX_WORKERS = 8
#
# client = translate.TranslationServiceClient()
#
#
# def load(lang, split):
#     path = DATA / f"{lang}/{split}.jsonl"
#     return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
#
#
# def build_units():
#     """Every English sentence to translate, keyed so premises are translated once."""
#     units = {}
#     for split in SPLITS:
#         for x in load("en", split):
#             pkey = f"p:{x['promptID']}"
#             if pkey not in units:
#                 units[pkey] = x["sentence1"]
#             units[f"h:{x['pairID']}"] = x["sentence2"]
#     return units
#
#
# def translate_batch(keys, texts, target, retries=5):
#     for attempt in range(retries):
#         try:
#             resp = client.translate_text(request={
#                 "parent": PARENT,
#                 "model": MODEL,
#                 "contents": texts,
#                 "mime_type": "text/plain",      # plain text: no HTML escaping in the output
#                 "source_language_code": "en",
#                 "target_language_code": target,
#             })
#             out = [t.translated_text.strip() for t in resp.translations]
#             assert len(out) == len(texts)
#             return keys, out
#         except Exception as ex:
#             tqdm.write(f"[batch {keys[0]}..] attempt {attempt + 1} failed: "
#                        f"{type(ex).__name__}: {ex}")
#             time.sleep(2 ** attempt)
#     return keys, None
#
#
# def run_target(lang, units, limit=None):
#     cache_path = DATA / f"{lang}.gt.cache.jsonl"
#     done = {}
#     if cache_path.exists():
#         for line in cache_path.read_text(encoding="utf-8").splitlines():
#             x = json.loads(line)
#             done[x["key"]] = x["text"]
#
#     todo = [k for k in units if k not in done]
#     if limit:
#         todo = todo[:limit]
#     n_chars = sum(len(units[k]) for k in todo)
#     print(f"[{lang}] {len(done)} cached, {len(todo)} to translate, {n_chars:,} characters")
#
#     batches = [todo[i:i + BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)]
#     with cache_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(MAX_WORKERS) as ex:
#         futs = [ex.submit(translate_batch, b, [units[k] for k in b], lang) for b in batches]
#         for fut in tqdm(as_completed(futs), total=len(futs), desc=lang):
#             keys, outs = fut.result()
#             if outs is None:
#                 tqdm.write(f"[FAIL] batch starting {keys[0]} ({len(keys)} units)")
#                 continue
#             for k, t in zip(keys, outs):
#                 if limit:
#                     tqdm.write(f"{k}\n  EN: {units[k]}\n  {lang.upper()}: {t}")
#                 f.write(json.dumps({"key": k, "text": t}, ensure_ascii=False) + "\n")
#                 done[k] = t
#             f.flush()
#
#     missing = [k for k in units if k not in done]
#     if missing:
#         print(f"[{lang}] {len(missing)} units missing, rerun to retry")
#         return
#
#
#     for split in SPLITS:
#         out = DATA / f"{lang}/{split}.jsonl"
#         with out.open("w", encoding="utf-8") as f:
#             for x in load("en", split):
#                 f.write(json.dumps({
#                     "pairID": x["pairID"],
#                     "promptID": x["promptID"],
#                     "sentence1": done[f"p:{x['promptID']}"],
#                     "sentence2": done[f"h:{x['pairID']}"],
#                     "label": x["label"],
#                     "genre": x["genre"],
#                 }, ensure_ascii=False) + "\n")
#         print(f"[{lang}] wrote {out}")
#
#
#
#
# units = build_units()
# n_p = sum(k.startswith("p:") for k in units)
# total_chars = sum(len(t) for t in units.values())
# print(f"{len(units)} units per language ({n_p} premises, {len(units) - n_p} hypotheses), "
#       f"{total_chars:,} characters")
#
# run_target('pl', units)
from transformers import PreTrainedTokenizerFast
fs = glob('xnli_data/fi/*.jsonl')

tokenizer = PreTrainedTokenizerFast.from_pretrained(f'parallelm/gpt2_small_FI_bpe_8192_parallel10_42')
for f in fs:
    lines = Path(f).read_text().strip().split('\n')
    for l in lines:
        sent1 = json.loads(l)['sentence1']
        sent2 = json.loads(l)['sentence2']
        if len(tokenizer.encode(sent1))>120 or len(tokenizer.encode(sent2))>120:
            print('oh no')