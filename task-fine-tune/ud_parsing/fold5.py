import os
import random
from pathlib import Path
languages=['ar', 'de', 'en', 'fi', 'fr', 'ko', 'pl', 'ru', 'tr', 'zh']
seed = 42
random.seed(seed)
k=5

def read_blocks(path):
    blocks, cur = {}, []
    if 'zh' in path:
        id_name = '# sent_id'
    else:
        id_name = "# parallel_id"
    for line in Path(path).read_text(encoding="utf-8").split("\n"):
        if line.strip() == "":
            if cur:
                sid = next(l.split("=", 1)[1].split('/')[-1].strip() for l in cur if l.startswith(id_name))
                blocks[sid] = "\n".join(cur) + "\n"
                cur = []
        else:
            cur.append(line)
    if cur:
        sid = next(l.split("=", 1)[1].split('/')[-1].strip() for l in cur if l.startswith(id_name))
        blocks[sid] = "\n".join(cur) + "\n"
    return blocks



def write_split(data, output, split_name, ids):
    with open(f"{output}/{split_name}.conllu", "w", encoding="utf-8") as f:
        f.write("\n".join(data[s] for s in ids) + "\n")


lang_id_map={}
lang_data={}
for lang in languages:
    data = read_blocks(f'ud_data/{lang}/test.conllu')
    lang_data[lang]=data
    assert len(data)==1000
    lang_id_map[lang]=list(data.keys())


common = sorted(set.intersection(*(set(b) for b in lang_id_map.values())))
print(len(common))
to_exclude = ['n01003010', 'n01091019', 'n01111021', 'n02081019', 'w01045003']

common = [x for x in common if x not in to_exclude]
order = common[:]
random.shuffle(order)
folds = [order[i::k] for i in range(k)]

for i in range(k):
    test = folds[i]
    rest = [s for j, f in enumerate(folds) if j != i for s in f]
    dev = random.sample(rest, 95)
    dev_set = set(dev)
    train = [s for s in rest if s not in dev_set]
    for lang, d in lang_data.items():
        out = f"ud_data/fold{i}/{lang}"
        os.makedirs(out, exist_ok=True)
        write_split(d, out, "train", train)
        write_split(d, out, "dev", dev)
        write_split(d, out, "test", test)
    print(f"fold {i}: train={len(train)} dev={len(dev)} test={len(test)}")

# from pathlib import Path
#
# def sent_ids(path):
#     out = []
#     for block in Path(path).read_text(encoding="utf-8").strip().split("\n\n"):
#         meta = dict(l[2:].split(" = ", 1) for l in block.split("\n") if l.startswith("# ") and " = " in l)
#         sid = meta["parallel_id"].split("/")[-1] if "parallel_id" in meta else meta["sent_id"]
#         out.append(sid.strip())
#     return out
#
# langs = ["ar", "de", "en", "fi", "fr", "ko", "pl", "ru", "tr", "zh"]
#
# # 1. every sentence is tested exactly once
# all_test = [s for i in range(5) for s in sent_ids(f"ud_data/fold{i}/en/test.conllu")]
# assert len(all_test) == len(set(all_test)) == 995
#
# # 2. folds are parallel across languages
# for i in range(5):
#     for split in ["train", "dev", "test"]:
#         ref = sorted(sent_ids(f"ud_data/fold{i}/en/{split}.conllu"))
#         for lang in langs:
#             assert sorted(sent_ids(f"ud_data/fold{i}/{lang}/{split}.conllu")) == ref, (i, split, lang)
# print("ok")