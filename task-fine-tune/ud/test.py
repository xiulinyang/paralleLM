from pathlib import Path
print(len(Path('ud_data/fold0/en/test.conllu').read_text().strip().split("\n\n")))
