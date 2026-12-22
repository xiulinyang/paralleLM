import pandas as pd
eval='parallel10'
result = f'ks_results/test_n.csv'
df = pd.read_csv(result).drop_duplicates('model_name', keep='last')

rows = []
for res in df.to_dict(orient='records'):
    parts = res['model_name'].split('_')
    rows.append({
        'language': parts[2],
        'vocab_size': int(parts[4]),
        'data_size': '20M',
        'model_size': parts[1],
        'tokenization': parts[3],
        'value': res['KS'],
    })

out = pd.DataFrame(rows, columns=['language', 'vocab_size', 'data_size', 'model_size', 'tokenization', 'value'])
out.to_csv(f'ks_{eval}_results.tsv', sep='\t', index=False)
print(out.shape)