import pandas as pd
eval='flores'
result = f'nll_results_parallel10_{eval}/results_{eval}.csv'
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
        'value': res['nll'],
    })

out = pd.DataFrame(rows, columns=['language', 'vocab_size', 'data_size', 'model_size', 'tokenization', 'value'])
out.to_csv(f'nll_{eval}_results.tsv', sep='\t', index=False)
print(out.shape)