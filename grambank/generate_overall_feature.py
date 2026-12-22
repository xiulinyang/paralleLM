import pandas as pd


de_tsv = "german_grambank_values.tsv"
out = "grambank_scores_with_DE.tsv"

glotto = {"EN": "stan1293", "FR": "stan1290", "RU": "russ1263", "PL": "poli1260", "FI": "finn1318",
          "ZH": "mand1415", "AR": "stan1318", "TR": "nucl1301", "KO": "kore1280"}
domains = {"fusion": "Boundness", "flexivity": "Flexivity", "gender_nc": "Gender_or_Noun_Class",
           "locus_of_marking": "Locus_of_Marking", "word_order": "Word_Order"}

params = pd.read_csv(f"parameters.csv", dtype=str).set_index("ID")
vals = pd.read_csv(f"values.csv", dtype=str)
vals = vals[vals.Language_ID.isin(glotto.values())]
vals["language"] = vals.Language_ID.map({g: l for l, g in glotto.items()})
de = pd.read_csv(de_tsv, sep="\t", dtype=str).assign(language="DE")
vals = pd.concat([vals[["language", "Parameter_ID", "Value"]], de[["language", "Parameter_ID", "Value"]]])
vals["x"] = pd.to_numeric(vals.Value, errors="coerce")   # "?" -> NaN
vals = vals.dropna(subset=["x"])

res = {}
for name, col in domains.items():
    w = pd.to_numeric(params[col], errors="coerce").dropna().rename("w")
    d = vals.merge(w, left_on="Parameter_ID", right_index=True)
    d["t"] = d.x.where(d.w == 1, (1 - d.x).where(d.w == 0, 0.5 * d.x))
    d["n"] = d.w.map(lambda v: 0.5 if v == 0.5 else 1.0)
    g = d.groupby("language")
    res[name] = (g.t.sum() / g.n.sum()).round(4)

res = pd.DataFrame(res).sort_index().rename_axis("language").reset_index()
print(res.to_string(index=False))
res.to_csv(out, sep="\t", index=False)