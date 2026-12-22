import pandas as pd

df = pd.read_csv("parameters.csv")

cols = [
    "ID",
    "Name",
    "Boundness",
    "Flexivity",
    "Gender_or_Noun_Class",
    "Locus_of_Marking",
    "Word_Order",
    "Informativity"
]

df = df[cols]
df.to_csv("parameters_cleaned.csv", index=False)