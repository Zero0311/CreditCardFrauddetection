"""Downloads the public ULB credit card fraud dataset (OpenML id 1597) and saves creditcard.csv.
pip install pandas pyarrow    then:    python get_creditcard.py
"""
import pandas as pd

URL = "https://data.openml.org/datasets/0000/1597/dataset_1597.pq"
df = pd.read_parquet(URL)
df["Class"] = pd.to_numeric(df["Class"].astype(str)).astype(int)
need = ["Time", "Amount", "Class"] + [f"V{i}" for i in range(1, 29)]
missing = [c for c in need if c not in df.columns]
assert not missing, f"missing columns: {missing}; found {list(df.columns)}"
df = df[["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]]
df.to_csv("creditcard.csv", index=False)
print(len(df), "rows,", int(df["Class"].sum()), "frauds ->", "creditcard.csv")
