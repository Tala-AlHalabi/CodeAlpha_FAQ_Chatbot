import re, pandas as pd
from collections import Counter

df = pd.read_csv("data/faq_data.csv")
found = Counter(p for r in df["response"] for p in re.findall(r"\{\{.*?\}\}", r))
for p, n in found.most_common(30):
    print(n, p)