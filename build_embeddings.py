# build_embeddings.py - run once after downloading the dataset
import re
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

df = pd.read_csv("data/faq_data.csv")
texts = df["instruction"].apply(lambda t: re.sub(r"\{\{.*?\}\}", "", str(t))).tolist()

model = SentenceTransformer("all-MiniLM-L6-v2")
emb = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
np.save("data/emb.npy", emb)
print("Saved data/emb.npy", emb.shape)