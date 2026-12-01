# compare.py
import os, re
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from chatbot import FAQBot, clean

TESTS = [
    ("how do I get my money back?", "get_refund"),
    ("where is my package?", "track_order"),
    ("I want to change my email on my account", "edit_account"),
    ("can I talk to a real person?", "contact_human_agent"),
    ("I forgot my password", "recover_password"),
    ("I want to stop my order", "cancel_order"),
    ("send my parcel to a different address", "change_shipping_address"),
    ("I was charged twice", "payment_issue"),
    ("do you accept paypal?", "check_payment_methods"),
    ("I need a copy of my receipt", "get_invoice"),
    ("how long will shipping take?", "delivery_period"),
    ("I want to close my account", "delete_account"),
    ("I'm unhappy with the service", "complaint"),
    ("sign me up for your newsletter", "newsletter_subscription"),
    ("when will my refund arrive?", "track_refund"),
]

def vote(sims, intents, k=5):
    top = np.argsort(sims)[-k:]
    votes = {}
    for i in top:
        votes[intents[i]] = votes.get(intents[i], 0) + sims[i]
    return max(votes, key=votes.get)

bot = FAQBot()
df = bot.df
intents = df["intent"].values

# Embeddings (cached so you only wait once)
model = SentenceTransformer("all-MiniLM-L6-v2")
texts = df["instruction"].apply(lambda t: re.sub(r"\{\{.*?\}\}", "", str(t))).tolist()
if os.path.exists("data/emb.npy"):
    emb = np.load("data/emb.npy")
else:
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    np.save("data/emb.npy", emb)

scores = {"tfidf_top1": 0, "tfidf_vote": 0, "embed_top1": 0, "embed_vote": 0}
for q, gold in TESTS:
    s_t = cosine_similarity(bot.vec.transform([clean(q)]), bot.X)[0]
    s_e = emb @ model.encode([q], normalize_embeddings=True)[0]
    preds = {
        "tfidf_top1": intents[s_t.argmax()],
        "tfidf_vote": vote(s_t, intents),
        "embed_top1": intents[s_e.argmax()],
        "embed_vote": vote(s_e, intents),
    }
    for name, p in preds.items():
        scores[name] += p == gold
    print(f"{q!r}\n   gold={gold}  " + "  ".join(f"{n}={p}" for n, p in preds.items()))

print()
for name, n in scores.items():
    print(f"{name}: {n}/{len(TESTS)}")