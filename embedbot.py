# embedbot.py
import re
import difflib
from collections import Counter

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from answers import ANSWERS

THRESHOLD = 0.40
OOS = "out_of_scope"
KEEP = {"paypal", "apple", "visa", "mastercard", "google"}  # never "correct" these

EXTRA = {
    "edit_account": [
        "update my email address", "change my phone number",
        "edit my profile details", "change the name on my account",
        "I typed my email wrong, how do I fix it", "update my contact information",
        "modify my personal details", "change the address saved on my profile",
        "where is my package", "where is my package right now",
        "where's my parcel", "where is my order",
        "I want to know where my package is", "package tracking",
    ],
    "switch_account": [
        "upgrade my plan", "move me to the premium plan",
        "downgrade my subscription tier", "switch to a different plan",
    ],
    "track_order": [
        "where is my parcel", "has my package shipped yet",
        "what is the status of my delivery", "I want to track my shipment",
        "when will my order get to me", "where is my order right now",
        "my parcel is late, where is it", "I haven't received my order yet",
        "I need to find my shipment",
        "my order still hasn't arrived", "it's been a week and nothing has come",
    ],
    "payment_issue": [
        "my card got charged two times", "my payment was declined",
        "payment did not go through", "I see a double charge on my statement",
        "the money was taken twice",
        "I was billed twice for the same purchase",
        "there is an extra charge on my credit card",
        "my card was charged the wrong amount",
    ],
    "track_refund": [
        "how long until I get my money refunded", "status of my refund",
        "my refund has not arrived", "when will my refund be processed",
    ],
    "change_shipping_address": [
        "I entered the wrong street name at checkout",
        "the delivery address is incorrect, how do I fix it",
        "ship it to my office instead", "update the address for my shipment",
        "I made a mistake in my delivery address",
        "I typed the wrong apartment number", "the street number I gave is incorrect",
    ],
    "delete_account": [
        "remove my account permanently", "I want to close my profile for good",
        "erase my personal data from your system",
    ],
    "check_payment_methods": [
        "which payment options are available", "can I pay with a debit card",
        "do you accept bank transfers",
    ],
    "complaint": [
        "I want to file a complaint about the service",
        "your customer service is terrible",
        "I received a broken item and I'm furious",
        "the product I received was damaged", "I'm very disappointed with my purchase",
        "nobody replied to my messages", "I've been ignored by your support team",
    ],

    OOS: [
        "what's the weather today", "tell me a joke", "who won the football match",
        "how do I reset my router", "what is the capital of France",
        "recommend a good movie", "how do I fix my wifi", "what time is it",
        "translate this to Spanish", "who is the president",
        "my car makes a strange noise", "how do I repair a flat tire",
        "my phone battery drains fast", "my computer is running slowly",
        "how do I install windows", "what's a good recipe for pasta",
        "how many calories are in an apple", "what's the score of the game",
        "I have a headache, what should I take", "how do I learn to play guitar",
        "what's the tallest mountain in the world", "explain quantum physics",
        "how do I lose weight", "book me a flight to Paris",
        "play some music", "what is the meaning of life",
    ],
}


def fix_ph(text):
    return re.sub(r"\{\{(.*?)\}\}", lambda m: f"your {m.group(1).lower()}", text)


class EmbedBot:
    def __init__(self, csv_path="data/faq_data.csv", emb_path="data/emb.npy"):
        self.df = pd.read_csv(csv_path)
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        emb = np.load(emb_path)
        intents = self.df["intent"].tolist()

        extra_texts = [t for ts in EXTRA.values() for t in ts]
        extra_intents = [i for i, ts in EXTRA.items() for _ in ts]
        extra_emb = self.model.encode(extra_texts, normalize_embeddings=True)

        self.emb = np.vstack([emb, extra_emb])
        self.intents = np.array(intents + extra_intents)
        self.idx = {i: np.where(self.intents == i)[0] for i in set(self.intents)}

        missing = sorted(set(self.idx) - set(ANSWERS) - {OOS})
        if missing:
            print("WARNING: no curated answer for:", missing)

        d = self.df.assign(n_ph=self.df["response"].str.count(r"\{\{"))
        d = d.sort_values(["intent", "n_ph"]).drop_duplicates("intent")
        self.fallback = dict(zip(d["intent"], d["response"]))

        # Vocabulary for spell correction (frequent words only, plus our extra phrases)
        words = Counter(
            w
            for t in self.df["instruction"]
            for w in re.findall(r"[a-z]+", re.sub(r"\{\{.*?\}\}", "", str(t)).lower())
        )
        self.vocab = {w for w, c in words.items() if c >= 30}
        for t in extra_texts:
            self.vocab.update(re.findall(r"[a-z]+", t.lower()))
        self.vocab.update(KEEP)

    def correct(self, text):
        out = []
        for tok in text.split():
            core = re.sub(r"[^a-z]", "", tok.lower())
            if len(core) > 3 and core not in self.vocab:
                m = difflib.get_close_matches(core, self.vocab, n=1, cutoff=0.8)
                if m:
                    tok = tok.lower().replace(core, m[0])
            out.append(tok)
        return " ".join(out)

    def ask(self, question, k=3):
        question = self.correct(question)
        q = self.model.encode([question], normalize_embeddings=True)[0]
        sims = self.emb @ q
        scores = {i: float(np.sort(sims[ix])[-k:].mean()) for i, ix in self.idx.items()}
        intent = max(scores, key=scores.get)
        score = scores[intent]
        if intent == OOS or score < THRESHOLD:
            return "Sorry, I'm not sure about that. Could you rephrase?", None, score
        answer = ANSWERS.get(intent) or fix_ph(self.fallback[intent])
        return answer, intent, score


if __name__ == "__main__":
    bot = EmbedBot()
    print("Bot ready. Type 'quit' to exit.")
    while True:
        q = input("You: ").strip()
        if q.lower() in {"quit", "exit"}:
            break
        answer, intent, score = bot.ask(q)
        print(f"Bot: {answer}\n     [intent={intent}, score={score:.2f}]\n")