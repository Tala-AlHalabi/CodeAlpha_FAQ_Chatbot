# chatbot.py
import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

for pkg in ["stopwords", "wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)

STOP = set(stopwords.words("english")) - {"not", "no", "cancel"}
LEMMA = WordNetLemmatizer()
THRESHOLD = 0.25  # below this similarity, the bot admits it doesn't know

def clean(text):
    text = re.sub(r"\{\{.*?\}\}", " ", str(text))
    text = re.sub(r"[^a-z\s]", " ", text.lower())
    return " ".join(LEMMA.lemmatize(t) for t in text.split() if t not in STOP)

def fix_placeholders(text):
    # Turn {{Order Number}} into "your order number", etc.
    return re.sub(r"\{\{(.*?)\}\}", lambda m: f"your {m.group(1).lower()}", text)

class FAQBot:
    def __init__(self, csv_path="data/faq_data.csv"):
        self.df = pd.read_csv(csv_path)
        self.df["clean"] = self.df["instruction"].apply(clean)
        self.vec = TfidfVectorizer(ngram_range=(1, 2))
        self.X = self.vec.fit_transform(self.df["clean"])

    def ask(self, question):
        q = self.vec.transform([clean(question)])
        sims = cosine_similarity(q, self.X)[0]
        i = sims.argmax()
        score = float(sims[i])
        if score < THRESHOLD:
            return "Sorry, I'm not sure about that. Could you rephrase?", None, score
        row = self.df.iloc[i]
        return fix_placeholders(row["response"]), row["intent"], score

if __name__ == "__main__":
    bot = FAQBot()
    print("FAQ Bot ready. Type 'quit' to exit.")
    while True:
        q = input("You: ").strip()
        if q.lower() in {"quit", "exit"}:
            break
        answer, intent, score = bot.ask(q)
        print(f"Bot: {answer}\n     [intent={intent}, score={score:.2f}]\n")