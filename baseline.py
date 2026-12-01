# baseline.py
import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

for pkg in ["stopwords", "wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)

df = pd.read_csv("data/faq_data.csv")

# --- Explore ---
print("Intents:", df["intent"].nunique(), "| Categories:", df["category"].nunique())
print(df["category"].value_counts(), "\n")

# --- Clean ---
stop = set(stopwords.words("english")) - {"not", "no", "cancel"}
lemma = WordNetLemmatizer()

def clean(text):
    text = re.sub(r"\{\{.*?\}\}", " ", str(text))   # remove placeholders
    text = re.sub(r"[^a-z\s]", " ", text.lower())   # keep letters only
    tokens = [lemma.lemmatize(t) for t in text.split() if t not in stop]
    return " ".join(tokens)

df["clean"] = df["instruction"].apply(clean)

# --- Split ---
train, test = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df["intent"]
)

# --- TF-IDF + cosine similarity ---
vec = TfidfVectorizer(ngram_range=(1, 2))
X_train = vec.fit_transform(train["clean"])
X_test = vec.transform(test["clean"])

sims = cosine_similarity(X_test, X_train)
best = sims.argmax(axis=1)
pred_intent = train["intent"].iloc[best].values

acc = (pred_intent == test["intent"].values).mean()
print(f"Top-1 intent accuracy: {acc:.3f}")