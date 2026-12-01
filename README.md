# CodeAlpha_FAQ_Chatbot

An FAQ chatbot that matches a customer's question to the closest known question using sentence embeddings, then replies with a curated answer. It includes a Streamlit chat interface.

Built for **Task 2 (Chatbot for FAQs)** of the CodeAlpha Artificial Intelligence internship.

> **ShopEase is a fictional store.** The company name, support email, opening hours, and policies in the answers are made up for the demo.

<!-- Add a screenshot here: ![App screenshot](docs/screenshot.png) -->
<!-- Add your LinkedIn demo video link here -->

## Features

- Understands paraphrased questions (not just keyword matches) using `all-MiniLM-L6-v2` sentence embeddings
- Covers 27 customer-support intents (orders, refunds, payments, delivery, accounts, and more)
- Corrects common typos before matching (for example, "cancle my ordr")
- Says "I'm not sure" for off-topic questions instead of guessing, using an `out_of_scope` class plus a similarity threshold
- Streamlit chat UI with example questions and an optional debug view (matched intent and score)

## How it works

1. **Questions come from the dataset.** About 27,000 example questions from the Bitext customer-support dataset are embedded once with `all-MiniLM-L6-v2`. Extra hand-written phrases (for weak intents and for off-topic questions) are added at startup.
2. **A user question is matched to an intent.** The input is spell-corrected and embedded. For each intent, the bot averages the similarity of its three closest examples, and the best-scoring intent wins.
3. **Off-topic questions are rejected.** If the winning class is `out_of_scope`, or the score is below 0.40, the bot asks the user to rephrase.
4. **Answers are curated.** The dataset's own replies are LLM-generated templates with placeholders and invented details, so `answers.py` holds one short, hand-written answer per intent.

An earlier baseline used TF-IDF with cosine similarity (NLTK preprocessing). It is kept in `experiments/` for comparison.

## Dataset

- **Questions:** [Bitext customer support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) on Hugging Face. See the dataset page for its license terms.
- **Answers:** written by me (`answers.py`).
- **Extra phrases:** a small set of hand-written training phrases in `embedbot.py` (`EXTRA`), added for weak intents and off-topic examples.

## Results

| Test set | Method | Accuracy | Comment |
|---|---|---|---|
| Dataset's own held-out split | TF-IDF + cosine | 97.9% | Inflated: the dataset is built from near-duplicate templates |
| Hand-written dev set (15 questions) | TF-IDF top-1 | 8/15 (53%) | |
| Hand-written dev set (15 questions) | Embeddings top-1 | 11/15 (73%) | Embeddings beat TF-IDF on paraphrases |
| **Independent final test (26 questions)** | **Embeddings + curated answers + spell correction** | **76.9% (20/26)** | **72.7% in-domain (16/22), 100% off-topic rejected (4/4)** |

Notes on how to read these numbers:

- The final test set was **not used for tuning** and does not overlap with the training phrases. Its questions were drafted with AI assistance, so it is a small and imperfect test.
- With only 26 questions, one miss moves the score by about 4 points, so treat 77% as a rough range rather than a precise figure.
- An earlier 40-question dev set reached 90% after tuning, but because the bot was tuned on it, that number is not reported as a result.
- The `v1.0` tag is the version that was evaluated. The `main` branch adds a few `track_order` phrases (v2) that have **not** been re-evaluated on an independent set.

## Known limitations

- **Neighbouring intents get confused.** For example, delivery time vs. tracking, and refunds vs. reviews. Four of the six final-test misses are of this kind.
- **Some wrong answers are confident.** "How do I rate a product?" is matched to refunds at a score of 0.87, so the threshold cannot catch it.
- **No conversation memory.** Each message is answered on its own, so follow-ups such as "yes" or "what about the second one?" are not understood.
- **Templated training data.** The dataset covers narrow phrasings (for example, `edit_account` only mentions "details on a pro account"), so I added extra phrases by hand for the weakest intents.
- **Single store, English only.**

## Setup

```bash
git clone https://github.com/Tala-AlHalabi/CodeAlpha_FAQ_Chatbot.git
cd CodeAlpha_FAQ_Chatbot

python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt

python dataset_download.py      # downloads the dataset to data/faq_data.csv
python build_embeddings.py      # builds data/emb.npy (takes a minute or two)
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Evaluate

```bash
python evaluate.py                      # hand-written dev set (data/test_questions.csv)
python evaluate.py data/final_test.csv  # independent final test set
```

The script prints overall accuracy, in-domain accuracy, off-topic rejection rate, and every miss.

## Project structure

```
CodeAlpha_FAQ_Chatbot/
├── app.py                 # Streamlit chat UI
├── embedbot.py            # embedding matcher, spell correction, fallback logic
├── answers.py             # curated answer for each intent
├── evaluate.py            # evaluation script
├── build_embeddings.py    # builds data/emb.npy
├── dataset_download.py    # downloads the Bitext dataset
├── requirements.txt
├── data/
│   ├── test_questions.csv # hand-written dev set (40 questions)
│   └── final_test.csv     # independent final test (26 questions)
└── experiments/           # TF-IDF baseline and exploration scripts
```

## Future work

- Try a larger embedding model, or fine-tune one on the intent labels
- Add a reranker for the top candidate intents
- Ask a clarifying question when the top two intents score almost the same
- Write more varied examples for weak intents (reviews, tracking, return policy)
- Build a larger test set from real user questions

## Credits

- Questions: Bitext customer-support dataset (Hugging Face)
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Built during the CodeAlpha AI internship
