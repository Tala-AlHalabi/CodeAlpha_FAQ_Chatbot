# evaluate.py
# Usage:  python evaluate.py                  (scores test_questions.csv)
#         python evaluate.py final_test.csv   (scores your own fresh test set)
import sys
import pandas as pd
import os
from embedbot import EmbedBot, OOS

EQUIV = {"check_invoice": "get_invoice"}  # near-duplicate intents counted as equal

path = sys.argv[1] if len(sys.argv) > 1 else "data/test_questions.csv"
test = pd.read_csv(path)
test["intent"] = test["intent"].replace(EQUIV)

bot = EmbedBot()

rows = []
for q, gold in zip(test["question"], test["intent"]):
    _, intent, score = bot.ask(q)
    pred = intent if intent else OOS
    pred = EQUIV.get(pred, pred)
    rows.append((q, gold, pred, score, pred == gold))

res = pd.DataFrame(rows, columns=["question", "gold", "pred", "score", "correct"])

in_domain = res[res["gold"] != OOS]
oos = res[res["gold"] == OOS]
print(f"File: {path}")
print(f"Overall accuracy:      {res['correct'].mean():.1%} ({res['correct'].sum()}/{len(res)})")
print(f"In-domain accuracy:    {in_domain['correct'].mean():.1%} ({in_domain['correct'].sum()}/{len(in_domain)})")
if len(oos):
    print(f"Off-topic rejected:    {oos['correct'].mean():.1%} ({oos['correct'].sum()}/{len(oos)})")

print("\nMisses:")
for _, r in res[~res["correct"]].iterrows():
    print(f"  {r.question!r}\n     gold={r.gold}  pred={r.pred}  score={r.score:.2f}")

out_name = "eval_results_" + os.path.basename(path)
res.to_csv(out_name, index=False)
print(f"\nSaved full results to {out_name}")