import pandas as pd
df = pd.read_csv("data/faq_data.csv")
for intent in ["edit_account", "switch_account", "track_order"]:
    print("\n==", intent, "==")
    print(df[df["intent"] == intent]["instruction"].sample(8, random_state=1).to_string())