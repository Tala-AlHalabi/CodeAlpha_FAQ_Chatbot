import pandas as pd
print(sorted(pd.read_csv("data/faq_data.csv")["intent"].unique()))