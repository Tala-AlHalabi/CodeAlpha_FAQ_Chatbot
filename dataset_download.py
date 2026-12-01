from datasets import load_dataset

ds = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")
df = ds["train"].to_pandas()

print(df.shape)
print(df.columns.tolist())
print(df.head())

df.to_csv("faq_data.csv", index=False)