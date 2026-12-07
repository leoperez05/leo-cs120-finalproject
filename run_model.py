"""Score messages using the pretrained TextDetox model on Hugging Face."""
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_name = "textdetox/bert-multilingual-toxicity-classifier"
revision = "8fe5526e9c6b69cf1a615104a2ad037fb266c670"

tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
model = AutoModelForSequenceClassification.from_pretrained(model_name, revision=revision)
model.eval()

data = pd.read_csv("messages.csv")
scores = []

for message in data["Message"]:
    inputs = tokenizer(str(message), return_tensors="pt", truncation=True)
    with torch.no_grad():
        output = model(**inputs)
    probabilities = torch.softmax(output.logits, dim=1)
    scores.append(probabilities[0, 1].item())  # index 1 = toxic

data["Toxicity Score"] = scores
data.to_csv("new_scores.csv", index=False)
print("Saved scores for", len(data), "messages to new_scores.csv")
