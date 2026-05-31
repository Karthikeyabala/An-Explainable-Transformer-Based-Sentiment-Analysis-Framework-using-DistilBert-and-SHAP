import torch
import shap
import random
import nltk
from nltk.corpus import wordnet
from transformers import AutoTokenizer, AutoModelForSequenceClassification

nltk.download('wordnet')

# -----------------------------
# DEVICE
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# LOAD MODEL (FROM FOLDER)
# -----------------------------
model = AutoModelForSequenceClassification.from_pretrained("my_sentiment_model")
tokenizer = AutoTokenizer.from_pretrained("my_sentiment_model")

model.to(device)

# -----------------------------
# PREDICT
# -----------------------------
def predict(text):
    model.eval()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
    outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=1)
    return torch.argmax(probs).item()

# -----------------------------
# SHAP FUNCTION
# -----------------------------
def predict_proba(texts):
    if isinstance(texts, str):
        texts = [texts]

    texts = [str(t) for t in texts]

    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(device)
    outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=1)
    return probs.detach().cpu().numpy()

explainer = shap.Explainer(predict_proba, shap.maskers.Text())

# -----------------------------
# STABILITY
# -----------------------------
def synonym_replace(word):
    syns = wordnet.synsets(word)
    return syns[0].lemmas()[0].name() if syns else word

def stability_score(text):
    base = predict(text)
    words = text.split()
    same = 0

    for _ in range(5):
        new_words = words.copy()
        idx = random.randint(0, len(words)-1)
        new_words[idx] = synonym_replace(new_words[idx])

        if predict(" ".join(new_words)) == base:
            same += 1

    return same / 5

# -----------------------------
# USER INPUT
# -----------------------------
while True:
    text = input("\nEnter review (or exit): ")

    if text.lower() == "exit":
        break

    pred = predict(text)
    label = "Positive 😊" if pred == 1 else "Negative 😞"

    print("\nPrediction:", label)

    print("\n⚖️ Stability:", stability_score(text))

    print("\n🔍 SHAP Explanation:")
    shap_values = explainer([text])
    shap.plots.text(shap_values[0])