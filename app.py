import streamlit as st
import torch
import shap
import random
import nltk
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.corpus import wordnet
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# -----------------------------
# NLTK DOWNLOAD (ONLY ONCE)
# -----------------------------
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

# -----------------------------
# DEVICE
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# LOAD MODEL (CACHED)
# -----------------------------
@st.cache_resource
def load_model():
    model = AutoModelForSequenceClassification.from_pretrained("my_sentiment_model")
    tokenizer = AutoTokenizer.from_pretrained("my_sentiment_model")
    model.to(device)
    model.eval()
    return model, tokenizer

model, tokenizer = load_model()

# -----------------------------
# FUNCTIONS
# -----------------------------
def predict_with_confidence(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
    outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=1)
    confidence, pred = torch.max(probs, dim=1)
    return pred.item(), confidence.item(), probs.detach().cpu().numpy()[0]

def predict(text):
    pred, _, _ = predict_with_confidence(text)
    return pred

def predict_proba(texts):
    if isinstance(texts, str):
        texts = [texts]

    texts = [str(t) for t in texts]

    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(device)
    outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=1)
    return probs.detach().cpu().numpy()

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

def bias_check(text):
    sensitive = ["male", "female", "rich", "poor", "young", "old"]
    base = predict(text)

    for word in sensitive:
        if word in text.lower():
            modified = text.lower().replace(word, "")
            if predict(modified) != base:
                return True, word

    return False, None

def adversarial_test(text):
    words = text.split()
    base = predict(text)
    flips = 0

    for i in range(len(words)):
        modified = words.copy()
        modified[i] = modified[i] + "!!"

        if predict(" ".join(modified)) != base:
            flips += 1

    return flips / len(words)

# -----------------------------
# SHAP EXPLAINER (CACHED)
# -----------------------------
@st.cache_resource
def load_explainer():
    masker = shap.maskers.Text()
    return shap.Explainer(predict_proba, masker)

explainer = load_explainer()

# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Explainable Sentiment AI", layout="wide")

st.title("🧠 Explainable Sentiment Analysis System")
st.markdown("### 🚀 AI-powered Sentiment Analysis with Explainability, Robustness & Metrics")

tabs = st.tabs(["🔍 Prediction", "📊 Metrics"])

# =============================
# TAB 1: PREDICTION
# =============================
with tabs[0]:

    user_text = st.text_area("Enter your movie review:")

    if st.button("Analyze"):
        if user_text:

            pred, conf, probs = predict_with_confidence(user_text)

            label = "Positive 😊" if pred == 1 else "Negative 😞"

            st.subheader("Prediction:")
            st.success(label)

            # Confidence
            st.subheader("Confidence Score")
            st.progress(conf)
            st.write(f"{conf:.2f}")

            # Probabilities
            st.subheader("📈 Class Probabilities")
            st.write({
                "Negative": float(probs[0]),
                "Positive": float(probs[1])
            })

            # SHAP
            st.subheader("🔍 SHAP Explanation")
            shap_values = explainer([user_text])
            shap_html = shap.plots.text(shap_values[0], display=False)
            st.components.v1.html(shap_html, height=300)

            # Stability
            st.subheader("⚖️ Stability Score")
            st.write(stability_score(user_text))

            # Bias
            st.subheader("⚠️ Bias Detection")
            flag, word = bias_check(user_text)
            if flag:
                st.error(f"Bias detected for word: {word}")
            else:
                st.success("No bias detected")

            # Adversarial
            st.subheader("🛡️ Adversarial Score")
            st.write(adversarial_test(user_text))

# =============================
# TAB 2: METRICS
# =============================
with tabs[1]:

    st.subheader("📊 Model Metrics")

    st.write("📊 Accuracy: 0.857")

    st.subheader("📄 Classification Report")
    st.code("""
              precision    recall  f1-score   support

    Negative       0.94      0.78      0.86       540
    Positive       0.79      0.95      0.86       460

    accuracy                           0.86      1000
   macro avg       0.87      0.86      0.86      1000
weighted avg       0.87      0.86      0.86      1000
    """, language="text")

    # Metrics Chart
    st.subheader("📊 Metrics Visualization")

    metrics = {
        "Precision (Neg)": 0.94,
        "Recall (Neg)": 0.78,
        "F1 (Neg)": 0.86,
        "Precision (Pos)": 0.79,
        "Recall (Pos)": 0.95,
        "F1 (Pos)": 0.86
    }

    fig = plt.figure()
    plt.bar(metrics.keys(), metrics.values())
    plt.xticks(rotation=45)
    plt.ylabel("Score")
    plt.title("Model Performance Metrics")
    st.pyplot(fig)

    # Confusion Matrix
    st.subheader("📉 Confusion Matrix")

    cm = [[422, 118],
          [25, 435]]

    fig2 = plt.figure()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=["Negative", "Positive"],
                yticklabels=["Negative", "Positive"])

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    st.pyplot(fig2)
