import streamlit as st
import joblib
import re
import pandas as pd

st.set_page_config(page_title="Resume Classifier", page_icon="📄")


@st.cache_resource
def load_files():
    model = joblib.load("model.pkl")
    tfidf = joblib.load("tfidf_vectorizer.pkl")
    return model, tfidf


model, tfidf = load_files()


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


st.title("📄 Resume Category Classifier")
st.write("Paste a resume below and the model will predict its job category.")

text = st.text_area(
    "Resume text", height=250, placeholder="Paste resume text here..."
)

if st.button("Predict"):
    if len(text.strip()) < 30:
        st.warning("Please enter a longer resume text.")
    else:
        vec = tfidf.transform([clean_text(text)])
        pred = model.predict(vec)[0]
        probs = model.predict_proba(vec)[0]

        st.success(f"Predicted Category: **{pred}**")
        st.metric("Confidence", f"{probs.max() * 100:.1f}%")

        top = (
            pd.DataFrame({"Category": model.classes_, "Probability": probs})
            .sort_values("Probability", ascending=False)
            .head(5)
        )
        st.subheader("Top 5 predictions")
        st.bar_chart(top.set_index("Category"))
        st.dataframe(top, hide_index=True)