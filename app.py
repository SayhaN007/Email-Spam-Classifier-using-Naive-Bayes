import streamlit as st
import joblib
import re

model = joblib.load('spam_classifier_model.pkl')
vectorizer = joblib.load('spam_vectorizer.pkl')

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'[^a-z0-9\$\!\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

st.title("Spam Classifier")
user_input = st.text_area("Email Content:", height=200)

if st.button("Analyze"):
    if user_input:
        cleaned = clean_text(user_input)
        vectorized = vectorizer.transform([cleaned])
        
        probabilities = model.predict_proba(vectorized)[0]
        spam_prob = probabilities[1]
        
        if spam_prob > 0.3:
            st.error(f"Warning: This looks like SPAM. ({spam_prob*100:.1f}% confidence)")
        else:
            st.success(f"This email seems SAFE. ({probabilities[0]*100:.1f}% confidence)")