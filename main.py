import pandas as pd
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report


df = pd.read_csv("spam.csv", encoding='latin-1')


df = df[['v1', 'v2']] 
df.columns = ['label', 'text'] 
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'[^a-z0-9\$\!\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['text'] = df['text'].apply(clean_text)

x_train, x_test, y_train, y_test = train_test_split(
    df['text'], 
    df['label_num'], 
    test_size=0.2, 
    random_state=42
)

v = TfidfVectorizer(stop_words='english', token_pattern=r"\S+", ngram_range=(1, 2))
x_train_vec = v.fit_transform(x_train)
x_test_vec = v.transform(x_test)

model = MultinomialNB(class_prior=[0.4, 0.6])
model.fit(x_train_vec, y_train)
predictions = model.predict(x_test_vec)
print(f"Accuracy: {accuracy_score(y_test, predictions)}")
print("\nClassification Report:\n")
print(classification_report(y_test, predictions))

joblib.dump(model, 'spam_classifier_model.pkl')
joblib.dump(v, 'spam_vectorizer.pkl')

print("\nModel and vectorizer successfully exported!")