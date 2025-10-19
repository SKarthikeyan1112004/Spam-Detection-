    import pandas as pd
import re
import nltk
import joblib
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

nltk_data_dir = "C:/nltk_data"
nltk.data.path.append(nltk_data_dir)

try:
STOPWORDS = set(stopwords.words('english'))
except LookupError:
nltk.download('stopwords', download_dir=nltk_data_dir)
STOPWORDS = set(stopwords.words('english'))

df = pd.read_csv('spam.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'text']
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

def preprocess(text):
text = text.lower()
text = re.sub(r"http\S+|www\S+", "", text)
text = re.sub(r"[^a-z0-9\s]", " ", text)
text = re.sub(r"\s+", " ", text).strip()
tokens = [w for w in text.split() if w not in STOPWORDS]
return " ".join(tokens)

df['clean_text'] = df['text'].apply(preprocess)

tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(df['clean_text'])
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("\n📊 Model Evaluation Results:")
print("Accuracy:", round(accuracy_score(y_test, y_pred)*100, 2), "%")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

joblib.dump(model, 'sms_model.joblib')
joblib.dump(tfidf, 'tfidf_vectorizer.joblib')
print("✅ Model and vectorizer saved successfully!")

print("\n💬 Type a message to check if it is SPAM or NOT SPAM.")
print("Type 'exit' to quit.\n")

while True:
msg = input("Enter your message: ")
if msg.lower() == "exit":
print("👋 Exiting the program.")
break
clean = preprocess(msg)
vector = tfidf.transform([clean])
prediction = model.predict(vector)[0]
prob = model.predict_proba(vector)[0][1]
if prediction == 1:
print(f"🚨 SPAM Message Detected (Confidence: {prob*100:.2f}%)\n")
else:
print(f"✅ NOT SPAM Message (Confidence: {(1-prob)*100:.2f}%)\n")

