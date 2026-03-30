import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
import pickle

df = pd.read_csv("sms.tsv", sep="\t", names=["label", "message"])

# Drop nulls
df.dropna(subset=["message", "label"], inplace=True)

df["label"] = df["label"].map({"ham": 0, "spam": 1})

# Features + labels
X = df["message"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build pipeline (keeps vectorizer + model coupled)
pipeline = Pipeline([
    ("vectorizer", TfidfVectorizer()),
    ("model", LogisticRegression(max_iter=1000)),
])

# Train on training data only
pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))

# Save pipeline as a single object
with open("model.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("Training complete")