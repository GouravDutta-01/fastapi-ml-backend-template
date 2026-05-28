import pandas as pd
import numpy as np

df = pd.read_csv("dataset/insurance.csv")

# print(df.head(20))

X = df.iloc[:, :-1]
y = df.iloc[:, -1]
# print(X)
# print(y)

# Train Test Split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

# Implement Random Forest Classifier
from sklearn.ensemble import RandomForestClassifier
classifier = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)
classifier.fit(X_train, y_train)

# Prediction
y_pred = classifier.predict(X_test)

# Check Accuracy
from sklearn.metrics import accuracy_score
score = accuracy_score(y_test, y_pred)
print(f"Accuracy of trained model : {score}")

# Save model
import pickle
with open("models/classifier.pkl", "wb") as f :
    pickle.dump(classifier, f)

print("Model saved successfully")

# sample = pd.DataFrame(
#     [[24, 1, 27, 0, 0, 0, 1000]],
#     columns=["age", "sex", "bmi", "children", "smoker", "region", "charges"]
# )
# sample = pd.DataFrame({
#     "age": [45],
#     "sex": [1],
#     "bmi": [36]
#     "children": [2],
#     "smoker": [1],
#     "region": [2],
#     "charges": [32000]
# })
# print(classifier.predict(sample))
# print(classifier.predict_proba(sample))