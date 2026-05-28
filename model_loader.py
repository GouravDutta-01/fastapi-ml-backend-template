import pickle

with open("models/classifier.pkl", "rb") as f:
    classifier = pickle.load(f)