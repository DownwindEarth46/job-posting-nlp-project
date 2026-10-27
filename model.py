import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

# 1 = entry level, 0 = not entry level
data = pd.read_csv("postings_clean.csv")

test_size = int(0.1 * len(data))
rest, test = train_test_split(data, test_size=test_size, random_state=9)
train, dev = train_test_split(rest, test_size=test_size, random_state=9)
print(f"Train: {len(train)}, dev: {len(dev)}, test: {len(test)}")
print(f"Share of entry-level postings in train: {train['label'].mean():.3f}")

vectorizer = TfidfVectorizer(min_df=5)
vectorizer.fit(train["text"])
train_features = vectorizer.transform(train["text"])
dev_features = vectorizer.transform(dev["text"])
print(f"Number of unigram features: {train_features.shape[1]}")

models = {
    "Linear SVM": LinearSVC(),
    "Logistic regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
}
performance = []
for name, clf in models.items():
    clf.fit(train_features, train["label"])
    results = classification_report(
        dev["label"], clf.predict(dev_features), output_dict=True
    )
    performance.append(
        {
            "Model": name,
            "Accuracy": results["accuracy"],
            "Precision": results["1"]["precision"],
            "Recall": results["1"]["recall"],
            "F1": results["1"]["f1-score"],
        }
    )
performance = pd.DataFrame(performance)
print("\nDev set performance (precision, recall, F1 for the entry-level class):")
print(performance.round(3).to_string(index=False))

# Feature interpretation for Logistic Regression
weights = pd.Series(
    models["Logistic regression"].coef_[0],
    index=vectorizer.get_feature_names_out(),
)
print("\nWords most associated with entry level:")
print(weights.nlargest(15).round(2).to_string())
print("\nWords least associated with entry level:")
print(weights.nsmallest(15).round(2).to_string())

# Error analysis on the dev set with logistic regression
dev["prediction"] = models["Logistic regression"].predict(dev_features)
confusion = pd.DataFrame(
    confusion_matrix(dev["label"], dev["prediction"]),
    columns=["pred_0", "pred_1"],
    index=["true_0", "true_1"],
)
print("\nConfusion matrix:")
print(confusion)
