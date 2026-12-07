import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

# Same split as the other scripts, so the baselines train on the same data
data = pd.read_csv("postings_clean.csv")
test_size = int(0.1 * len(data))
rest, test = train_test_split(data, test_size=test_size, random_state=9)
train, dev = train_test_split(rest, test_size=test_size, random_state=9)

# Load the saved LLM predictions and line them up by posting
zero = pd.read_csv("zeroshot_predictions.csv")
few = pd.read_csv("fewshot_predictions.csv")
postings = zero[["job_id", "text", "label", "prediction"]].rename(
    columns={"prediction": "Gemma zero-shot"}
)
postings = postings.merge(
    few[["job_id", "prediction"]].rename(columns={"prediction": "Gemma few-shot"}),
    on="job_id",
)

# Keep only postings both LLMs gave a usable answer for
postings = postings[(postings["Gemma zero-shot"] != -1) & (postings["Gemma few-shot"] != -1)]

# Baselines, predicting on the same postings
vectorizer = TfidfVectorizer(min_df=5)
train_features = vectorizer.fit_transform(train["text"])
features = vectorizer.transform(postings["text"])
baselines = {
    "Linear SVM": LinearSVC(),
    "Logistic regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
}
for name, clf in baselines.items():
    clf.fit(train_features, train["label"])
    postings[name] = clf.predict(features)

# Comparison table
performance = []
for name in list(baselines) + ["Gemma zero-shot", "Gemma few-shot"]:
    results = classification_report(postings["label"], postings[name], output_dict=True)
    performance.append(
        {
            "Model": name,
            "Accuracy": results["accuracy"],
            "Precision": results["1"]["precision"],
            "Recall": results["1"]["recall"],
            "F1": results["1"]["f1-score"],
        }
    )
performance = pd.DataFrame(performance).set_index("Model")
print(f"Performance on {len(postings)} postings (entry-level class):")
print(performance.round(3).to_string())
performance.round(3).to_csv("comparison.csv")

# chart
performance[["Precision", "Recall", "F1"]].plot.bar(rot=15, figsize=(9, 5))
plt.ylim(0, 1)
plt.ylabel("Score (entry-level class)")
plt.title(f"Model comparison on {len(postings)} postings")
plt.tight_layout()
plt.savefig("comparison.png")
plt.show()