"""Saves every model's test-set predictions to one small file so the error
analysis can run without postings_clean.csv.

Run from the project root after preprocessing.py, llm_model.py and
advanced_llm_model.py. It makes no API calls. It writes:
  all_predictions.csv  test postings with gold labels and each model's prediction
  lr_weights.csv       top Logistic Regression features in each direction
  dev_scores.csv       dev-set scores for unigrams vs. unigrams + bigrams
"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

INCLUDE_BIGRAMS = True  # set to False if this runs out of memory

# Same split as model.py, evaluate.py and the LLM scripts
data = pd.read_csv("postings_clean.csv")
test_size = int(0.1 * len(data))
rest, test = train_test_split(data, test_size=test_size, random_state=9)
train, dev = train_test_split(rest, test_size=test_size, random_state=9)

# The saved Gemma predictions must be for exactly these test postings
gemma = []
for name, path in [
    ("Gemma zero-shot", "zeroshot_predictions.csv"),
    ("Gemma few-shot", "fewshot_predictions.csv"),
]:
    saved = pd.read_csv(path, usecols=["job_id", "prediction"])
    if set(saved["job_id"]) != set(test["job_id"]):
        raise SystemExit(
            f"The test split doesn't match {path}, so this postings_clean.csv "
            "is different from the one used for the Gemma runs. Run this "
            "script on the computer that ran the LLM scripts instead."
        )
    gemma.append(saved.rename(columns={"prediction": name}))
print(f"Test split matches the saved Gemma predictions ({len(test)} postings)")

out = test[["job_id", "company_name", "formatted_experience_level", "label"]].copy()

# How many train postings each test posting's company has, and what share of
# them are entry level (blank when the company never appears in train)
company = train.groupby("company_name")["label"].agg(["size", "mean"])
out["company_train_postings"] = (
    out["company_name"].map(company["size"]).fillna(0).astype(int)
)
out["company_train_entry_share"] = out["company_name"].map(company["mean"])

settings = [("", (1, 1))]
if INCLUDE_BIGRAMS:
    settings.append((" +bigrams", (1, 2)))

dev_scores, top_features = [], []
for suffix, ngram_range in settings:
    vectorizer = TfidfVectorizer(min_df=5, ngram_range=ngram_range)
    train_features = vectorizer.fit_transform(train["text"])
    dev_features = vectorizer.transform(dev["text"])
    test_features = vectorizer.transform(test["text"])
    print(f"n-gram range {ngram_range}: {train_features.shape[1]} features")

    models = {
        "Linear SVM": LinearSVC(),
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": MultinomialNB(),
    }
    for name, clf in models.items():
        clf.fit(train_features, train["label"])
        dev_pred = clf.predict(dev_features)
        precision, recall, f1, _ = precision_recall_fscore_support(
            dev["label"], dev_pred, average="binary"
        )
        dev_scores.append(
            {
                "Model": name + suffix,
                "Accuracy": accuracy_score(dev["label"], dev_pred),
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
            }
        )
        out[name + suffix] = clf.predict(test_features)

    weights = pd.Series(
        models["Logistic regression"].coef_[0],
        index=vectorizer.get_feature_names_out(),
    )
    top = pd.concat([weights.nlargest(30), weights.nsmallest(30)])
    top_features.append(
        pd.DataFrame(
            {
                "model": "Logistic regression" + suffix,
                "feature": top.index,
                "weight": top.values,
            }
        )
    )

# Add the saved Gemma predictions (-1 means no usable answer)
for saved in gemma:
    out = out.merge(saved, on="job_id", how="left")

dev_scores = pd.DataFrame(dev_scores).round(4)
out.to_csv("all_predictions.csv", index=False)
pd.concat(top_features).to_csv("lr_weights.csv", index=False)
dev_scores.to_csv("dev_scores.csv", index=False)

print("\nDev-set scores (entry-level class):")
print(dev_scores.round(3).to_string(index=False))
print(
    f"\nWrote all_predictions.csv ({len(out)} test postings), "
    "lr_weights.csv and dev_scores.csv"
)
