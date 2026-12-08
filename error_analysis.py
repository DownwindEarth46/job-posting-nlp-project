"""Final evaluation and error analysis on the test set."""
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

BEST_BASELINE = "Linear SVM"  # the baseline reported in the results table
BEST_LLM = "Gemma few-shot"
SYSTEMS = [
    "Majority class",
    "Naive Bayes",
    "Naive Bayes +bigrams",
    "Logistic regression",
    "Logistic regression +bigrams",
    "Linear SVM",
    "Linear SVM +bigrams",
    "Gemma zero-shot",
    "Gemma few-shot",
]
LEVELS = ["Internship", "Entry level", "Associate", "Mid-Senior level", "Director", "Executive"]

data = pd.read_csv("all_predictions.csv")
text = pd.read_csv("fewshot_predictions.csv", usecols=["job_id", "text"])
data = data.merge(text, on="job_id")
data["Majority class"] = 0  # always "not entry level"
data["title"] = data["text"].str.split(". ", n=1, regex=False).str[0]
for name in ["Gemma zero-shot", "Gemma few-shot"]:
    print(f"{name}: {(data[name] == -1).sum()} postings with no usable answer")


def scores(gold, pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        gold, pred, average="binary", zero_division=0
    )
    return {
        "Accuracy": accuracy_score(gold, pred),
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "FP": int(((gold == 0) & (pred == 1)).sum()),
        "FN": int(((gold == 1) & (pred == 0)).sum()),
    }


# 1. Main results table
results = pd.DataFrame({name: scores(data["label"], data[name]) for name in SYSTEMS}).T
results[["FP", "FN"]] = results[["FP", "FN"]].astype(int)
results.index.name = "Model"
print(f"\nTest set: {len(data)} postings, {data['label'].mean():.1%} entry level")
print(results.round(3).to_string())
results.round(4).to_csv("final_results.csv")


# 2. McNemar's exact test: b = postings only the first system gets right,
#    c = postings only the second gets right; under H0, b ~ Binomial(b + c, 0.5)
def mcnemar(first, second):
    right_1 = data[first] == data["label"]
    right_2 = data[second] == data["label"]
    b = int((right_1 & ~right_2).sum())
    c = int((~right_1 & right_2).sum())
    return {"System A": first, "System B": second, "Only A right": b,
            "Only B right": c, "p-value": binomtest(b, b + c, 0.5).pvalue}


pairs = [
    ("Gemma few-shot", "Gemma zero-shot"),
    ("Linear SVM", "Logistic regression"),
    ("Linear SVM", "Gemma few-shot"),
    ("Logistic regression", "Gemma few-shot"),
    ("Naive Bayes", "Gemma few-shot"),
    ("Linear SVM +bigrams", "Linear SVM"),
    ("Logistic regression +bigrams", "Logistic regression"),
]
significance = pd.DataFrame([mcnemar(a, b) for a, b in pairs])
print("\nMcNemar tests:")
print(significance.to_string(index=False))
significance.to_csv("significance.csv", index=False)

# 3. Share of postings predicted entry level, by the employer's LinkedIn level
focus = ["Logistic regression", BEST_BASELINE, "Gemma zero-shot", BEST_LLM]
by_level = data.groupby("formatted_experience_level")[focus].mean().reindex(LEVELS)
by_level.insert(0, "Postings", data["formatted_experience_level"].value_counts().reindex(LEVELS))
print("\nShare predicted entry level, by LinkedIn level:")
print(by_level.round(3).to_string())
by_level.round(4).to_csv("errors_by_level.csv")
for name in [BEST_BASELINE, BEST_LLM]:
    fp = data[(data["label"] == 0) & (data[name] == 1)]
    print(f"{name} false positives by level:",
          fp["formatted_experience_level"].value_counts().to_dict())

# 4. Years of experience the posting asks for (simple heuristic: the smallest
#    "N years ... experience" it states; misses some phrasings)
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
         "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
YEARS = re.compile(
    r"(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)\s*\+?\s*"
    r"(?:(?:-|to|–)\s*\d{1,2}\s*)?\+?\s*(?:years?|yrs?)\b[^.;]{0,50}?experience"
)


def min_years(posting):
    found = [int(WORDS.get(m.group(1), m.group(1))) for m in YEARS.finditer(posting)]
    found = [y for y in found if y <= 20]
    return min(found) if found else np.nan


def years_bucket(years):
    if np.isnan(years):
        return "none stated"
    if years <= 1:
        return "0-1"
    if years == 2:
        return "2"
    return "3-4" if years <= 4 else "5+"


data["min_years"] = data["text"].map(min_years)
data["years_asked"] = data["min_years"].map(years_bucket)
buckets = ["none stated", "0-1", "2", "3-4", "5+"]
print(f"\nPostings with a stated years requirement: {data['min_years'].notna().mean():.1%}")
rows = []
for label, group in data.groupby("label"):
    table = group.groupby("years_asked")[[BEST_BASELINE, BEST_LLM]].mean().reindex(buckets)
    table.insert(0, "Postings", group["years_asked"].value_counts().reindex(buckets))
    table.insert(0, "Gold label", label)
    rows.append(table)
by_years = pd.concat(rows)
print(by_years.round(3).to_string())
by_years.round(4).to_csv("errors_by_years.csv")

gemma_fp = data[(data["label"] == 0) & (data[BEST_LLM] == 1)]
gemma_fn = data[(data["label"] == 1) & (data[BEST_LLM] == 0)]
low_ask = (gemma_fp["min_years"] <= 1) | gemma_fp["min_years"].isna()
print(f"{BEST_LLM} false positives asking for at most 1 year or none: "
      f"{low_ask.sum()} of {len(gemma_fp)}")
print(f"{BEST_LLM} false negatives asking for 2+ years: "
      f"{(gemma_fn['min_years'] >= 2).sum()} of {len(gemma_fn)}")
print("Entry-level postings asking for 3+ years: "
      f"{((data['label'] == 1) & (data['min_years'] >= 3)).sum()} of {data['label'].sum()}")

# 5. Companies: seen in train or not, and how far a company's habit alone goes
data["company_seen"] = data["company_train_postings"] > 0
rows = []
for seen, group in data.groupby("company_seen"):
    for name in ["Majority class", BEST_BASELINE, BEST_LLM]:
        rows.append({"Companies": "seen in train" if seen else "not in train",
                     "Postings": len(group), "Entry share": group["label"].mean(),
                     "Model": name, **scores(group["label"], group[name])})
seen = data[data["company_seen"]]
prior = (seen["company_train_entry_share"] >= 0.5).astype(int)
rows.append({"Companies": "seen in train", "Postings": len(seen),
             "Entry share": seen["label"].mean(),
             "Model": "Company prior (train majority)", **scores(seen["label"], prior)})
company = pd.DataFrame(rows)
print("\nSeen vs. unseen companies:")
print(company.round(3).to_string(index=False))
company.round(4).to_csv("company_check.csv", index=False)

entry_seen = data[(data["label"] == 1) & data["company_seen"]].copy()
entry_seen["Company's train entry share"] = pd.cut(
    entry_seen["company_train_entry_share"], [-0.01, 0.2, 0.5, 0.8, 1.0]
)
print("\nRecall on entry-level postings, by how often the company used Entry level in train:")
print(entry_seen.groupby("Company's train entry share", observed=True)
      [[BEST_BASELINE, BEST_LLM]].mean().round(3).to_string())

worst = gemma_fp["company_name"].value_counts().head(5)
print(f"\nCompanies with the most {BEST_LLM} false positives:")
for name, count in worst.items():
    group = data[data["company_name"] == name]
    print(f"  {name}: {count} FPs of {len(group)} postings; entry share {group['label'].mean():.2f}; "
          f"accuracy {BEST_BASELINE} {(group[BEST_BASELINE] == group['label']).mean():.2f}, "
          f"{BEST_LLM} {(group[BEST_LLM] == group['label']).mean():.2f}")

# 6. Postings longer than the 6,000 characters Gemma saw
data["over_6000_chars"] = data["text"].str.len() > 6000
rows = []
for long, group in data.groupby("over_6000_chars"):
    for name in [BEST_BASELINE, BEST_LLM]:
        rows.append({"Over 6,000 chars": long, "Postings": len(group),
                     "Entry share": group["label"].mean(), "Model": name,
                     **scores(group["label"], group[name])})
length = pd.DataFrame(rows)
print("\nLength check:")
print(length.round(3).to_string(index=False))
length.round(4).to_csv("length_check.csv", index=False)

# 7. Overlap between the best baseline's and best LLM's errors
wrong_base = data[BEST_BASELINE] != data["label"]
wrong_llm = data[BEST_LLM] != data["label"]
print(f"\nBoth wrong: {(wrong_base & wrong_llm).sum()}, only {BEST_BASELINE} wrong: "
      f"{(wrong_base & ~wrong_llm).sum()}, only {BEST_LLM} wrong: {(~wrong_base & wrong_llm).sum()}")

# 8. Random errors to read by hand
samples = []
for name in [BEST_BASELINE, BEST_LLM]:
    for kind, mask in [("false positive", (data["label"] == 0) & (data[name] == 1)),
                       ("false negative", (data["label"] == 1) & (data[name] == 0))]:
        picked = data[mask].sample(20, random_state=9)
        samples.append(picked.assign(system=name, error=kind))
columns = ["system", "error", "job_id", "company_name", "formatted_experience_level",
           "min_years", BEST_BASELINE, BEST_LLM, "title", "text"]
pd.concat(samples)[columns].assign(text=lambda d: d["text"].str[:1500]).to_csv(
    "error_samples.csv", index=False)

# 9. Other counts quoted in the report
print(f"\nTest postings with no company name: {data['company_name'].isna().sum()}")
llm_fp = data[(data["label"] == 0) & (data[BEST_LLM] == 1)]
print(f"{BEST_LLM} predicted entry level for {int(data[BEST_LLM].sum())} postings "
      f"({data['label'].sum()} are entry level)")
print(f"Non-entry postings asking for at most 1 year that {BEST_LLM} flagged: "
      f"{(llm_fp['min_years'] <= 1).sum()}")
low_ask_levels = data.loc[(data["label"] == 0) & (data["min_years"] <= 1), "formatted_experience_level"]
print(f"  Levels of all non-entry postings asking for at most 1 year: {low_ask_levels.value_counts().to_dict()}")
print(f"  Levels of the ones {BEST_LLM} flagged: "
      f"{llm_fp.loc[llm_fp['min_years'] <= 1, 'formatted_experience_level'].value_counts().to_dict()}")
base_fn = data[(data["label"] == 1) & (data[BEST_BASELINE] == 0)]
base_fp = data[(data["label"] == 0) & (data[BEST_BASELINE] == 1)]
print(f"{BEST_BASELINE} false negatives asking for 2+ years: "
      f"{(base_fn['min_years'] >= 2).sum()} of {len(base_fn)}")
print(f"{BEST_BASELINE} false negatives from companies that used Entry level for "
      f"at most 20% of train postings: {(base_fn['company_train_entry_share'] <= 0.2).sum()}")
print(f"{BEST_BASELINE} false positives stating no requirement: "
      f"{base_fp['min_years'].isna().sum()} of {len(base_fp)}")
for name in ["VolunteerMatch", "Health Carousel Nursing & Allied Health", "Wells Fargo"]:
    levels = data.loc[data["company_name"] == name, "formatted_experience_level"]
    print(f"  {name} levels: {levels.value_counts().to_dict()}")
for word, pattern in [("dice", r"\bdice\b"), ("an RN", r"\brn\b|registered nurse"),
                      ("trainee or apprentice", r"\btrainee\b|\bapprentice\b"),
                      ("volunteer", r"\bvolunteer")]:
    group = data[data["text"].str.contains(pattern)]
    print(f"Postings mentioning {word}: {len(group)}, entry share {group['label'].mean():.2f}, "
          f"levels {group['formatted_experience_level'].value_counts().head(3).to_dict()}, "
          f"top companies {group['company_name'].value_counts().head(2).to_dict()}")

# Feature weights and dev-set scores saved by export_predictions.py
weights = pd.read_csv("lr_weights.csv")
for model, group in weights.groupby("model"):
    toward = group.nlargest(10, "weight")
    away = group.nsmallest(10, "weight")
    print(f"\n{model}, toward entry level:",
          ", ".join(f"{f} ({w:.1f})" for f, w in zip(toward["feature"], toward["weight"])))
    print(f"{model}, away from entry level:",
          ", ".join(f"{f} ({w:.1f})" for f, w in zip(away["feature"], away["weight"])))
print("\nDev-set scores (saved to 4 decimals by export_predictions.py):")
print(pd.read_csv("dev_scores.csv").to_string(index=False))

# 10. Figures (saved to files, not shown in a window)
# Same five systems as the report's results table
report_systems = ["Linear SVM", "Logistic regression", "Naive Bayes", "Gemma zero-shot", BEST_LLM]
chart = results.loc[report_systems, ["Precision", "Recall", "F1"]]
chart.plot.bar(figsize=(10, 5))
plt.xticks(rotation=25, ha="right")
plt.ylim(0, 1)
plt.ylabel("Score (entry-level class)")
plt.xlabel("")
plt.title(f"Model comparison on {len(data)} test postings")
plt.tight_layout()
plt.savefig("final_comparison.png", dpi=200)
plt.close()

by_level[[BEST_BASELINE, "Gemma zero-shot", BEST_LLM]].plot.bar(rot=0, figsize=(10, 4.5))
plt.ylim(0, 1)
plt.ylabel("Share predicted entry level")
plt.xlabel("Experience level the employer chose on LinkedIn")
plt.title("Predicted entry level by LinkedIn experience level (test set)")
plt.tight_layout()
plt.savefig("errors_by_level.png", dpi=200)
plt.close()
print("\nWrote final_results.csv, significance.csv, errors_by_level.csv, errors_by_years.csv, "
      "company_check.csv, length_check.csv, error_samples.csv, final_comparison.png, "
      "errors_by_level.png")