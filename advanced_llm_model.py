import os
import re
from concurrent.futures import ThreadPoolExecutor

import openai
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# 1 = entry level, 0 = not entry level
data = pd.read_csv("postings_clean.csv")

test_size = int(0.1 * len(data))
rest, test = train_test_split(data, test_size=test_size, random_state=9)
train, dev = train_test_split(rest, test_size=test_size, random_state=9)
# test = dev.sample(n=100, random_state=9).copy()
load_dotenv()
client = openai.OpenAI(
    api_key=os.environ["SCI_LLM_API_KEY"], base_url="https://ol.sci.pitt.edu"
)

instructions = (
    "You are given a LinkedIn job posting. When posting a job, the employer "
    "picks one experience level: Internship, Entry level, Associate, "
    "Mid-Senior level, Director, or Executive. Guess which level this "
    "employer picked. Employers often pick Entry level for hourly, retail, "
    "service, trade, driver, and healthcare support jobs, and for jobs where "
    "experience is only preferred or the employer will train. Mid-Senior "
    "level is usually picked for professional roles asking for several years "
    "of experience. Answer with a single character: 1 if the employer picked "
    "Entry level, 0 for any other level. Do not explain."
)

# Few-shot examples: 2 entry level and 2 not entry level, taken from train
examples = pd.concat([
    train[train["label"] == 1].sample(2, random_state=9),
    train[train["label"] == 0].sample(2, random_state=9),
]).sample(frac=1, random_state=9)
shots = []
for text, label in zip(examples["text"], examples["label"]):
    shots.append({"role": "user", "content": text[:1500]})
    shots.append({"role": "assistant", "content": str(label)})


def classify(text):
    try:
        response = client.chat.completions.create(
            model="gemma3",
            temperature=0,
            messages=[{"role": "system", "content": instructions}]
            + shots
            + [{"role": "user", "content": text[:6000]}],
        )
    except Exception:
        return -1
    match = re.search(r"[01]", response.choices[0].message.content or "")
    return int(match.group()) if match else -1


with ThreadPoolExecutor(max_workers=8) as pool:
    test["prediction"] = list(tqdm(pool.map(classify, test["text"]), total=len(test)))

print(f"No usable answer: {(test['prediction'] == -1).sum()} of {len(test)}")
scored = test[test["prediction"] != -1]

print("\nTest set performance, gemma3 few-shot:")
print(classification_report(scored["label"], scored["prediction"]))

confusion = pd.DataFrame(
    confusion_matrix(scored["label"], scored["prediction"]),
    columns=["pred_0", "pred_1"],
    index=["true_0", "true_1"],
)
print("Confusion matrix:")
print(confusion)

test.to_csv("fewshot_predictions.csv", index=False)