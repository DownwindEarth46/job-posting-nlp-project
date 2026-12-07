# job-posting-nlp-project

Predicts whether a LinkedIn job posting is entry level from its title, description, and skills.

## Data
Download `postings.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings?resource=download) 
and place it in the project root.

## Files
- `preprocessing.py`: cleans the raw postings (removes HTML, URLs/emails, duplicates, and conflicting labels), creates the entry-level label, and writes `postings_clean.csv`.
- `model.py`: splits the data 80/10/10 into train/dev/test, builds unigram TF-IDF features, trains Logistic Regression, Linear SVM, and Naive Bayes, and prints dev-set results, the top Logistic Regression features, and a confusion matrix.
- `llm_model.py`: asks an LLM to label a sample of the dev set zero shot (no training), and prints its
  accuracy, precision, recall, and F1 next to the Logistic Regression baseline on the same postings.
  Calls the class SCI LiteLLM proxy; needs the class API key in a `.env` file as `SCI_LLM_API_KEY`.

## How to run
```bash
python3 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python preprocessing.py
python model.py
python llm_model.py    # optional, calls the SCI proxy
```
