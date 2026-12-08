# job-posting-nlp-project

Predicts whether a LinkedIn job posting is entry level from its title, description, and skills.

## Data
Download `postings.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings?resource=download) 
and place it in the project root.

## Files
- `preprocessing.py`: cleans the raw postings (removes HTML, URLs/emails, duplicates, and conflicting labels), creates the entry-level label, and writes `postings_clean.csv`.
- `model.py`: splits the data 80/10/10 into train/dev/test, builds unigram TF-IDF features, trains Logistic Regression, Linear SVM, and Naive Bayes, and prints dev-set results, the top Logistic Regression features, and a confusion matrix.
- `llm_model.py`: asks Gemma 3 to label the test set zero shot (no training), prints its
  accuracy, precision, recall, and F1, and saves the predictions to `zeroshot_predictions.csv`.
  Calls the class SCI LiteLLM proxy; needs the class API key in a `.env` file as `SCI_LLM_API_KEY`.
- `advanced_llm_model.py`: same as `llm_model.py` but few shot (four labeled examples from the training set), and saves `fewshot_predictions.csv`.
- `evaluate.py`: compares the three baselines and both Gemma runs on the test set and saves `comparison.csv` and `comparison.png`.
- `export_predictions.py`: retrains the baselines with and without bigrams and saves every model's test-set predictions to `all_predictions.csv`, plus `lr_weights.csv` and `dev_scores.csv`.
- `error_analysis.py`: runs the significance tests and error analysis for the report and saves the results as CSVs and two charts.

## How to run
```bash
python3 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python preprocessing.py
python model.py
python llm_model.py    # optional, calls the SCI proxy
python advanced_llm_model.py    # optional, calls the SCI proxy
python evaluate.py
python export_predictions.py
python error_analysis.py
```