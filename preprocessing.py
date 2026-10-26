import re
import html
import pandas as pd

INPUT_FILE = 'postings.csv'
LABEL_COLUMN = 'formatted_experience_level'
POSITIVE_LABELS = ['Entry level']
DevSetPCT = 0.1
TestSetPCT = 0.1

COLUMNS = [
    'job_id',
    'company_name',
    'title',
    'description',
    'skills_desc',
    LABEL_COLUMN
]

postings = pd.read_csv(INPUT_FILE, usecols=COLUMNS)
print(f"Number of postings before cleaning: {len(postings)}")

# Create labels
postings = postings.dropna(subset=[LABEL_COLUMN, 'description'])

postings['label'] = (
    postings[LABEL_COLUMN]
    .isin(POSITIVE_LABELS)
    .astype(int)
)

def strip_html(text):
    text = re.sub(
        r'<br\s*/?>|</p>|</li>',
        '\n',
        text,
        flags=re.IGNORECASE
    )
    text = re.sub(r'<[^>]+>', ' ', text)
    return html.unescape(text)

def replace_urls_emails(text):
    text = re.sub(
        r'(https?://|www\.)\S+',
        ' urltoken ',
        text
    )

    text = re.sub(
        r'\S+@\S+\.\w+',
        ' emailtoken ',
        text
    )

    return text

def split_headings(text):
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    text = re.sub(r'([a-z][.:!?;])([A-Z])', r'\1 \2', text)
    return text

def clean_text(text):
    if not isinstance(text, str):
        return ''

    text = text.replace('\\n', '\n')
    text = text.replace('\\t', ' ')

    text = strip_html(text)
    text = replace_urls_emails(text)
    text = split_headings(text)

    text = text.lower()

    text = re.sub(r'\s+', ' ', text)

    return text.strip()

postings['title_clean'] = postings['title'].map(clean_text)
postings['description_clean'] = postings['description'].map(clean_text)
postings['skills_clean'] = postings['skills_desc'].map(clean_text)

postings['text'] = (
    postings['title_clean']
    + '. '
    + postings['description_clean']
    + ' '
    + postings['skills_clean']
).str.strip()

# Remove conflicting labels
labels_per_description = (
    postings.groupby('description_clean')['label']
    .transform('nunique')
)

conflicting = labels_per_description > 1

postings = postings[~conflicting]

# Remove exact duplicates
before = len(postings)

postings = postings.drop_duplicates(
    subset=['description_clean']
)

# Save
OUTPUT_COLUMNS = [
    'job_id',
    'company_name',
    LABEL_COLUMN,
    'text',
    'label'
]

postings[OUTPUT_COLUMNS].to_csv(
    'postings_clean.csv',
    index=False
)

dev_set_size = int(len(postings) * DevSetPCT)
test_set_size = int(len(postings) * TestSetPCT)

print(f"Number of postings after cleaning: {len(postings)}")
print(f"Size of training set: {len(postings) - dev_set_size - test_set_size}")
print(f"Size of development set: {dev_set_size}")
print(f"Size of test set: {test_set_size}")