# Flask NLP Application

A Flask web application featuring three natural language processing skills:

## Features

### Skill 1: Text Preprocessing
- Tokenization
- Stopword removal
- Lemmatization

### Skill 2: Bag of Words
- Compare two documents
- Generate word frequency table

### Skill 3: TF-IDF (Term Frequency-Inverse Document Frequency)
- Calculate TF-IDF scores for multiple documents
- API endpoint available

## Installation

```bash
pip install flask nltk
```

## Download NLTK Data

```python
import ssl
import nltk

ssl._create_default_https_context = ssl._create_unverified_context
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

## Usage

```bash
cd Project
python3 app.py
```

The application will run on `http://127.0.0.1:5000/`

## Endpoints

- `/` - Home page
- `/skill1` - Text preprocessing
- `/skill2` - Bag of Words
- `/skill3` - TF-IDF calculation
- `/api/skill3` - TF-IDF API endpoint (POST)

