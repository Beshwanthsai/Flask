import re
import io
import base64
from typing import Dict, Any, List, Tuple
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt


def preprocess_text_advanced(text: str, use_stemming: bool = False, use_lemmatization: bool = True) -> str:
    """
    Advanced text preprocessing with stemming and lemmatization options.
    """
    # Lowercase
    text = text.lower()

    # Tokenizer
    tokenizer = RegexpTokenizer(r'\w+')
    tokens = tokenizer.tokenize(text)

    # Stopword removal
    stop_words = set(stopwords.words('english'))
    tokens = [w for w in tokens if w not in stop_words]

    # Stemming
    if use_stemming:
        stemmer = PorterStemmer()
        tokens = [stemmer.stem(w) for w in tokens]

    # Lemmatization
    if use_lemmatization:
        lemmatizer = WordNetLemmatizer()
        tokens = [lemmatizer.lemmatize(w) for w in tokens]

    return " ".join(tokens)


def parse_input_data(text: str) -> Tuple[List[str], List[int]]:
    """
    Parse input text where each line is: document text|label
    Returns: (documents, labels)
    """
    documents = []
    labels = []

    lines = [line.strip() for line in text.strip().split('\n') if line.strip()]

    for line in lines:
        if '|' in line:
            doc, label = line.rsplit('|', 1)
            documents.append(doc.strip())
            try:
                labels.append(int(label.strip()))
            except ValueError:
                # If label is not an integer, treat it as binary (0 or 1 based on content)
                labels.append(1 if label.strip().lower() in ['1', 'yes', 'true', 'positive'] else 0)
        else:
            # If no label provided, skip or assume label 0
            documents.append(line)
            labels.append(0)

    return documents, labels


def create_plot(train_acc_bnb, test_acc_bnb, val_acc_bnb,
                train_acc_mnb, test_acc_mnb, val_acc_mnb) -> str:
    """
    Create a line plot comparing accuracies and return base64 encoded image.
    """
    plt.figure(figsize=(10, 6))

    categories = ['Training', 'Testing', 'Validation']
    bnb_scores = [train_acc_bnb, test_acc_bnb, val_acc_bnb]
    mnb_scores = [train_acc_mnb, test_acc_mnb, val_acc_mnb]

    plt.plot(categories, bnb_scores, marker='o', linewidth=2, markersize=8, label='Bernoulli Naive Bayes', color='#3498db')
    plt.plot(categories, mnb_scores, marker='s', linewidth=2, markersize=8, label='Multinomial Naive Bayes', color='#e74c3c')

    plt.xlabel('Data Split', fontsize=12, fontweight='bold')
    plt.ylabel('Accuracy', fontsize=12, fontweight='bold')
    plt.title('Naive Bayes Model Comparison', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.05)

    # Add value labels on points
    for i, (bnb, mnb) in enumerate(zip(bnb_scores, mnb_scores)):
        plt.text(i, bnb + 0.02, f'{bnb:.3f}', ha='center', va='bottom', fontsize=9, color='#3498db')
        plt.text(i, mnb - 0.05, f'{mnb:.3f}', ha='center', va='top', fontsize=9, color='#e74c3c')

    plt.tight_layout()

    # Convert plot to base64 string
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()

    return img_base64


def train_and_compare_naive_bayes(text: str) -> Dict[str, Any]:
    """
    Main function to train Bernoulli and Multinomial Naive Bayes models and compare results.

    Input format: Each line should be: document text|label
    Example:
        This is a positive review|1
        This is a negative review|0
    """
    try:
        # Parse input data
        documents, labels = parse_input_data(text)

        if len(documents) < 10:
            return {
                "error": "Please provide at least 10 documents for proper train/test/validation split.",
                "documents_provided": len(documents)
            }

        # Check if we have at least 2 classes
        unique_labels = list(set(labels))
        if len(unique_labels) < 2:
            return {
                "error": "Please provide documents with at least 2 different labels for classification.",
                "unique_labels": unique_labels
            }

        # Preprocess documents
        preprocessed_docs = [preprocess_text_advanced(doc, use_stemming=True, use_lemmatization=True)
                            for doc in documents]

        # Split data: 60% train, 20% test, 20% validation
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            preprocessed_docs, labels, test_size=0.2, random_state=42, stratify=labels
        )

        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val  # 0.25 of 0.8 = 0.2
        )

        # TF-IDF Vectorization
        tfidf_vectorizer = TfidfVectorizer(max_features=500, min_df=1, max_df=0.8)
        X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
        X_test_tfidf = tfidf_vectorizer.transform(X_test)
        X_val_tfidf = tfidf_vectorizer.transform(X_val)

        # Train Bernoulli Naive Bayes
        bnb_model = BernoulliNB()
        bnb_model.fit(X_train_tfidf, y_train)

        # Predictions - Bernoulli
        y_train_pred_bnb = bnb_model.predict(X_train_tfidf)
        y_test_pred_bnb = bnb_model.predict(X_test_tfidf)
        y_val_pred_bnb = bnb_model.predict(X_val_tfidf)

        # Accuracies - Bernoulli
        train_acc_bnb = accuracy_score(y_train, y_train_pred_bnb)
        test_acc_bnb = accuracy_score(y_test, y_test_pred_bnb)
        val_acc_bnb = accuracy_score(y_val, y_val_pred_bnb)

        # Train Multinomial Naive Bayes
        mnb_model = MultinomialNB()
        mnb_model.fit(X_train_tfidf, y_train)

        # Predictions - Multinomial
        y_train_pred_mnb = mnb_model.predict(X_train_tfidf)
        y_test_pred_mnb = mnb_model.predict(X_test_tfidf)
        y_val_pred_mnb = mnb_model.predict(X_val_tfidf)

        # Accuracies - Multinomial
        train_acc_mnb = accuracy_score(y_train, y_train_pred_mnb)
        test_acc_mnb = accuracy_score(y_test, y_test_pred_mnb)
        val_acc_mnb = accuracy_score(y_val, y_val_pred_mnb)

        # Generate plot
        plot_base64 = create_plot(train_acc_bnb, test_acc_bnb, val_acc_bnb,
                                  train_acc_mnb, test_acc_mnb, val_acc_mnb)

        # Prepare results
        results = {
            "success": True,
            "dataset_info": {
                "total_documents": len(documents),
                "train_size": len(X_train),
                "test_size": len(X_test),
                "validation_size": len(X_val),
                "num_features": X_train_tfidf.shape[1],
                "unique_labels": unique_labels
            },
            "bernoulli_nb": {
                "training_accuracy": round(train_acc_bnb, 4),
                "testing_accuracy": round(test_acc_bnb, 4),
                "validation_accuracy": round(val_acc_bnb, 4),
                "classification_report": classification_report(y_test, y_test_pred_bnb, output_dict=True),
                "confusion_matrix": confusion_matrix(y_test, y_test_pred_bnb).tolist()
            },
            "multinomial_nb": {
                "training_accuracy": round(train_acc_mnb, 4),
                "testing_accuracy": round(test_acc_mnb, 4),
                "validation_accuracy": round(val_acc_mnb, 4),
                "classification_report": classification_report(y_test, y_test_pred_mnb, output_dict=True),
                "confusion_matrix": confusion_matrix(y_test, y_test_pred_mnb).tolist()
            },
            "comparison": {
                "better_model": "Bernoulli NB" if test_acc_bnb > test_acc_mnb else "Multinomial NB" if test_acc_mnb > test_acc_bnb else "Tie",
                "accuracy_difference": round(abs(test_acc_bnb - test_acc_mnb), 4)
            },
            "plot": plot_base64,
            "preprocessing": {
                "stemming": "Applied",
                "lemmatization": "Applied",
                "stopword_removal": "Applied",
                "vectorization": "TF-IDF"
            }
        }

        return results

    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "error_type": type(e).__name__
        }

