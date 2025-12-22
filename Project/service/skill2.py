import sys
import os
from collections import Counter

# Add service folder to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from skill1 import preprocess_text


def bag_of_words(doc1, doc2):
    # Preprocess documents
    clean_doc1 = preprocess_text(doc1)
    clean_doc2 = preprocess_text(doc2)

    # Tokenize
    tokens1 = clean_doc1.split()
    tokens2 = clean_doc2.split()

    # Vocabulary
    vocabulary = sorted(set(tokens1 + tokens2))

    # Frequency count
    bow_doc1 = Counter(tokens1)
    bow_doc2 = Counter(tokens2)

    bow = []
    for word in vocabulary:
        bow.append({
            "word": word,
            "doc1": bow_doc1.get(word, 0),
            "doc2": bow_doc2.get(word, 0)
        })

    return bow