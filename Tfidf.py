from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd

class TfidfProcessor:
    def __init__(self, max_features=None, stop_words='english'):
        self.vectorizer = TfidfVectorizer(max_features=max_features, stop_words=stop_words)
        self.fitted = False

    def fit(self, docs):
        self.matrix = self.vectorizer.fit_transform(docs)
        self.feature_names = self.vectorizer.get_feature_names_out()
        self.fitted = True
        return self.matrix

    def fit_transform(self, docs):
        self.fit(docs)
        return pd.DataFrame(self.matrix.toarray(), columns=self.feature_names)

    def transform(self, docs):
        if not self.fitted:
            raise ValueError("Vectorizer not fitted. Call fit/fit_transform first.")
        mat = self.vectorizer.transform(docs)
        return pd.DataFrame(mat.toarray(), columns=self.feature_names)

    def top_n_terms(self, doc_vector, n=10):
        # doc_vector: pandas Series or 1D array
        if hasattr(doc_vector, "values"):
            arr = doc_vector.values
        else:
            arr = doc_vector
        indices = arr.argsort()[::-1][:n]
        return [(self.feature_names[i], float(arr[i])) for i in indices if arr[i] > 0]

