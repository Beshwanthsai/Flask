from flask import Flask, render_template, request
from Tfidf import TfidfProcessor

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    result = {}
    corpus_text = ""
    query_text = ""

    if request.method == "POST":
        corpus_text = request.form.get("corpus", "")
        query_text = request.form.get("query", "")
        docs = [line.strip() for line in corpus_text.splitlines() if line.strip()]

        if docs:
            tf = TfidfProcessor()
            df = tf.fit_transform(docs)
            per_doc = []
            for i, row in df.iterrows():
                per_doc.append({"doc_index": i+1, "top": tf.top_n_terms(row, n=10)})
            result["per_doc"] = per_doc

            if query_text.strip():
                qdf = tf.transform([query_text.strip()])
                result["query_top"] = tf.top_n_terms(qdf.iloc[0], n=10)

    return render_template("index.html", result=result, corpus=corpus_text, query=query_text)

@app.route("/about")
def about():
    return render_template('about.html')

if __name__ == "__main__":
    app.run(debug=True)
