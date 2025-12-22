# python
# File: `Project/app.py`
from flask import Flask, render_template, request, send_from_directory, abort, jsonify
from pathlib import Path

from service.skill1 import preprocess_text
from service.skill2 import bag_of_words
from service.skill3 import compute_tfidf_from_text
from service.skill4 import train_and_compare_naive_bayes

app = Flask(__name__)


@app.route('/')
def home():
    return render_template('index.html')


# -------- Skill 1 : Preprocessing --------
@app.route('/skill1', methods=['GET', 'POST'])
def skill1():
    result = None
    if request.method == 'POST':
        text = request.form['text']
        docs = [s.strip() for s in text.split(',')]
        result = [preprocess_text(i) for i in docs]

    return render_template('skill1.html', result=result)


# -------- Skill 2 : Bag of Words --------
@app.route('/skill2', methods=['GET', 'POST'])
def skill2():
    bow = None
    if request.method == 'POST':
        doc1 = request.form['doc1']
        doc2 = request.form['doc2']
        bow = bag_of_words(doc1, doc2)

    return render_template('skill2.html', bow=bow)


# -------- Skill 3 : TF-IDF (page + API) --------
@app.route('/skill3', methods=['GET', 'POST'])
def skill3():
    docs_text = ""
    results = None
    if request.method == 'POST':
        # Server-side fallback (form submit)
        docs_text = request.form.get('documents', "")
        # Do not save a JSON file; return results with a 'json' key for display
        results = compute_tfidf_from_text(docs_text, save_file=False)
    return render_template('skill3.html', docs_text=docs_text, results=results)


@app.route('/api/skill3', methods=['POST'])
def api_skill3():
    """Accepts JSON or form data and returns TF-IDF result as JSON.
    Expected payload (JSON): { "documents": "Doc1\nDoc2\n..." }
    Or form data with 'documents' field.
    """
    try:
        if request.is_json:
            payload = request.get_json()
            docs_text = payload.get('documents', '') if isinstance(payload, dict) else ''
        else:
            docs_text = request.form.get('documents', '')

        docs_text = (docs_text or '').strip()
        if not docs_text:
            return jsonify({"error": "No documents provided. Please provide at least one document."}), 400

        # Safety limits
        if len(docs_text) > 200000:  # ~200 KB
            return jsonify({"error": "Input too large. Please provide smaller input (max ~200KB)."}), 413

        # Compute TF-IDF without saving files
        result = compute_tfidf_from_text(docs_text, save_file=False)

        # Ensure JSON-safe structure
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500


# -------- Skill 4 : Naive Bayes Comparison --------
@app.route('/skill4', methods=['GET', 'POST'])
def skill4():
    docs_text = ""
    results = None
    if request.method == 'POST':
        docs_text = request.form.get('documents', "")
        if docs_text.strip():
            results = train_and_compare_naive_bayes(docs_text)
    return render_template('skill4.html', docs_text=docs_text, results=results)


if __name__ == '__main__':
    app.run(debug=True, port=5001)
