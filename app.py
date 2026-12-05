from flask import Flask, render_template, request, jsonify
import sqlite3
import joblib
from lime.lime_text import LimeTextExplainer

app = Flask(__name__)

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

explainer = LimeTextExplainer(class_names=["Legit", "Fraud"])

def predict_proba(texts):
    vec = vectorizer.transform(texts)
    return model.predict_proba(vec)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    text = data["description"]

    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]

    result = "Fraud" if pred == 1 else "Legit"

    # Save to database
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("INSERT INTO jobs (description, prediction) VALUES (?, ?)", (text, result))
    conn.commit()
    conn.close()

    # Explainability
    exp = explainer.explain_instance(text, predict_proba, num_features=5)
    explanation = exp.as_list()

    return jsonify({
        "prediction": result,
        "explanation": explanation
    })

if __name__ == "__main__":
    app.run(debug=True)