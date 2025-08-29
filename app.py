from flask import Flask, request, render_template
import joblib
import os

app = Flask(__name__)

model_path = os.path.join("notebooks", "models", "sentiment_model.pkl")
vec_path = os.path.join("notebooks", "models", "tfidf_vectorizer.pkl")

model = joblib.load(model_path)
vectorizer = joblib.load(vec_path)

@app.route("/", methods=["GET", "POST"])
def home():
    sentiment = None

    if request.method == "POST":
        action = request.form.get("action")

        if action == "clear":
            return render_template("index.html", sentiment=None)

        text = request.form.get("text", "").strip()
        if text:
            vec = vectorizer.transform([text])
            prob = model.predict_proba(vec)[0]
            confidence = abs(prob[1] - 0.5)

            if confidence < 0.2:
                sentiment = "neutral"
            else:
                sentiment = "positive" if prob[1] > 0.5 else "negative"
        else:
            sentiment = "Please enter some text."

    return render_template("index.html", sentiment=sentiment)



if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
