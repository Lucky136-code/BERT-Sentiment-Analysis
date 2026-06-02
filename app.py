import os
import torch
from flask import Flask, request, jsonify
from model import SentimentClassifier
from inference import BatchPredictor
from transformers import BertTokenizer
import config

app = Flask(__name__)
predictor = None


def load_predictor():
    global predictor
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SentimentClassifier()
    state_dict = torch.load(
        os.path.join(config.MODEL_DIR, "best_model.pt"),
        map_location=device
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    tokenizer = BertTokenizer.from_pretrained(config.MODEL_DIR)
    predictor = BatchPredictor(model, tokenizer, device)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "missing 'text' field"}), 400

    text = data["text"]
    if isinstance(text, str):
        result = predictor.predict(text)
        return jsonify(result)

    return jsonify({"error": "'text' must be a string, use /predict/batch for multiple"}), 400


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    data = request.get_json()
    if not data or "texts" not in data:
        return jsonify({"error": "missing 'texts' field"}), 400

    texts = data["texts"]
    if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
        return jsonify({"error": "'texts' must be a list of strings"}), 400

    if len(texts) > 64:
        return jsonify({"error": "max 64 texts per request"}), 400

    results = predictor.predict_batch(texts)
    return jsonify({"results": results})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": config.PRETRAINED_MODEL})


if __name__ == "__main__":
    load_predictor()
    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=False
    )
