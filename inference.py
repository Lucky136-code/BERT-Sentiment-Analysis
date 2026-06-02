import threading
import time
import torch
import numpy as np
from collections import deque
from transformers import BertTokenizer
from model import SentimentClassifier
import config


class BatchPredictor:
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.queue = deque()
        self.lock = threading.Lock()
        self.running = True
        self.worker = threading.Thread(target=self._process_loop, daemon=True)
        self.worker.start()

    def predict(self, text):
        event = threading.Event()
        result = {}
        with self.lock:
            self.queue.append((text, event, result))
        event.wait(timeout=5.0)
        return result.get("output", None)

    def predict_batch(self, texts):
        events = []
        results = []
        with self.lock:
            for text in texts:
                event = threading.Event()
                result = {}
                self.queue.append((text, event, result))
                events.append(event)
                results.append(result)

        for event in events:
            event.wait(timeout=5.0)

        return [r.get("output", None) for r in results]

    def _process_loop(self):
        while self.running:
            time.sleep(config.MAX_QUEUE_WAIT)
            items = []
            with self.lock:
                while self.queue and len(items) < config.INFERENCE_BATCH_SIZE:
                    items.append(self.queue.popleft())

            if not items:
                continue

            texts = [item[0] for item in items]
            try:
                outputs = self._run_batch(texts)
                for i, item in enumerate(items):
                    _, event, result = item
                    result["output"] = outputs[i]
                    event.set()
            except Exception as e:
                for _, event, result in items:
                    result["output"] = {"error": str(e)}
                    event.set()

    def _run_batch(self, texts):
        encoding = self.tokenizer(
            texts,
            max_length=config.MAX_LEN,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            logits = self.model(input_ids, attention_mask)
            probs = torch.softmax(logits, dim=1).cpu().numpy()

        results = []
        for i in range(len(texts)):
            label = "positive" if np.argmax(probs[i]) == 1 else "negative"
            confidence = float(np.max(probs[i]))
            results.append({
                "label": label,
                "confidence": round(confidence, 4),
                "probabilities": {
                    "negative": round(float(probs[i][0]), 4),
                    "positive": round(float(probs[i][1]), 4)
                }
            })
        return results

    def shutdown(self):
        self.running = False
        self.worker.join(timeout=2)
