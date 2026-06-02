import time
import requests
import json
import sys


def test_single(url):
    payload = {"text": "This movie was absolutely fantastic, I loved every minute of it!"}
    start = time.time()
    resp = requests.post(f"{url}/predict", json=payload)
    elapsed = (time.time() - start) * 1000
    print(f"Single prediction: {resp.json()} ({elapsed:.1f}ms)")


def test_batch(url):
    payload = {
        "texts": [
            "Terrible movie, complete waste of time.",
            "One of the best films I have ever seen!",
            "The acting was wooden and the plot made no sense.",
            "Absolutely brilliant, a masterpiece of modern cinema.",
            "I fell asleep halfway through, so boring.",
            "Great performances and a gripping storyline.",
            "The worst movie of the year by far.",
            "Loved the soundtrack and the cinematography was stunning."
        ]
    }
    start = time.time()
    resp = requests.post(f"{url}/predict/batch", json=payload)
    elapsed = (time.time() - start) * 1000
    results = resp.json()["results"]
    print(f"\nBatch prediction ({len(results)} items, {elapsed:.1f}ms):")
    for i, r in enumerate(results):
        print(f"  [{r['label']:>8}] ({r['confidence']:.3f}) {payload['texts'][i][:60]}")


def test_health(url):
    resp = requests.get(f"{url}/health")
    print(f"Health: {resp.json()}")


def latency_comparison(url, n=20):
    texts = [
        "Great movie!", "Terrible film.", "Average at best.",
        "Loved it!", "Hated every second.", "Pretty good actually.",
        "Not my cup of tea.", "Absolutely wonderful!",
        "Boring and predictable.", "A true gem."
    ] * 2

    print(f"\nLatency comparison ({n} texts):")

    start = time.time()
    for text in texts[:n]:
        requests.post(f"{url}/predict", json={"text": text})
    sequential_time = (time.time() - start) * 1000

    start = time.time()
    requests.post(f"{url}/predict/batch", json={"texts": texts[:n]})
    batch_time = (time.time() - start) * 1000

    reduction = ((sequential_time - batch_time) / sequential_time) * 100
    print(f"  Sequential: {sequential_time:.1f}ms")
    print(f"  Batched:    {batch_time:.1f}ms")
    print(f"  Reduction:  {reduction:.1f}%")


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5000"
    test_health(url)
    test_single(url)
    test_batch(url)
    latency_comparison(url)
