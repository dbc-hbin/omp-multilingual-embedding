import json
import math
import statistics
import sys
import time
import urllib.request
from urllib.error import HTTPError

URL = "http://127.0.0.1:8318/v1"
MODEL = "microsoft/harrier-oss-v1-0.6b"


def embed(texts):
    request = urllib.request.Request(
        URL + "/embeddings",
        data=json.dumps({"model": MODEL, "input": texts}).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        body = json.load(response)
    elapsed = time.perf_counter() - start
    assert body["model"] == MODEL, body["model"]
    rows = sorted(body["data"], key=lambda row: row["index"])
    assert [row["index"] for row in rows] == list(range(len(texts)))
    vectors = [row["embedding"] for row in rows]
    for vector in vectors:
        assert len(vector) == 1024
        assert all(math.isfinite(value) for value in vector)
        assert abs(math.sqrt(sum(value * value for value in vector)) - 1) < 0.005
    return vectors, elapsed


if __name__ == "__main__":
    if sys.platform == "darwin":
        import mlx.core as mx

        assert mx.metal.is_available()
        assert mx.default_device() == mx.gpu
        print("MLX device:", mx.default_device(), mx.device_info()["device_name"])
    with urllib.request.urlopen(URL + "/models", timeout=10) as response:
        assert json.load(response)["data"][0]["id"] == MODEL
    for payload in ({"model": MODEL, "input": []}, {"model": "wrong-model", "input": "hello"}):
        request = urllib.request.Request(
            URL + "/embeddings", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(request, timeout=10)
        except HTTPError as error:
            assert error.code == 422, error.code
        else:
            raise AssertionError("Invalid input was accepted")
    texts = ["맥에서 로컬 메모리 검색", "local memory search on Mac"]
    vectors, elapsed = embed(texts)
    print("API: 2 x 1024 normalized vectors; seconds:", round(elapsed, 3))
    padded_texts = ["hello", "한국어 문서 검색", "A longer sentence with mixed padding."]
    batched, _ = embed(padded_texts)
    for text, vector in zip(padded_texts, batched):
        single, _ = embed([text])
        cosine = sum(a * b for a, b in zip(vector, single[0]))
        assert cosine > 0.99998, (text, cosine)
    print("PASS: mixed-length batch matches individual embeddings")
    query, relevant, unrelated = embed([
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
        "Query: 맥에서 로컬 메모리 검색",
        "On a Mac, local memory search retrieves stored memories using a local text embedding model.",
        "Tomatoes and basil grow best in a sunny garden with well-drained soil.",
    ])[0]
    assert sum(a * b for a, b in zip(query, relevant)) > sum(a * b for a, b in zip(query, unrelated))
    print("PASS: Korean query ranks the relevant English passage above the unrelated one")
    embed([f"Embedding batch input {index}" for index in range(64)])
    print("PASS: OMP's default 64-item embedding batch")
    timings = [embed(texts[:1])[1] for _ in range(5)]
    print("Warm single-query median seconds:", round(statistics.median(timings), 3))
    print("PASS: Harrier HTTP embeddings, dimensions and normalization")
