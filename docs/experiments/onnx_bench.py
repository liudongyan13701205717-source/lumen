"""P0 实验 2f：ONNX Runtime (fastembed) 的 CPU 嵌入延迟 —— 对照 llama.cpp gguf 路径。

基线（llama.cpp gguf, 本机 CPU）：
  Qwen3-Emb-0.6B Q8:  2736 ms/doc（60 token）/ 891 ms/doc（17 token）
  bge-small-en Q8:     176 ms/doc

用法：.venv/Scripts/python lumen/experiments/onnx_bench.py
"""
import os
import time
import numpy as np

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")  # HF 直连不通，走镜像
from fastembed import TextEmbedding

DOC_LONG = ("asyncio.wait_for cancels the inner task when the timeout expires and raises TimeoutError; "
            "asyncio.timeout() is a context manager added in Python 3.11 for the same purpose, and cancellation "
            "propagates through the await chain so cleanup handlers run.")
DOC_SHORT = "asyncio.wait_for cancels the inner task on timeout and raises TimeoutError."
N = 16

def bench(model_name: str, label: str) -> None:
    t0 = time.perf_counter()
    m = TextEmbedding(model_name=model_name, providers=["CPUExecutionProvider"])
    t_load = time.perf_counter() - t0

    # 预热
    next(m.embed([DOC_SHORT]))

    docs_long = [DOC_LONG] * N
    docs_short = [DOC_SHORT] * N

    t0 = time.perf_counter()
    vs = list(m.embed(docs_long))
    long_ms = (time.perf_counter() - t0) / N * 1000

    t0 = time.perf_counter()
    list(m.embed(docs_short))
    short_ms = (time.perf_counter() - t0) / N * 1000

    # 质量抽查：查询→相关 / 无关
    q = list(m.embed(["how to cancel an asyncio task after a timeout"]))[0]
    d = vs[0]
    u = list(m.embed(["A classic French recipe for coq au vin marinates chicken in red wine."]))[0]
    cos = lambda a, b: float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    dim = len(d)

    print(f"{label:<28} load={t_load:>5.1f}s  long={long_ms:>6.1f}ms  short={short_ms:>6.1f}ms  dim={dim}  "
          f"q→rel={cos(q, d):.3f}  q→unrel={cos(q, u):.3f}")

if __name__ == "__main__":
    print(f"onnxruntime CPU, {N} docs per batch\n")
    bench("BAAI/bge-small-en-v1.5", "bge-small-en (33M)")
    bench("BAAI/bge-small-zh-v1.5", "bge-small-zh (24M)")
    bench("BAAI/bge-base-en-v1.5", "bge-base-en (109M)")
    # bge-m3 不在 fastembed 支持列表；多语言大模型用 multilingual-e5
    bench("intfloat/multilingual-e5-large", "m-e5-large (560M)")
