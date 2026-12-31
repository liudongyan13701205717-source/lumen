// P0 实验 2e：CPU 嵌入 —— 单条 vs 批量，判断瓶颈是"推理"还是"调用开销"。
// 用法：bun run lumen/experiments/batch_bench.mjs [model_path]
import { getLlama } from "C:/Users/Fisher/.bun/install/global/node_modules/node-llama-cpp/dist/index.js";

const MODEL = process.argv[2] || "C:/Users/Fisher/.local/share/gno/models/Qwen3-Embedding-0.6B-Q8_0.gguf";
const DOC = "asyncio.wait_for cancels the inner task when the timeout expires and raises TimeoutError; asyncio.timeout() is a context manager added in Python 3.11 for the same purpose, and cancellation propagates through the await chain so cleanup handlers run.";
const N = 8;
const docs = Array.from({ length: N }, () => DOC);

const llama = await getLlama({ gpu: false, threads: 16 });
const model = await llama.loadModel({ modelPath: MODEL });
const emb = await model.createEmbeddingContext({ contextSize: 2048 });
await emb.getEmbeddingFor(DOC); // 预热
console.log(`model: ${MODEL.split("/").pop()}`);

// 1) 单条顺序
let t0 = performance.now();
for (const d of docs) await emb.getEmbeddingFor(d);
const single = (performance.now() - t0) / N;

// 2) 批量（rank 方法：一次输入多条）
try {
  t0 = performance.now();
  const vs = await emb.rank(DOC, docs); // rank 返回每条与 query 的相似度，内部批量编码
  const batch = (performance.now() - t0) / N;
  console.log(`single: ${single.toFixed(0)} ms/doc   batch(rank): ${batch.toFixed(0)} ms/doc   speedup: ${(single / batch).toFixed(1)}x   n=${N}`);
} catch (e) {
  console.log(`single: ${single.toFixed(0)} ms/doc   batch(rank) failed: ${String(e).slice(0, 120)}`);
}

// 3) 短文档（BM25 裁剪后的真实长度，~30 token）
const SHORT = "asyncio.wait_for cancels the inner task on timeout and raises TimeoutError.";
const shorts = Array.from({ length: N }, () => SHORT);
t0 = performance.now();
for (const d of shorts) await emb.getEmbeddingFor(d);
const shortMs = (performance.now() - t0) / N;
console.log(`short doc (~17 tokens): ${shortMs.toFixed(0)} ms/doc   (long doc ~60 tokens: ${single.toFixed(0)} ms/doc)`);
