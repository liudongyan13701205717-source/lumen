// P0 实验 2b：Qwen3-Embedding-0.6B 在 CPU 上的单文档嵌入延迟（对照实验 2 的 GPU 33ms/篇）。
// 用法：bun run lumen/experiments/embed_cpu_bench.mjs
import { getLlama } from "C:/Users/Fisher/.bun/install/global/node_modules/node-llama-cpp/dist/index.js";

const MODEL = "C:/Users/Fisher/.local/share/gno/models/Qwen3-Embedding-0.6B-Q8_0.gguf";
const t0 = performance.now();
const llama = await getLlama({ gpu: false });
const model = await llama.loadModel({ modelPath: MODEL });
const tLoad = performance.now() - t0;
const emb = await model.createEmbeddingContext({ contextSize: 2048 });
const tCtx = performance.now() - t0 - tLoad;

// 模拟 BM25 裁剪后的短文档（约 80–150 token）
const docs = Array.from({ length: 20 }, (_, i) =>
  `Document ${i}: asyncio.wait_for cancels the inner task when the timeout expires and raises TimeoutError; asyncio.timeout() is a context manager added in Python 3.11 for the same purpose, and cancellation propagates through the await chain so cleanup handlers run.`
);
const q = "我在 Python 里用 asyncio 等一个任务，超时之后想把底层的协程安全地取消掉";

const tq = performance.now();
const qv = await emb.getEmbeddingFor(q);
const tqMs = performance.now() - tq;

const td = performance.now();
const vecs = [];
for (const d of docs) vecs.push(await emb.getEmbeddingFor(d));
const perDoc = (performance.now() - td) / docs.length;

console.log(`cpu load=${tLoad.toFixed(0)}ms ctx=${tCtx.toFixed(0)}ms query=${tqMs.toFixed(0)}ms perDoc=${perDoc.toFixed(0)}ms docs=${docs.length} dim=${qv.length}`);
console.log(`=> 30 docs ≈ ${(perDoc * 30 / 1000).toFixed(1)}s, 100 docs ≈ ${(perDoc * 100 / 1000).toFixed(1)}s, 300 docs ≈ ${(perDoc * 300 / 1000).toFixed(1)}s`);
