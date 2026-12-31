// P0 实验 2d：CPU 嵌入的线程数调优。node-llama-cpp 用 getLlama({ threads }) 设线程。
// 用法：bun run lumen/experiments/thread_bench.mjs [model_path]
import { getLlama } from "C:/Users/Fisher/.bun/install/global/node_modules/node-llama-cpp/dist/index.js";

const MODEL = process.argv[2] || "C:/Users/Fisher/.local/share/gno/models/Qwen3-Embedding-0.6B-Q8_0.gguf";
const DOC = "asyncio.wait_for cancels the inner task when the timeout expires and raises TimeoutError; asyncio.timeout() is a context manager added in Python 3.11 for the same purpose, and cancellation propagates through the await chain so cleanup handlers run.";
const docs = Array.from({ length: 6 }, () => DOC);

console.log(`model: ${MODEL.split("/").pop()}`);
console.log("threads  perDoc_ms");
for (const threads of [4, 8, 16, 24, 32]) {
  const llama = await getLlama({ gpu: false, threads });
  const model = await llama.loadModel({ modelPath: MODEL });
  const emb = await model.createEmbeddingContext({ contextSize: 2048 });
  await emb.getEmbeddingFor(DOC); // 预热
  const t0 = performance.now();
  for (const d of docs) await emb.getEmbeddingFor(d);
  const perDoc = (performance.now() - t0) / docs.length;
  console.log(`${String(threads).padStart(7)}  ${perDoc.toFixed(0).padStart(9)}`);
}
