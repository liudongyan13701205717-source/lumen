// P0 实验 2c：小嵌入模型 CPU/GPU 延迟对比 + 质量抽查（bge-small-en vs Qwen3-Embedding-0.6B）。
// 用法：bun run lumen/experiments/embed_small_bench.mjs
import { getLlama } from "C:/Users/Fisher/.bun/install/global/node_modules/node-llama-cpp/dist/index.js";

const MODELS = {
  "bge-small-en (33M)": "C:/Users/Fisher/.local/share/gno/models/bge-small-en-v1.5-q8_0.gguf",
  "Qwen3-Emb-0.6B (600M)": "C:/Users/Fisher/.local/share/gno/models/Qwen3-Embedding-0.6B-Q8_0.gguf",
};

const DOC = "asyncio.wait_for cancels the inner task when the timeout expires and raises TimeoutError; asyncio.timeout() is a context manager added in Python 3.11 for the same purpose, and cancellation propagates through the await chain so cleanup handlers run.";
const docs = Array.from({ length: 10 }, () => DOC);
const queries = {
  en: "how to cancel an asyncio task after a timeout",
  zh: "我在 Python 里用 asyncio 等一个任务，超时之后想把底层的协程安全地取消掉",
};
const unrelated = "A classic French recipe for coq au vin marinates chicken in red wine with lardons and mushrooms.";

const cos = (a, b) => { let d = 0, na = 0, nb = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; } return d / Math.sqrt(na * nb); };
const vec = (e) => Array.from(e.vector ?? e);

for (const [gpu, label] of [[false, "CPU"], [true, "GPU"]]) {
  for (const [name, path] of Object.entries(MODELS)) {
    if (!gpu && name.startsWith("Qwen3")) continue; // Qwen3 CPU 已测过（2872ms），跳过
    if (gpu && !name.startsWith("Qwen3")) { /* bge-small GPU 也测 */ }
    const llama = await getLlama({ gpu });
    const model = await llama.loadModel({ modelPath: path });
    const emb = await model.createEmbeddingContext({ contextSize: 2048 });

    const t0 = performance.now();
    for (const d of docs) await emb.getEmbeddingFor(d);
    const perDoc = (performance.now() - t0) / docs.length;

    const qv = {}; for (const [k, q] of Object.entries(queries)) qv[k] = vec(await emb.getEmbeddingFor(q));
    const dv = vec(await emb.getEmbeddingFor(DOC));
    const uv = vec(await emb.getEmbeddingFor(unrelated));

    console.log(`${label.padEnd(3)} ${name.padEnd(24)} perDoc=${perDoc.toFixed(0).padStart(5)}ms  dim=${dv.length}  en-q→doc=${cos(qv.en, dv).toFixed(3)}  zh-q→doc=${cos(qv.zh, dv).toFixed(3)}  en-q→unrel=${cos(qv.en, uv).toFixed(3)}`);
  }
}
