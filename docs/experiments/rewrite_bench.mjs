// P0 实验 4：Qwen3-1.7B-Q8_0 做查询改写（Query2doc 式）的延迟实测。
// 用本机已有的 node-llama-cpp（gno 的运行时依赖）。
// 用法：bun run lumen/experiments/rewrite_bench.mjs [gpu|cpu]
import { getLlama, LlamaChatSession } from "C:/Users/Fisher/.bun/install/global/node_modules/node-llama-cpp/dist/index.js";

const MODEL = "C:/Users/Fisher/AppData/Local/gno/cache/models/Qwen3-1.7B-Q8_0.gguf";
const mode = process.argv[2] === "cpu" ? false : true;

const t0 = performance.now();
const llama = await getLlama({ gpu: mode });
const model = await llama.loadModel({ modelPath: MODEL });
const tLoad = performance.now() - t0;
const ctx = await model.createContext({ contextSize: 4096 });
const session = new LlamaChatSession({
  contextSequence: ctx.getSequence(),
  systemPrompt: "You rewrite search queries. Output ONLY the rewritten queries, one per line, nothing else.",
});
const tCtx = performance.now() - t0 - tLoad;

const cases = [
  "我在 Python 里用 asyncio 等一个任务，超时之后想把底层的协程安全地取消掉，应该用哪个 API？",
  "为什么我的 Docker 容器里的 Node 进程收不到 SIGTERM 信号，优雅退出不生效",
  "Which open source search engines index their own web crawl instead of aggregating other engines",
  "sqlite wal mode checkpoint 怎么配置才能避免 wal 文件无限增长",
  "how does HTTP 412 Precondition Failed differ from 409 Conflict in a REST API",
];

const prompt = (q) => `/no_think
Rewrite this search query into 3 different search queries (keywords, question form, English version if not English). One per line, no numbering, nothing else.

Query: ${q}

Rewrites:`;

console.log(`mode=${mode ? "gpu" : "cpu"} load=${tLoad.toFixed(0)}ms ctx=${tCtx.toFixed(0)}ms`);
const lat = [];
for (const q of cases) {
  const tq = performance.now();
  let out = "";
  const res = await session.prompt(prompt(q), { temperature: 0.3, maxTokens: 150, onTextChunk: (c) => { out += c; } });
  const dt = performance.now() - tq;
  lat.push(dt);
  console.log(`\n[${dt.toFixed(0)}ms] Q: ${q.slice(0, 50)}...`);
  console.log("   RAW:", JSON.stringify((out || res).slice(0, 300)));
}
lat.sort((a, b) => a - b);
const p50 = lat[Math.floor(lat.length / 2)];
console.log(`\n== ${lat.length} queries: p50=${p50.toFixed(0)}ms min=${lat[0].toFixed(0)}ms max=${lat[lat.length-1].toFixed(0)}ms`);
