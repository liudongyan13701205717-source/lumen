# P0 基线实测结果（2026-12-31）

> 环境：Ryzen 9 8940HX（16C/32T）· RTX 5070 Laptop 8GB · 15GB RAM · Windows · Python 3.14.11（uv venv，onnxruntime 1.32）· Python 3.15.3（系统，tantivy 0.27）· bun 1.5 / node 26（node-llama-cpp 3.20）
> 所有数字为**当次实测**，每项标注工具与模型。

## 一句话结论

**CPU 问题已解决。** 原设计（gguf + node-llama-cpp）在 CPU 上嵌入 2.7 秒/篇、改写 28 秒/次，不可用；换 ONNX Runtime + 规则改写后，嵌入 **9.5 ms/篇**、改写 **0.09 ms/次**，30 篇临时索引从 82 秒降到 **0.3 秒**。代价是慢路径改写（多视角）在 CPU 上不做，只有规则版。

## 1. 环境决策

| 项 | 决定 | 原因 |
|---|---|---|
| Python 版本 | **3.14**（`lumen/.venv`，uv 管理） | onnxruntime 1.29 有 cp314 轮子，**没有 cp315**；系统 3.15 不动 |
| 嵌入运行时 | **ONNX Runtime**（fastembed） | 比 llama.cpp gguf 快 18–288 倍（见 §3） |
| 全文索引 | **tantivy 0.27**（cp311-abi3，3.14/3.15 都能装） | 阿里云镜像 `mirrors.aliyun.com/pypi/simple` 可下；pypi 直连超时、清华/中科大 403 |
| 中文分词 | **jieba 0.42.1** | 纯 Python，不受版本影响 |
| HF 模型下载 | `HF_ENDPOINT=https://hf-mirror.com` | huggingface.co 不通 |
| GGUF 模型（仅实验对照） | `Qwen/Qwen3-1.7B-GGUF` 官方只有 **Q8_0**（1.83GB），**没有 Q4** —— 设计 v0.6 写的"Q4"是笔误 | — |

## 2. Tantivy 临时索引（设计 §4.3.4 "百篇级 10–100 ms 估"）

| 文档数 | 建索引 | 搜索 |
|---|---|---|
| 10 | 8.2 ms | 0.3 ms |
| 100 | 9.4 ms | 0.2 ms |
| 300 | 7.9 ms | 0.1 ms |
| 1000 | **10.8 ms** | 0.1 ms |

实测比估计快一个数量级。**临时索引的词面路在 CPU 上零负担。**

## 3. 嵌入：gguf（node-llama-cpp）vs ONNX（fastembed），均为 CPU

| 模型 | gguf | **ONNX** | 提速 | 维度 | 英文 q→相关 | 英文 q→无关 |
|---|---|---|---|---|---|---|
| bge-small-en (33M) | 176 ms | **9.5 ms** | **18.5×** | 384 | 0.804 | 0.398 |
| bge-small-zh (24M) | — | **7.6 ms** | — | 512 | 0.803 | 0.459 |
| bge-base-en (109M) | — | **40.9 ms** | — | 768 | 0.830 | 0.309 |
| multilingual-e5-large (560M) | — | **129 ms** | — | 1024 | 0.905 | 0.743 |
| Qwen3-Emb-0.6B (600M) Q8 | **2,736 ms** | （无 ONNX 版，未测） | — | 1024 | 0.838 (GPU) | 0.170 (GPU) |

gguf 慢的诊断（排除法，均实测）：线程 4→32 不影响；短文档 891 ms / 长文档 2,736 ms 线性；bun 与 node 同慢；同机同模型 gno 曾跑出 325 ms/块。**结论：node-llama-cpp 的 gguf embedding 路径在本机不是 CPU 最优后端，不再追查，直接换 ONNX。**

GPU 对照（gguf）：Qwen3-0.6B 37 ms/篇，bge-small-en 93 ms/篇。

### 排序质量（6 查询 × 相关 2 + 干扰 4，MRR / R@3，CPU）

| 模型 | MRR | R@3 | 查询+6 篇总耗时 |
|---|---|---|---|
| bge-small-en | 0.917 | 0.917 | **56 ms** |
| bge-small-zh | 0.917 | 0.917 | **27 ms** |
| bge-base-en | 0.917 | **1.000** | 181 ms |
| m-e5-large | **1.000** | **1.000** | 677 ms |

bge-small-en 对**中文查询 → 英文文档**也能排对（跨语言对齐有效）。m-e5-large 的绝对分数偏高（无关 0.743），排序仍正确，但不能拿绝对值当阈值。

## 4. 改写：LLM vs 规则

| 方案 | GPU | CPU | 质量 |
|---|---|---|---|
| Qwen3-1.7B Q8（node-llama-cpp） | p50 **646 ms** | p50 **27,867 ms** | 中文→英文有效；但 3 个改写是**同义反复**（"how to.../what is.../how can I..."），不是真正的多视角 |
| **规则改写**（jieba + 术语表 + 实体） | — | **0.09 ms** | 关键词版 + 跨语言版；实验 3 验证过的那组关键词（`coroutine timeout cancel API Python asyncio`）规则版能直接产出 |

**决定**：改写默认走规则版（所有平台）。LLM 多视角改写只在 GPU 且 QPP 判难时启用，且提示词要重写（当前提示词产出同义反复）。

## 5. 对设计 v0.6 的修订

| 设计原文 | 实测 | 修订 |
|---|---|---|
| §6.2 "Tantivy 百篇级 10–100 ms（估）" | 1000 篇 10.8 ms | 改为实测值 |
| §6.2 "Qwen3-Embedding-0.6B 本机 GPU 33 ms；CPU 未实测" | CPU 2,736 ms（gguf） | CPU 不用 Qwen3-0.6B；改用 bge-small-en（9.5 ms） |
| §3 "无 GPU 时 CPU 估算慢 5–10 倍" | gguf 慢 74×；ONNX 快路径 **3.5×**（bge-small-en GPU 93 → CPU 9.5 反而更快，因小模型 GPU 开销大于收益） | 改为 ONNX 实测 |
| §4.3.1 "改写器 Qwen3-1.7B-Q4（本地，~100–400 ms）" | 官方无 Q4；Q8 GPU 646 ms / CPU 27.9 s | 改为"规则改写默认；LLM 改写仅 GPU + 难查询" |
| §9 P0 "下载 Qwen3-1.7B-Q4" | 已下 Q8_0 并实测 | 完成 |
| §9 P0 "tantivy 装不上则降级 rank_bm25" | 装上了 | 不降级 |
| §1.3 "零硬件依赖：8GB 内存无 GPU 可运行（允许慢）" | **成立**：CPU 快路径 嵌入 0.3 s + BM25 10 ms + 改写 0.1 ms | 改为"实测成立" |

## 6. 新的技术栈（取代设计 §6.2 的对应行）

| 环节 | 快路径（CPU 默认） | 慢路径（有 GPU / 难查询） |
|---|---|---|
| 意图分类 | 规则 + MiniLM-ONNX（待测） | 同左 |
| 改写 | **规则改写**（jieba + 术语表，0.09 ms） | LLM 多视角（提示词待重写） |
| 临时索引-词面 | Tantivy（10 ms/千篇） | 同左 |
| 临时索引-语义 | **bge-small-en ONNX**（9.5 ms/篇） | m-e5-large ONNX（129 ms）或 Qwen3-0.6B gguf GPU（37 ms） |
| 融合 | RRF k=60 | 同左 |
| 重排 | 跳过 | bge-reranker（待测） |

## 7. 实验脚本索引

| 脚本 | 测什么 | 解释器 |
|---|---|---|
| `lumen/experiments/tantivy_bench.py` | Tantivy 建索引延迟 | 3.14 / 3.15 |
| `lumen/experiments/onnx_bench.py` | ONNX 嵌入延迟 + 质量 | **3.14** |
| `lumen/experiments/onnx_rank_bench.py` | 四模型排序质量 | **3.14** |
| `lumen/experiments/rewrite_rules_bench.py` | 规则改写延迟 + 结果 | **3.14** |
| `lumen/experiments/rewrite_bench.mjs` | LLM 改写 GPU/CPU 延迟 | bun |
| `lumen/experiments/embed_cpu_bench.mjs` | gguf CPU 嵌入 | bun |
| `lumen/experiments/embed_small_bench.mjs` | gguf 小模型 CPU/GPU 对照 | bun |
| `lumen/experiments/thread_bench.mjs` | 线程数影响（结论：无） | bun |
| `lumen/experiments/batch_bench.mjs` | 长短文档延迟（结论：线性） | bun |

## 8. 端到端闭环实测（评测集 v0 前 10 条，技术类）

| | nDCG@10 | MRR | Recall@10 | p50 延迟 |
|---|---|---|---|---|
| **Lumen v0**（规则改写 + HN/npm/GitHub/Crossref 召回 + Tantivy + bge-small RRF） | 0.192 | 0.200 | 0.200 | **5.1 s** |
| **Bing 原句直搜**（基线） | 0.339 | 0.500 | 0.367 | ~0.3 s |

**P0 验收指标"nDCG@10 > Bing 原句"：未达成。** 原因分析见下。

### 逐条对比揭示的核心问题

| 查询类型 | Bing | Lumen | 原因 |
|---|---|---|---|
| 中文长句，首词是普通词（T01 `我在...`、T03 `为什么...`、T08 `does`） | **0**（跑偏到字典） | 0 或 **1.0** | Bing 跑偏；Lumen 靠改写救回来一部分 |
| 首词是技术专名（T04 sqlite、T05 react、T06 k8s、T09 postgres） | **0.47–0.67**（命中官网首页） | 0 | **Lumen 的源不索引官网文档** |
| 首词是工具名 + 有 GitHub 同名仓库（T07 git） | 0.97 | 1.0 | 都能命中 |

**结论**：Lumen 赢在"改写救回中文长句"（T03 Bing=0 → Lumen=1.0），输在"**没有一个源能召回 docs.python.org / sqlite.org / react.dev 这类官方文档站**"。GitHub 搜仓库、npm 搜包、HN 搜帖子——它们都不索引文档页。这正是设计 §4.0 预判的"L0 开放源只覆盖垂直领域"，P0 把这个边界量化了。

### 这不是 bug，是架构缺口

要召回官方文档，只有三条路：
1. **加一个能搜全网的源** —— 免费的只有 Bing RSS（条款限个人非商用）和逆向 SERP（Whoogle 已死）。
2. **做 L1 社区分片索引** —— 用户已决定 v1.0 不做。
3. **直接抓官方文档站的站内搜索** —— docs.python.org 有搜索页、sqlite.org 没有、react.dev 有 Algolia。每站一个适配器，工作量线性增长，且覆盖面有限。

**这需要用户决定**（见下）。

## 9. 闭环中发现的其他问题（P1 待修）

- [ ] HN Algolia 对 3 词 AND 匹配经常 0 结果；已改为取前 2 词，但仍不如 2 词短查询
- [ ] Crossref 对技术查询返回无关论文（消防、消毒剂）；已用意图路由隔离，但意图分类是规则版，误判未量化
- [ ] nDCG 评分函数：同域名给 2 分导致 DCG 可超 IDCG，临时用 `min(1.0, …)` 绷带；P1 改为标准 nDCG
- [ ] 抓取 30 页 3–5 秒（p50），是延迟瓶颈；需 SSRF 防护、按域名限速、引擎瀑布
- [ ] 首次运行 jieba 加载 700 ms（冷启动），需常驻进程

## 10. 待做（P1）

- [ ] **用户决定：官方文档召回走哪条路**（§8）
- [ ] 意图分类：MiniLM-ONNX CPU 延迟 + 50 条标注准确率
- [ ] 评测集扩到 50 条跑全量
- [ ] 抓取层：SSRF 防护、域名限速、2 s 硬超时、引擎瀑布
- [ ] 标准 nDCG
