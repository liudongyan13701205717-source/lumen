# 查询时检索（无预建全网索引）架构：算法与技术调研

> 调研日期：2026-12-31。目标：为开源 Agent 搜索引擎设计提供算法依据。
> **核实说明**：本次本机到 arxiv.org / huggingface.co / raw.githubusercontent.com 全部不通（curl exit 35 / 超时；无可用代理）；`sci-forge.arxiv_search` 首次单条请求成功、随后连接被关闭。实际可用通道只有三条：① `context7`（官方 README/文档，带源链接）；② `github` MCP（仓库文件原文，带源）；③ `bing-search`（Bing RSS 基本只按首词匹配，命中率低）。因此：**标"✅"的数字均来自本次实际抓到的官方文档/README；标"未核实"的是我凭记忆给出、本次未能抓到原文确认的内容。** 未抓到的不编造数字。

---

## 0. 结论先行：一张图看懂查询时检索管线

```
用户 Query
  │
  ▼
[1] 查询理解 ──── QPP 难度预测 → 决定后面花多少算力（快/慢路径）
  │   改写 / 分解 / 路由（小模型，CPU 可跑）
  ▼
[3] 语义缓存 ──── exact → semantic → miss（miss 才继续）
  │
  ▼
[2] 实时召回 ──── 无全网索引 ⇒ 只能靠 外部搜索API / 直接抓取 拿候选 URL
  │   几十~几百篇文档 → 查询时建"临时索引"（Tantivy 内存索引 / 向量）
  ▼
[4] 重排 ──────── RRF 融合多路 → cross-encoder / ColBERT → (可选) LLM listwise
  │
  ▼
[5] 摘要 ──────── 句级打分抽取 highlights（无需 LLM）或 LLM 生成
  │
  ▼
结果（并回填缓存）
```

**一句话总结**：真正"无索引"的部分只有**召回的候选来源**（必须依赖外部搜索 API 或直接抓取）；一旦拿到几百篇文档，**重排、摘要、缓存这些环节全部可以本地、查询时完成**，且在 CPU 上可以做到秒级。

---

## 1. 查询理解与改写

### 1.1 Query2doc（Wang et al., EMNLP 2023）
- **链接**：https://arxiv.org/abs/2303.07678 ✅（Bing 抓到摘要）
- **核心思想**：few-shot 提示 LLM 生成"伪文档"（pseudo-documents），把伪文档拼到原查询后面做扩展；对稀疏（BM25）和稠密（dense）检索都有效。原文摘要："substantially improves the off-the-shelf BM25 algorithm without fine-tuning any model, particularly for hard queries from the TREC DL track" ✅
- **适用性**：**适用**。无索引架构下，查询时我们本来就要现场对几百篇文档做 BM25/向量匹配，Query2doc 把短查询变成带丰富词项的长文本，正好弥合"短 query vs 长文档"的词失配。
- **代价**：一次 LLM 调用（生成 50–150 token），这是整条链路里**最贵的一步**（秒级）。
- **缺陷**：伪文档可能引入幻觉词项；对事实型短查询收益小（知乎解读提到 BM25 相对提升约 15%，此数字出自中文博客而非原文，**未核实**）。

### 1.2 HyDE（Gao et al., ACL 2023）
- **链接**：https://arxiv.org/abs/2212.10496（本次未能抓到原文，**未核实**；知乎/CSDN 有解读）
- **核心思想**：让 LLM 先生成一个"假设性答案文档"，用它（而非原查询）去和真实文档做向量相似度。核心假设：短问题与长文档的 embedding 空间不对齐，而"答案文本"与"答案文本"天然对齐。
- **适用性**：**适用但要看场景**。在"几百篇文档现场做向量匹配"的架构下，HyDE 把查询向量变成文档向量，匹配质量更高；代价同样是多一次 LLM 调用。中文社区有轻量版 **HyDE-Summary**（只生成 1–2 句摘要）兼顾效果与速度（来自 CSDN 博客，**未核实**原论文出处）。
- **缺陷**：对事实型查询（答案是实体名）可能反而变差，因为生成的假设答案会"带偏"方向；增加延迟。

### 1.3 Least-to-Most Prompting（Zhou et al., ICLR 2023）
- **链接**：https://arxiv.org/abs/2205.10625（**未核实**，本次未抓到）
- **核心思想**："先分解再解决"：先让模型把问题拆成子问题，再按顺序逐个回答，后一步可以用前一步的结果。
- **适用性**：**适用于多跳/对比类查询**，不适用于简单事实查询。在无索引架构下，分解出的每个子查询各自走一遍"召回→重排"，算力线性倍增，所以必须配合 QPP 做门控。

### 1.4 Step-Back Prompting（Zheng et al., 2023）
- **链接**：https://arxiv.org/abs/2310.06117（**未核实**）
- **核心思想**：先让模型"后退一步"问一个更抽象、更一般的问题（如"2023 年世界杯冠军是哪国人？"→"2023 年世界杯冠军是哪个国家？"），用抽象问题的答案作为上下文再回答原问题。
- **适用性**：**适用**于需要背景知识的多跳问题；不适用于直接事实查询。

### 1.5 Rewrite-Retrieve-Read（Ma et al., 2023）
- **链接**：Rewrite-Retrieve-Read 框架 https://arxiv.org/abs/2305.14283；后续正式版 "Query Rewriting for Retrieval-Augmented Large Language Models"（**均未核实**）
- **核心思想**：把"查询改写"作为可训练模块插在"检索→阅读"之前：先改写成适合检索器的查询，再检索，再让 LLM 阅读。可以用小模型（T5 级）专门训练改写器。
- **适用性**：**高度适用**——这正是"用小模型做查询理解"的范式来源。

### 1.6 Multi-Query Expansion
- **核心思想**：让 LLM 对同一问题生成 3–5 个不同角度的查询，分别检索，最后用 RRF 融合。LlamaIndex / LangChain 都有内置实现（**未核实**具体文档）。
- **适用性**：**适用**，但 N 个查询 = N 倍召回成本。在无索引架构下，建议只在 QPP 判定为"难"时启用。

### 1.7 Query Routing / Intent Classification（小模型）
- **核心思想**：用一个小分类器（MiniLM / 0.6B LLM / 甚至 embedding + logistic 回归）把查询分成 {事实型、对比型、多跳、导航型、闲聊}，不同类型走不同管线。
- **适用性**：**必选**。这是 QPP 的前置——不知道类型就无法决定花多少算力。
- **代表**：LlamaIndex `RouterQueryEngine`、LangChain `MultiQueryRetriever`（**未核实**）。"mmai/DataConsultant" 之类专门模型本次未查到，**未核实**。

### 1.8 Query Performance Prediction（QPP）
- **核心思想**：在检索**之前**预测"这个查询会有多难"，据此决定投入（快路径 vs 慢路径）。经典 pre-retrieval 特征：查询长度、IDF 方差、词项特异性、生成伪文档后的评分分布；神经方法（Zamani & Croft 2018 等）用查询文本直接回归。
- **链接**：arxiv 1810.07877（**未核实**）
- **适用性**：**强烈适用**——它是无索引架构的"算力调度器"：简单查询 → 单路 BM25 + 不重排；难查询 → 改写 + 多路 + cross-encoder + LLM listwise。

**本节结论**：查询理解适用于无索引架构，因为这一步只碰查询文本、不碰索引，算力开销与语料规模无关；但每一步 LLM 改写都是秒级代价，所以必须用 QPP 门控，默认只做"意图分类 + 轻量改写"，把 HyDE / 多查询留给难查询。

---

## 2. 零样本 / 无索引检索

### 2.1 商用"实时检索"API 的公开描述
- **Tavily** ✅（Bing 抓到官网摘要）："the real-time search engine built for AI agents... Get high-quality, fresh, structured web context from one API." 即：**Tavily 的"实时"仍然靠它自己的索引+实时抓取**，并不是查询时遍历全网。
- **Exa** ✅（Bing 抓到官网摘要）："builds state-of-the-art indexing and retrieval systems... We lead on data freshness, comprehensiveness, and authority." 并由 exa-js README ✅ 确认支持 `type: "auto" | "neural" | "keyword"` 等搜索类型、`contents.highlights: true`、`streamSearch` 流式返回。
- **结论**：**业界没有真正"无索引"的商用搜索 API**。所谓实时 = 自有索引 + 查询时定向抓取。无索引架构里，这些 API 只能作为**候选来源**，不是"搜索引擎"本身。

### 2.2 LiveRAG / FreshLLMs / RealTime QA
- **FreshLLMs**（Vu et al., 2023）https://arxiv.org/abs/2310.03214（**未核实**）：给 LLM 配搜索引擎增强，回答新鲜事实问题；提出 FreshPrompt（把搜索结果塞进 prompt）。
- **RealTime QA**（Kasai et al., 2022）https://arxiv.org/abs/2207.13332（**未核实**：本次 Bing 命中的是微信网页版，未抓到原文）
- **LiveRAG**（SIGIR 2025）https://arxiv.org/abs/2507.00939（**未核实**）
- **适用性**：这些工作是**基准/方法**，不是无索引检索引擎；它们衡量"模型+搜索"在新鲜问题上的表现，可作为我们评测套件的一部分。

**本节结论**：不适用于作为"检索引擎"本身，因为所有商用实时 API 的实时性都来自自有索引+定向抓取；无索引架构只能把 API 当作"候选 URL 来源"，真正的排序在本地完成。

---

## 3. 语义缓存

### 3.1 GPTCache（Zilliz，开源）
- **链接**：https://github.com/zilliztech/GPTCache ✅（README 与 docs/usage.md 原文）
- **核心思想** ✅：把查询 embedding 后存入向量库，新查询先做相似度检索，超过阈值即返回缓存答案。模块化：Embedding Generator（OpenAI / ONNX / SBERT 等，也可**关掉 embedding 退化为关键词匹配缓存**）+ Vector Store（SQLite、FAISS、Milvus、Redis、memcached）+ eviction。
- **关键参数** ✅：`similarity_threshold` 默认 **0.8**，范围 (0,1)，超出抛 CacheError（源：`gptcache/config.py`）。
- **eviction** ✅：LRU / FIFO / LFU / RR（README）；`get_data_manager(..., max_size=100, eviction='LRU')`。README 自己承认"仅按条数 eviction，可能导致 OOM，更复杂策略在开发中"。
- **命中率**：README 声称"省 10x 成本、提速 100x"，**这是营销数字，未给出测试条件**；README 提供了三个评估指标（Latency / Recall / 假阳性率）和一个 benchmark 脚本，但**没有公开具体命中率数据**。
- **多级缓存（exact → semantic → full）**：README 展示了 exact match cache 示例，但**没有内置多级缓存**；需要自己把 exact dict → semantic GPTCache → 回源串起来。

**本节结论**：语义缓存适用，因为它把"重复/近似查询"挡在昂贵的 LLM 改写和外部 API 之前；但 GPTCache 的 10x/100x 是无条件测试的营销数字，命中率必须自测，且 GPTCache 本身不内置多级缓存，需自己拼。

---

## 4. 重排

### 4.1 Cross-encoder reranker
- **bge-reranker-v2 系列** ✅（FlagEmbedding 官方文档）：`bge-reranker-v2-m3` **568M 参数 / 2.27 GB**，多语言，XLM-RoBERTa-Large 骨干，"lightweight... fast inference"；`bge-reranker-v2-gemma` 2.51B / 10 GB；`bge-reranker-v2-minicpm-layerwise` 2.72B / 10.9 GB（可选层输出加速）；`bge-reranker-v2.5-gemma2-lightweight` 10.9 GB（可选层 + 压缩比）。
- **Qwen3-Reranker** ✅：0.6B / 4B / 8B 三档，28/36/36 层，32K 上下文，instruction-aware。
- **jina-reranker-v2**：本次仅抓到 jina.ai 官网，**参数/延迟未核实**。
- **Cohere rerank**：商用 API，**未核实**。
- **延迟参考**：官方文档**未给出**具体 ms 数；**未核实**。
- **适用性**：**适用**，几百篇文档的 cross-encoder 打分在 CPU 上是可接受的（百毫秒~秒级，**估**）。

### 4.2 ColBERT / ColBERTv2 / PLAID
- **链接** ✅（ColBERT README）：ColBERT (SIGIR'20) https://arxiv.org/abs/2004.12832；ColBERTv2 (NAACL'22) https://arxiv.org/abs/2112.01488；PLAID (CIKM'22) https://arxiv.org/abs/2205.09707。
- **核心思想**：late interaction——文档和查询分别编码成**多向量**（每个 token 一个向量），匹配时做 MaxSim（每个查询 token 找最相似的文档 token），精度接近 cross-encoder、速度接近双塔。ColBERTv2 用残差压缩 + 去噪监督降低空间。README 原话："enabling scalable BERT-based search over large text collections in tens of milliseconds" ✅。
- **PLAID**：ColBERT 的检索引擎，用质心交互剪枝减少 candidate 交互；README ✅ 列出可调 `ncells`、`centroid_score_threshold`、`ndocs` 以在速度与质量间权衡。
- **CPU 支持** ✅：仓库有 `cpu_inference` 分支和 `conda_env_cpu.yml`；索引 10,000 篇在免费 Colab T4 GPU 上约 6 分钟（notebook 原话）✅。
- **适用性**：**适用但偏重**。几百篇文档的场景，ColBERT 的"预计算文档向量"优势在查询时并不存在（每次都要现场编码文档），所以它的延迟≈编码所有候选文档的时间；只有在"同一批文档被反复查询"（如 Agent 多轮探索同一站点）时才值得做。
- **缺陷**：索引体积大（即使压缩后仍是单向量的 10–100 倍，**估**）；CPU 上慢。

### 4.3 LLM-based rerank（RankGPT / RankLLaMA / Listwise）
- **链接** ✅：RankLLM 仓库 https://github.com/castorini/rank_llm（README 原文）；RankGPT 论文 https://arxiv.org/abs/2304.09542（**未核实**）
- **核心思想** ✅：pointwise（MonoT5、MonoELECTRA）、pairwise（DuoT5）、listwise（RankZephyr 7B、RankVicuna、RankGPT-4o 等）。Listwise 把 20–100 篇文档放进一个 prompt 让 LLM 输出排序，用滑动窗口处理更多候选。README ✅：`window_size` 默认 20，RankGPT-4-o 示例用 `--window_size=100 --variable_passages`；MonoT5 通常重排 top-1000；DuoT5 因 O(n²) 只建议重排 top-50。
- **代价**：RankZephyr 是 7B 模型，需要 GPU 或 vLLM；商用 API 则每查询花费 API 费。
- **适用性**：**仅适合"难查询 + 有 GPU/API"的慢路径**，不适合作为默认重排。

### 4.4 RRF（Reciprocal Rank Fusion）
- **出处**：Cormack, Palmer & Clarke, SIGIR 2009（**未核实**，Bing 命中的是知乎/CSDN 解读）。
- **公式**：score(d) = Σ_i 1/(k + rank_i(d))，k 通常取 60。
- **适用性**：**强烈适用**。多路召回（BM25 + 向量 + 外部 API 结果）的分数不可比，RRF 只看排名，零成本（微秒级），是无索引架构里融合"异构来源"的首选。

### 4.5 LTR（Learning to Rank）
- **核心思想**：用标注数据训练一个打分模型（LambdaMART 等）融合多路特征。
- **适用性**：**初期不适用**——需要训练数据和特征工程；等有了用户点击/反馈日志后再上。

**本节结论**：重排适用于无索引架构，因为几百篇候选的 cross-encoder / RRF 在 CPU 上是百毫秒到秒级；但 ColBERT 和 LLM listwise 在"文档只查一次"的场景下性价比低，应只用于慢路径。

---

## 5. 抽取式摘要 / Highlight 生成

### 5.1 Exa 的 highlights
- **✅ 核实**（exa-js README）：`exa.search(query, { contents: { highlights: true } })`——在 `contents` 里开启 `highlights`，返回与查询相关的句子片段。README **没有**说明实现方式（是否用 LLM、是否用 extractive 模型）——**实现细节未核实**。
- **可借鉴的做法**：把"取回页面正文"和"抽 highlights"作为一个步骤返回，减少 Agent 自己处理长 HTML 的负担。

### 5.2 无 LLM 做 query-focused 抽取式摘要
- **方案 A：句级 cross-encoder 打分**。把文档切成句子，每句与 query 拼接送 cross-encoder（如 bge-reranker-v2-m3 ✅ 568M，CPU 可跑），取 top-k 句。这是"sentence-level relevance scoring"的直接实现。延迟：N 句 × 单句打分；几百篇文档 × 每篇几十句 = 上万次 forward，**CPU 不可行**，需先用 BM25/向量粗筛到 top-50 文档再做。
- **方案 B：句级 bi-encoder（Sentence-BERT）打分**。用 MiniLM / bge-small 给每句算 embedding，与 query embedding 做余弦，取 top-k。✅ sentence-transformers 官方给出 `all-MiniLM-L6-v2` 速度 **14200 句/秒**（V100 GPU，**官方表未注明硬件**）、384 维、最大 128 token；`all-MiniLM-L12-v2` 7500 句/秒、256 token；`all-mpnet-base-v2` 2800 句/秒、768 维。CPU 速度官方未给，按经验约为 GPU 的 1/10–1/30（**估，未核实**）。
- **方案 C：MaxSim 复用**。如果已经用 ColBERT 编码了文档，MaxSim 的 token 级分数可以直接定位"哪些 token/句子对齐了查询"，天然就是 highlight——这是 ColBERT 在无索引架构下最被低估的价值。
- **方案 D：BM25 句级 + MMR 去冗余**。零模型、微秒级，作为快路径兜底。
- **"extractive QA"（bge/SPLADE）**：SPLADE ✅ 本身是**稀疏词项扩展**模型（见 §6.2），不是 QA 模型；bge 系列是 embedding/reranker，也不是抽取式 QA。真正的抽取式 QA 代表是 **Extractive Reader / Span-selection**（如 SQuAD 风格的 QA 模型），本次未调研到具体模型，**未核实**。

**本节结论**：抽取式摘要适用，因为句级 bi-encoder 打分在 CPU 上可以做到毫秒级/句、无需 LLM，而且 ColBERT MaxSim 分数可以免费复用为 highlight；但要先用粗筛把候选句数压到几百以内。

---

## 6. 无索引全文检索的替代方案

### 6.1 BM25 over live-fetched documents（Tantivy 内存索引）
- **✅ 核实**（Tantivy README）：Rust 写的 Lucene 风格全文检索库；"BM25 scoring (the same as Lucene)"；"Incremental indexing"；"indexing English Wikipedia takes < 3 minutes on my desktop"；多线程索引；官方 benchmark 称 "approximately 2x faster than Lucene"。
- **✅ 核实**（context7 源码文档）：`IndexWriter` 每线程内存预算默认 **15 MB**（`MEMORY_BUDGET_NUM_BYTES_MIN = 15_000_000`）；`add_document` 在队列积压 **10,000** 篇时阻塞；`ReloadPolicy::OnCommitWithDelay` 自动重载"可能需要几十毫秒才生效"——若要 commit 后立即可见需用 `Manual` 策略手动 `reload()`。
- **适用性**：**强烈适用，是"查询时建临时索引"的首选**。几百篇文档用 `RamDirectory` 全内存索引，毫秒级完成。
- **延迟参考**：官方 benchmark 页面（tantivy-search.github.io/bench）本次未抓到具体数字，**几百篇规模的索引+查询延迟未核实**（按 Lucene 经验，百篇级内存索引约 10–100 ms，**估**）。

### 6.2 SPLADE 稀疏表示
- **链接**：Formal et al., SIGIR 2022 "From Distillation to Hard Negative Sampling" https://arxiv.org/abs/2107.05720（**未核实**，Bing 跑偏）
- **核心思想**：用 MLM 预测被 mask 的词项，得到"查询→扩展词项权重"的稀疏向量，天然支持倒排索引；效果超过 BM25，但查询端编码需要一次 BERT forward（**估** 10–50 ms GPU，CPU 100+ ms）。
- **替代**：**bge-m3** ✅（FlagEmbedding 文档）"Multi-Functionality: dense / multi-vector (ColBERT-style) / sparse retrieval"，1024 维、**8192 token** 上下文、100+ 语言——一个模型同时出稠密+稀疏+ColBERT 三路表示，**是"一次编码、三路召回、RRF 融合"的理想选择**。sentence-transformers 官方 benchmark ✅ 标注 bge-m3 为 567M 参数、"GPU only"（指该 benchmark 配置，CPU 推理实际可行但慢）。

### 6.3 ColBERT PLAID 引擎
- 见 §4.2。PLAID 的设计目标是**亿级预建索引**的快速检索，其优势（质心剪枝、预压缩）在"查询时现场编码几百篇"场景下用不上；直接用 bge-m3 的 ColBERT 模式做暴力 MaxSim 更简单。

### 6.4 Incremental indexing：Tantivy / Quickwit
- **Quickwit** ✅（context7 官方文档）："execute complex search and analytics queries directly on cloud storage with sub-second latency"；存算分离（S3 + PostgreSQL metastore + Kafka 摄取）；`commit_timeout_secs: 30` 示例注释原话："Your document will be searchable ~30 seconds after you ingest them"，并指出更短的 commit timeout = 更快可查但 split 更小、merge 开销更大。
- **适用性**：**不适用**于查询时临时索引——Quickwit 是面向日志/PB 级不可变数据的分布式引擎，30 秒级的 commit 延迟与"查询时检索"的秒级要求不匹配；Tantivy 作为库才是正确选择。

### 6.5 Ephemeral index（查询时建临时索引）
- 本次**未找到**以此为名的开源项目；但从 Tantivy 的 `RamDirectory` + 15 MB/线程内存预算可以推断，几百篇文档的临时索引内存占用在几十 MB 量级（**估**）。

**本节结论**：BM25 over live-fetched docs（Tantivy 内存索引）强烈适用，因为几百篇文档的建索引是毫秒级、零模型、可与向量召回并行做 RRF 融合；SPLADE/bge-m3 稀疏作为升级项；Quickwit 这类面向不可变大数据的引擎不适用。

---

## 7. 本地小模型

### 7.1 嵌入模型：MTEB 分数 vs 速度

**✅ 官方数据（sentence-transformers 模型表）**：

| 模型 | 参数 | 维度 | 最大长度 | 速度（句/秒） | 语义检索分 |
|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | 22.7M ✅ | 384 | 128 | **14200** | 48.07 |
| all-MiniLM-L12-v2 | — | 384 | 256 | 7500 | 50.82 |
| all-mpnet-base-v2 | 420MB | 768 | 384 | 2800 | **57.02** |
| bge-base-en-v1.5 | 109M ✅ | 768 | 512 | — | — |
| bge-m3 | 567M ✅ | 1024 | 8192 | — | — |

**✅ 官方数据（FlagEmbedding MTEB 英文 56 任务）**：bge-large-en-v1.5 **64.23**（Retrieval 54.29）；bge-base-en-v1.5 63.55（53.25）；bge-small-en-v1.5 **62.17**（Retrieval 51.68，384 维，512 长度）。

**✅ 官方数据（Qwen3-Embedding 技术报告 Table 3）**：

| 模型 | 参数 | 维度 | 层数 | MTEB Eng v2 (Task) | CMTEB | MTEB Code |
|---|---|---|---|---|---|---|
| multilingual-e5-large-instruct | 0.6B | 1024 | — | 65.53 | — | 65.0 |
| Qwen3-Embedding-0.6B | 0.6B | 1024 | 28 | **70.70** | 66.33 | 75.41 |
| Qwen3-Embedding-4B | 4B | 2560 | 36 | 74.60 | 72.26 | 80.06 |
| Qwen3-Embedding-8B | 8B | 4096 | 36 | 75.22 | 73.83 | 80.68 |
| text-embedding-3-large (OpenAI) | — | 3072 | — | 66.43 | — | 58.95 |
| cohere-embed-multilingual-v3.0 | — | 1024 | — | 66.01 | — | 51.94 |

Qwen3-Embedding 全系支持 **MRL**（可截断维度）和 **instruction-aware**（查询端加任务指令）✅；32K 上下文 ✅。
- **jina-embeddings-v3**、**nomic-embed-text**：本次 Bing 命中的是 jina 官网和一家同名建筑 AI 公司，**分数未核实**。
- **multilingual-e5**：仅拿到 e5-large-instruct 的分数（见上表），e5-base/small **未核实**。

**权衡结论（基于以上 ✅ 数据）**：
- 英文、CPU、追求速度 → `bge-small-en-v1.5`（62.17 MTEB，384 维）或 `all-MiniLM-L6-v2`（最快但 128 token 截断严重、多语言差）。
- 中英混合、质量优先 → `Qwen3-Embedding-0.6B`（70.70，与同参数 e5-large 的 65.53 比高出 5 分，且 MRL 可降到 256 维加速）。
- 一次编码三路召回 → `bge-m3`（稠密+稀疏+ColBERT）。

### 7.2 CPU 上的 query rewrite / intent classification 小模型
- **Qwen3-0.6B / Llama-3.2-1B**：本次**未抓到**任何官方 tokens/s 数据；llama.cpp 官方文档 ✅ 只给了 `llama-bench` 的用法（`-m` 模型、`-p` prompt token 数、`-n` 生成 token 数、`-t` 线程数、`-o json` 输出 avg_ts），**具体 CPU 数字未核实**。README 示例硬件为 Ryzen 7 7800X3D + RTX 4080 ✅，不具 CPU 参考性。
- **可核实的替代**：意图分类用 `all-MiniLM-L6-v2` embedding + 逻辑回归即可（14200 句/秒 GPU ✅），无需生成式模型；Query rewrite 用规则 + 模板可覆盖 80% 场景（**估**）。
- **ONNX 量化收益**：GPTCache README ✅ 展示了 `Onnx()` embedding 后端（即 ONNX 版 MiniLM），但未给速度数字；ONNX/llama.cpp 量化加速比**未核实**。

**本节结论**：本地小模型适用，因为意图分类和句级打分在 CPU 上用 MiniLM/bge-small 级别的 bi-encoder 就能毫秒级完成；但生成式改写（Qwen3-0.6B 等）在 CPU 上的 tokens/s 本次未拿到官方数字，需自测 `llama-bench`。

---

## 8. Agent 搜索评估基准

| 基准 | 衡量什么 | 怎么跑 | 能否做"我们 vs Exa/Tavily/Bing"对比 | 核实状态 |
|---|---|---|---|---|
| **SimpleQA** (OpenAI, 2024) | 短事实型问题的事实准确性（答案 + 正确/错误/未回答三分类） | `openai/simple-evals` 仓库 ✅（README 确认托管参考实现）；2025-07 起不再更新新模型成绩 | **能**：固定 LLM，只换搜索后端，比较 accuracy | 仓库 ✅；论文 arxiv 2411.04368 **未核实** |
| **BrowseComp** (OpenAI, 2025) | 浏览代理在"难以查找"的信息上的端到端能力 | 同在 `simple-evals` ✅ | **能**：换搜索后端 | 仓库 ✅；论文 **未核实** |
| **FRAMES** (Google, 2024) | 事实性 + 检索 + 推理的多跳 QA | 需从 Google HF 数据集拉取（HF 本次不通） | **能**：适合测"多路召回 + 分解" | **未核实** |
| **GAIA** (Meta/HF, 2023) | 通用 AI 助手：多模态 + 工具使用 + 网页浏览；✅ DataLearner 页面称 466 题、公开部分题 + 保留答案排行榜 | HF leaderboard | **部分能**：任务太杂，搜索只是其中一环 | 第三方页 ✅；论文 **未核实** |
| **WebWalkerQA** (Alibaba, 2025) | LLM 在网页遍历（多页导航）中的能力 | HF | **部分能**：偏 Agent 导航，不是纯检索 | **未核实** |
| **Mind2Web** (OSU, 2023) | 网页操作泛化（给定网站+任务，预测操作） | 官方 eval | **不能**：是 GUI agent 基准，不测搜索质量 | **未核实** |
| **SealQA** (2025) | 搜索增强下的推理（搜索结果含冲突/噪声时的表现） | HF | **能**：直接测"搜索质量对推理的影响" | **未核实** |
| **CRAG** (Meta, 2024) | 综合 RAG：多领域 QA + 网页/知识图谱/API 混合检索 | KDD Cup 2024 / HF | **能**：直接可换检索后端 | **未核实** |
| **BEIR** (2021) | 零样本检索（18 个异构数据集，nDCG@10） | `beir` 库 | **不能直接**：测的是"索引内检索"，不是 Web；但可用于**离线评估重排器** | 论文 **未核实** |
| **MTEB Retrieval** | 嵌入模型检索子集 | `mteb` 库 | **不能直接**：同上，用于选嵌入模型 | 分数 ✅（§7.1） |
| **TREC DL Track** | MS MARCO 上的段落/文档排序（nDCG@10） | `pytrec_eval` | **不能直接**：测重排器；RankLLM ✅ 用 DL19 + BM25 top-100 做标准评测 | — |

**推荐对比方案**：主测 **SimpleQA + BrowseComp + SealQA**（固定 GPT/Claude 作 reader，只换搜索后端：我们 / Exa / Tavily / Bing），辅以 **BEIR/MS MARCO DL19 离线评估重排模块**（不联网、可复现、可调参）。

**本节结论**：评估基准部分适用——SimpleQA/BrowseComp/SealQA/CRAG 可以直接做"换后端"对比；BEIR/MTEB/TREC 只能离线评估重排和嵌入模块，不能反映 Web 搜索的端到端质量。

---

## 9. 推荐技术栈

| 环节 | 首选 | 备选 | 延迟估计 | 质量依据 |
|---|---|---|---|---|
| **查询理解** | MiniLM embedding + 逻辑回归做意图分类（5 类）；规则/模板改写 | Qwen3-0.6B（llama.cpp Q4）做改写，仅慢路径 | 分类 <10 ms（**估**）；0.6B 改写 CPU 上 **未核实**，需 `llama-bench` 自测 | 意图分类准确率 **未核实**，需自建 200 条标注集 |
| **QPP 门控** | 查询长度 + 词数 + 意图类型 → 快/慢路径阈值规则 | 训练一个小回归器（需日志） | 微秒 | — |
| **召回（候选来源）** | 外部 API（Exa `auto` / Tavily）+ 直接抓取；多源并行 | 用户自带 API key；Bing | 网络 RTT，**未核实** | — |
| **召回（临时索引）** | **Tantivy `RamDirectory` 内存 BM25**（✅ 15 MB/线程预算） + 向量暴力余弦，RRF(k=60) 融合 | bge-m3 一次编码出 dense+sparse+ColBERT 三路 | 百篇级建索引 10–100 ms（**估**） | Tantivy BM25 = Lucene BM25 ✅ |
| **嵌入** | 中英：**Qwen3-Embedding-0.6B**（MTEB Eng 70.70 ✅，MRL 降维加速）；纯英快路径：**bge-small-en-v1.5**（62.17 ✅，384 维） | bge-m3（三路）；all-MiniLM-L6-v2（最快 ✅14200/s GPU，但 128 token） | 0.6B CPU 延迟 **未核实** | 见 §7.1 表 |
| **重排** | **bge-reranker-v2-m3**（568M ✅，多语言，CPU 可跑）对 RRF top-50 打分 | Qwen3-Reranker-0.6B（✅ 28 层，instruction-aware）；ColBERT MaxSim（顺带出 highlight） | top-50 CPU 百毫秒~秒级（**估**，官方无数字） | — |
| **LLM 重排（仅慢路径）** | RankLLM RankZephyr 7B（✅ vLLM，window 20） | GPT-4o listwise | 秒级 + 需 GPU/API | RankLLM ✅ DL19 标准 |
| **摘要/Highlight** | 句级 bi-encoder（bge-small/MiniLM）打分 top-k 句 + MMR 去冗余；ColBERT 场景复用 MaxSim | 句级 cross-encoder（仅 top-10 文档） | MiniLM GPU ✅14200 句/s；CPU **估** 1/10–1/30 | — |
| **缓存** | 自建三级：exact dict → **GPTCache**（sqlite+faiss+onnx，threshold 0.8 ✅，LRU ✅）→ 回源 | Redis 分布式（GPTCache ✅ 支持） | 命中：<10 ms（**估**）；命中率 **必须自测** | GPTCache 10x/100x 为营销数字 ✅ 无条件 |
| **评估** | SimpleQA + BrowseComp（`simple-evals` ✅）+ SealQA；离线：MS MARCO DL19 + BEIR | CRAG、FRAMES | — | — |

### 架构要点（给设计的 5 条建议）
1. **快路径默认**：意图分类 → exact cache → Tantivy BM25 + 小向量 → RRF → 句级 highlight。全程无 LLM、无 GPU，目标 1 秒内（**估**，需实测）。
2. **慢路径门控**：QPP 判难 → Query2doc/HyDE 改写 → 多查询 → 多源召回 → cross-encoder → LLM listwise。
3. **ColBERT 的正确用法**：不是做检索加速，而是**复用 MaxSim 分数做 token 级 highlight**——这是无 LLM 做 highlight 的高质量路径。
4. **缓存要自建多级**：GPTCache 不内置 exact→semantic 串联，且 eviction 只按条数（README ✅ 自认可能 OOM）。
5. **评测先离线再在线**：先用 DL19/BEIR 把重排器调到可复现的最优，再上 SimpleQA/BrowseComp 做换后端对比。

---

## 附录 A：本次未核实清单（需网络恢复后补查）
- 论文原文：HyDE (2212.10496)、Least-to-Most (2205.10625)、Step-Back (2310.06117)、RRR (2305.14283)、RankGPT (2304.09542)、PLAID (2205.09707)、SPLADE (2107.05720)、FreshLLMs、RealTimeQA、LiveRAG、SimpleQA、FRAMES、BrowseComp、GAIA、WebWalkerQA、Mind2Web、SealQA、CRAG、BEIR、MTEB、GPTCache 论文、QPP。
- 模型分数：jina-embeddings-v3、nina-embed-text、multilingual-e5 base/small、jina-reranker-v2 参数与延迟、Cohere rerank。
- 延迟数字：所有 CPU 推理 tokens/s（Qwen3-0.6B / Llama-3.2-1B / MiniLM CPU）、cross-encoder CPU 延迟、Tantivy 百篇级索引延迟、Exa highlights 实现方式。
- 命中率：GPTCache 公开命中率（README 只给营销数字）。

## 附录 B：本次实际使用的抓取通道
- `context7`：GPTCache、FlagEmbedding、Tantivy、Quickwit、sentence-transformers、Qwen3-Embedding、RankLLM、llama.cpp（均返回官方文档/源码片段带链接）。
- `github` MCP：stanford-futuredata/ColBERT、castorini/rank_llm、zilliztech/GPTCache、quickwit-oss/tantivy、exa-labs/exa-js、openai/simple-evals 的 README 原文。
- `bing-search`：Query2doc、ColBERTv2、MiniLM、Tantivy、Exa/Tavily 官网摘要（其余查询因 Bing RSS 首词匹配机制跑偏）。
