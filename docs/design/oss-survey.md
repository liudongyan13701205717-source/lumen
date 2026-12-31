# 开源 Agent 搜索引擎架构调研报告

> 调研日期：2026-12-31（stars / 许可证 / 最近推送均为当日 GitHub API 实测值）
> 读源码方式：GitHub MCP `get_file_contents`（经 `execute`）；`raw.githubusercontent.com` 当日直连超时，未用。
> 标注「未核实」= 未实际读到源码/文档确认。注意：两个项目已改名/迁移——**Perplexica → ItzCrazyKns/Vane**，**mendableai/firecrawl → firecrawl/firecrawl**，**GPTCache → zilliztech/GPTCache**。

---

## 0. 总览表

| 项目 | 定位 | 语言/栈 | 许可证 | Stars | 最近推送 |
|---|---|---|---|---|---|
| SearXNG | 自托管元搜索引擎，聚合 200+ 上游 | Python, Flask, curl_cffi, Valkey/SQLite | AGPL-3.0 | 41,008 | 2026-12-29 |
| Vane (ex-Perplexica) | AI 答题引擎：分类→研究→写作 | TS, Next.js, Playwright, Drizzle | MIT | 38,733 | 2026-12-01 |
| Morphic | AI 搜索 + 生成式 UI | TS, Next.js, Vercel AI SDK | Apache-2.0 | 9,453 | 2026-12-31 |
| GPT Researcher | 多轮规划-检索-重排深度研究 | Python, LangChain | Apache-2.0 | 31,424 | 2026-12-27 |
| Crawl4AI | 面向 LLM 的抓取/正文抽取 | Python, Playwright, lxml | Apache-2.0 | 89,624 | 2026-12-25 |
| Firecrawl | 抓取+搜索 API 服务 | TS, Node, BullMQ, Redis/PG | AGPL-3.0（SDK MIT） | 226,923 | 2026-12-31 |
| Jina Reader | URL→Markdown (r.jina.ai) + s.jina.ai 搜索 | TS, Node, Puppeteer | Apache-2.0 | 12,367 | 2026-12-30 |
| Open-WebSearch | 无 key 的 MCP/CLI/守护进程搜索 | TS, axios+cheerio, Playwright | Apache-2.0 | 1,963 | 2026-11-14 |
| GPTCache | LLM 语义缓存 | Python, Milvus/Faiss/Redis | MIT | 8,244 | 2026-12-18 |
| MindSearch | 把查询建模为图的多 agent 搜索 | Python, Lagent | Apache-2.0 | 6,941 | 2025-07-04 |
| Search-R1 | 推理-检索交错 LLM 的 RL 训练框架 | Python, veRL | Apache-2.0 | 5,642 | 2025-11-13 |
| WebThinker | 大推理模型深度研究 agent | Python | MIT | 1,474 | 2025-12-08 |

---

## 1. 分项目架构与实现

### 1.1 SearXNG（searxng/searxng）

**定位**：自托管元搜索引擎，不跟踪用户，聚合多个上游引擎结果。

**数据流**（已读 `searx/search/__init__.py`、`searx/results.py`、`searx/search/processors/online.py`、`searx/network/network.py`、`searx/network/client.py`）：

```
HTTP 请求 → webapp.py → SearchQuery(models.py) → SearchWithPlugins.search()
  → _get_requests(): 遍历 engineref_list，跳过 suspended 引擎，按引擎能力过滤(time_range/paging)
     并计算 actual_timeout = min(所有选中引擎 timeout 最大值, 用户 timeout_limit, max_request_timeout)
  → search_multiple_requests(): 每个引擎开一个 threading.Thread(target=processor.search)
     主线程遍历 threading.enumerate() 按 search_id 找到线程并 join(remaining_time)
     超时未结束 → th._timeout=True + add_unresponsive_engine('timeout')
  → ResultContainer.extend() 收结果 (RLock 保护) → close() 打分 → get_ordered_results() 分组排序
  → 插件 post_search → 渲染 HTML/JSON
```

**关键实现细节**：

- **并发模型**：**每引擎一个 OS 线程**，不是 asyncio gather。底层 HTTP 走 `curl_cffi.AsyncSession`，由一个后台守护线程 `asyncio_loop` 承载事件循环（`client.py:init()`），工作线程通过 `asyncio.run_coroutine_threadsafe` 提交。默认 `impersonate="chrome"` 做 TLS 指纹伪装。
- **超时**：双重超时。引擎线程级 join 超时（上面）；HTTP 级通过 `searx.network.set_timeout_for_thread(timeout_limit, start_time)` 把剩余预算传给每个请求。超时线程不会被杀，只是结果被 `_closed` 容器丢弃（`extend()` 开头 `if self._closed: return`）。
- **失败处理与熔断**（`processors/abstract.py`）：`SuspendedStatus` 按网络对象（`id(network)`）共享；CAPTCHA/429/AccessDenied 异常触发 `suspend()`，时长来自 `settings.yml: search.suspended_times`（SearxEngineCaptcha 3600s、cf_SearxEngineCaptcha 1296000s、recaptcha 604800s）；成功一次则 `resume()` 清零连续错误计数。`ban_time_on_fail: 5` / `max_ban_time_on_fail: 120` 用于普通错误。
- **重试**（`network.py:call_client`）：`retries` 默认 0；服务器断连（CurlConnectionError）时**不消耗重试次数**换新 client 重试一次；`retry_on_http_error` 可配 bool/int/list 指定哪些状态码可重试。
- **去重与打分**（`results.py`）：**不是 RRF，是自定义加权倒数排名**。
  - 去重 key = `hash(result)`（基于 URL 等，`MainResult.__hash__`）；同 key 合并到 `main_results_map[hash]`，`positions` 列表追加，`engines` 集合并集。
  - `calculate_score(result, priority)`：`weight = Π(engine.weight)`；`score += weight / position`（priority=normal）或 `+= weight`（high），low 直接跳过。即**多引擎命中叠加、排名靠前加分**。
  - `get_ordered_results()` 第二遍：按 `category:template:has_img` 分组，`max_count=8`、`max_distance=20`，让同类结果靠近但不超过 20 位距离——避免图片结果全堆在一起。
  - 合并规则 `merge_two_main_results`：取更长 content/title、https 优先、`defaults_from` 补缺失字段。
- **缓存**：Valkey/Redis **不缓存搜索结果**。用途：(1) `limiter.py` + `botdetection/` 的 IP 限流/机器人检测需要 Valkey；(2) `favicons/cache.py` 用 SQLite（需 sqlite ≥ 3.35，否则降为 `FaviconCacheNull`）；(3) `searx/cache.py:ExpireCache` 通用 SQLite 过期缓存（`MAXHOLD_TIME` 7 天、`MAINTENANCE_PERIOD` 1h、用 `secret_key` 做 HMAC 键）。`valkeylib.py` 有 Lua 脚本 `PURGE_BY_PREFIX`（用 EXPIRE 0 代替 DEL 避免阻塞）。
- **限流**：`limiter.py` 对**入站**请求做 bot detection（header 探针、IP 黑白名单、动态速率）。
- **engine 配置格式**（`settings.yml`）：`name` / `engine`（模块名）/ `shortcut` / `disabled` / `inactive` / `timeout` / `weight` / `categories` / `about`（website、wikidata_id、use_official_api、results: HTML/JSON）。同一模块可注册多个实例（`duckduckgo` / `duckduckgo web` / `duckduckgo images` 用 `ddg_category` 区分）。`xpath` 引擎允许纯 YAML 定义（`search_url`、`url_xpath`、`title_xpath`、`content_xpath`）。
- **preferences.py**：用户偏好（引擎开关、分类、语言、safesearch）压缩后存 cookie（`COOKIE_MAX_AGE` 5 年），`locked` 字段允许实例管理员锁死某项。

**缺陷**：线程模型在大规模引擎并发下开销高；无结果缓存导致每次都打上游；AGPL 对二次开发商用有传染性；JSON 格式输出默认关闭（`formats: [html]`），接入方需手动开启。

### 1.2 Vane / Perplexica（ItzCrazyKns/Vane）

**定位**：AI 答题引擎，用 SearXNG 召回 + 本地/远程 embedding 重排 + LLM 抽取事实。

**数据流**（已读 `src/lib/agents/search/index.ts`、`classifier.ts`、`researcher/index.ts`、`researcher/actions/*`、`src/lib/searxng.ts`、`src/lib/scraper.ts`）：

```
SearchAgent.searchAsync()
  → classify(): LLM generateObject(zod schema) 输出 {skipSearch, personalSearch, academicSearch,
    discussionSearch, showWeather/Stock/CalculationWidget, standaloneFollowUp}
  → 并行: WidgetExecutor.executeAll() ‖ Researcher.research() (skipSearch 时跳过)
  → Researcher: for i < maxIteration(speed=2 / balanced=6 / quality=25)
       LLM streamText(tools=availableActions) → 收集 toolCalls → ActionRegistry.executeAll(Promise.all)
       工具结果 push 回 agentMessageHistory → 直到调用 'done' 或无 tool call
  → URL 去重 (Map by url，重复则拼接 content) → emit source block
  → writer prompt: <search_results><result index=N title=...>...</result></search_results> + widgets
  → llm.streamText 逐 chunk emitBlock / updateBlock(JSON Patch op:'replace') → 存 DB
```

**关键实现细节**：

- **"focused agents" 已重构**：旧版按 academic/reddit/youtube/wikipedia 各写一个 agent；新版改为**分类器 + 动作注册表**——`ResearchAction.enabled(config)` 按 `classification` + `sources` + `mode` 决定哪些工具暴露给 LLM（`webSearch.ts` 的 `enabled: config.sources.includes('web') && !skipSearch`），`getToolDescription/getDescription(config)` 按模式返回不同提示词。`ActionRegistry`（`registry.ts`）是 `Map<name, ResearchAction>`。
- **召回**（`searxng.ts`）：`GET {searxngURL}/search?format=json`，10s `AbortController` 超时；`academicSearch.ts`/`socialSearch.ts` 通过 `categories`/`engines` 参数切 SearXNG 源。
- **重排**（`actions/search/baseSearch.ts: executeSearch`）：
  - speed/balanced：对每条结果 `content||title` 做 embedding，`computeSimilarity`（余弦）> **0.5** 过滤；多 query 用 `Promise.all`；按相似度降序；再用**结果间 embedding 相似度 > 0.75 去重**（O(n²) 两两比较）；取前 20。
  - quality：LLM "picker" 从结果里选 ≤3 条（`picked_indices`），再抓取正文 → `splitText(4000, 500)` 分块 → 每块 LLM `extractor` 抽 `extracted_facts`（电报体要点，要求数字原样保留）。
  - embedding 失败时降级：所有结果 similarity=1 全部保留。
- **抓取**（`scraper.ts`）：单例 Playwright `chromium-headless-shell`，`async-mutex` 保护启动；`IDLE_KILL_TIMEOUT=30s` 无用户后自动关浏览器；`NAVIGATION_TIMEOUT=20s`；`navigator.webdriver` 置 undefined；JSDOM + `@mozilla/readability` 抽正文。
- **模式预算**：`maxIteration` speed=2 / balanced=6 / quality=25；`web_search` 每次最多 3 个 query；`scrape_url` 每次最多 3 个 URL。
- `utils/jaccardSim.ts` 存在但主流程未见调用（**未核实**是否用于历史消息去重）。

**缺陷**：embedding 对每条结果单独请求（无批量接口时延迟高）；O(n²) 去重在结果多时慢；无跨会话缓存；文档/架构变更快（仓库已改名 Vane）。

### 1.3 Morphic（miurla/morphic）

**定位**：AI 搜索 + 生成式 UI（React 组件流式渲染）。

**数据流**（已读 `lib/agents/researcher.ts`、`lib/tools/search.ts`、`lib/tools/search/providers/*`、`lib/tools/fetch.ts`、`lib/rate-limit/adaptive-limit.ts`）：

```
createResearcher(model, searchMode) → ToolLoopAgent(Vercel AI SDK)
  tools = {search, fetch, askQuestion, todoWrite, editDraft}
  quick: maxSteps=20, tools=[search,fetch,editDraft], search 强制 type='optimized'
  adaptive: maxSteps=50, 加 todoWrite
  prepareStep: 若步数将尽 或 输入 token 距上限 < 4096 → toolChoice:'none' (保留工具定义以维持 prompt cache)
  stopWhen: isStepCount(maxSteps)
```

**关键实现细节**：

- **Provider 抽象**（`providers/index.ts`）：`SearchProvider` 基类 + tavily/exa/searxng/firecrawl/brave 五实现，`SEARCH_API` 环境变量选择，默认 tavily。`getGeneralSearchProviderType()` 允许 "general" 类型走专用 provider，**失败且错误可恢复（`classifyRecoverableSearchError`：HTTP/transport）时回退到 optimized provider**，并在结果里带 `fallback: {from,to,reason}`。
- **SearXNG provider**（`providers/searxng.ts`）：`categories=general,images`；`searchDepth='advanced'` → `engines=google,bing,duckduckgo,wikipedia`、不限 time_range；`basic` → `engines=google,bing`、`time_range=year`。`addSiteOperators` 把 include/exclude 域名转 `site:`/`-site:`，再 `filterByDomain` 二次过滤（"不是所有引擎都遵守 site:"）。
- **流式**：`execute` 是 `async *execute()` 生成器，先 `yield {state:'searching', query}` 再 `yield {state:'complete', ...results}`；UI 用 `UIToolInvocation` 订阅。
- **模型侧瘦身**（`toModelOutput`）：白名单 `['url','title','content','label']`，每条 content 截断到 **600 字符**（不丢结果），删 `citationMap/state/provider/fallback/toolCallId`。
- **引用标签**：`CitationLabelAllocator.reserve(n)` 同步预留编号块，避免同一步并行搜索拿到重叠标签。
- **Prompt cache 友好**：系统提示只放日期不放时间戳；OpenAI 用 `promptCacheKey: chatId`，Anthropic 用 `cacheControl: ephemeral`；`prepareStep` 关工具时用 `toolChoice:'none'` 而非删工具定义。
- **fetch 工具**（`fetch.ts`）：10s 超时，只接受 html/xhtml/text/json，`htmlToText` 后截断 50000 字符；`safeFetch` 做 SSRF 防护（`assertPublicUrl`/`assertResolvedPublicUrl`）；另有 Jina Reader 路径（`r.jina.ai/`）。
- **限流**（`adaptive-limit.ts`）：Upstash Redis `INCR rl:adaptive:{userId}:{date}`，默认 30 次/天，3s 超时则放行（fail-open）；非云部署或无 Redis 时不强制。

**缺陷**：默认 provider 是付费 Tavily；自托管需 SearXNG 实例；无语义缓存。

### 1.4 GPT Researcher（assafelovic/gpt-researcher）

**定位**：自主深度研究 agent，输出带引用报告。

**数据流**（已读 `agent.py`、`skills/researcher.py`、`skills/deep_research.py`、`actions/retriever.py`、`actions/query_processing.py`、`retrievers/base.py`、`context/select.py`、`context/jev_filter.py`、`utils/research_cache.py`、`config/variables/default.py`）：

```
GPTResearcher.conduct_research()
  → (DeepResearch 类型 → deep_researcher.run(breadth=3, depth=2, concurrency=4))
  → choose_agent() 选角色 → research_conductor.conduct_research()
  → _get_context_by_web_search: generate_sub_queries(strategic LLM, max_iterations=3)
  → 对每个子查询 _process_sub_query (asyncio.gather, 并发受 DEEP_RESEARCH_CONCURRENCY/信号量约束):
       _search_relevant_source_urls: 遍历 retrievers → cached_retriever_search → 按 requires_scraping 判断
       _get_new_urls: 过滤 visited_urls (跨子查询/父子上文共享)
       scraper_manager.browse_urls(new_urls) (MAX_SCRAPER_WORKERS=15, SCRAPER_RATE_LIMIT_DELAY)
       vector_store.load(scraped) (chunk 1000/overlap 200)
       _get_context_by_vectorstore → select_context (BM25/Jev/embeddings/none)
  → write_report (分段：draft titles → write_next_section → conclusion → 引用校验)
```

**关键实现细节**：

- **Retriever 抽象**（`retrievers/base.py`）：`BaseRetriever.search(max_results) -> List[Dict]`；两个声明式属性 **`requires_scraping`**（True=只给 URL 需抓取；False=已含 `raw_content`）和 **`cacheable`**。历史上用 `len(raw_content) > 100` 猜测，导致长 snippet 被误判（issue #1846/#1892），故改为显式声明。`actions/retriever.py` 用 `match/case` 内置 21 个 retriever + `entry_points(group="gpt_researcher.retrievers")` 插件加载。
- **多 retriever**：`get_retrievers(headers, cfg)` 支持逗号分隔 `retrievers=tavily,exa`，结果顺序拼接而非融合排序。
- **上下文过滤**（`context/select.py`）：`CONTEXT_FILTER = auto|jev|keyword|embeddings|none`；auto = 有 `TYPESAFE_API_KEY` 用 Jev 否则 BM25。**BM25 用相对阈值**：chunk 分数 ≥ 最佳 chunk × 0.5 且 ≤ 25 条（注释说"plain top-10 BM25 输给 embeddings，加相对阈值后赢"）。`jev_filter.py` 用 TypeSafe Jev API 按 4 级有用度打分，`asyncio.Semaphore(64)` 按 event loop 共享（`WeakKeyDictionary`）。任何模式失败都降级到 keyword。
- **磁盘缓存**（`utils/research_cache.py`）：默认关闭，`RESEARCH_CACHE_DIR` 开启。只缓存成功结果（空搜索/失败抓取不缓存）；JSON 非 pickle；文件名 SHA-256；原子写（temp + `os.replace`）；**key 包含 retriever 实例全部 `__dict__` 的指纹**（`_describe` 递归 4 层，避免 `repr` 里的内存地址），换 API key/region 自动 miss；TTL 86400s，上限 500MB，单条 ≤10MB。
- **三档 LLM**：`FAST_LLM`（摘要/子查询）、`SMART_LLM`（写报告）、`STRATEGIC_LLM`（规划，推理模型，`REASONING_EFFORT=medium`）。`SIMILARITY_THRESHOLD=0.42`（embeddings 模式）。
- **预算**：`MAX_RESEARCH_COST` 美元上限，`is_budget_exceeded()` 在每个子查询前检查。
- **Deep research**（`deep_research.py`）：`_load_repaired_json` 用 `json_repair` + 多个正则兜底解析 LLM 输出；`_unique_search_queries` 按 query 去重；`MAX_CONTEXT_WORDS=25000`。

**缺陷**：多 retriever 无融合排序；默认配置高度绑定 OpenAI；深度研究报告长但 token 成本高；MCP 与直连 Tavily 需手工去重（代码里有特判）。

### 1.5 Crawl4AI（unclecode/crawl4ai）

**定位**：把网页转成 LLM-ready Markdown 的开源爬虫，核心是**按 query 过滤正文**。

**数据流**（已读 `markdown_generation_strategy.py`、`content_filter_strategy.py`、`async_dispatcher.py`）：

```
AsyncWebCrawler.arun(url, config)
  → BrowserManager (Playwright, 页面池, 信号量 max_session_permit)
  → ContentScrapingStrategy → cleaned_html (prune nav/footer/script…)
  → DefaultMarkdownGenerator.generate_markdown(cleaned_html)
       raw_markdown = CustomHTML2Text.handle(html)
       fit_html = content_filter.filter_content(html)  ← BM25 / Pruning / LLM
       fit_markdown = html2text(fit_html)
       convert_links_to_citations: [text](url) → text⟨N⟩ + "## References" 列表
  → MarkdownGenerationResult{raw_markdown, fit_markdown, fit_html, references_markdown, media}
```

**关键实现细节**：

- **BM25ContentFilter**（`content_filter_strategy.py`）：流程 = `extract_page_query`（优先 user_query，否则 title + h1 + meta keywords/description + 首个 >150 字符段落）→ `extract_text_chunks(body)` 按 DOM 顺序切块（内联标签不打断）→ `_tokenize_bm25_text`（CJK 单独处理，非 CJK 用 PyStemmer 词干化）→ `BM25Okapi.get_scores` → **按标签权重相乘**（h1×5、h2/h3/title×4、strong/blockquote/code×2、b/em/pre/th×1.5）→ 阈值 `bm25_threshold=1.0` 过滤 → 按原文顺序排序 → 按文本去重 → 保留原 DOM 片段。
- **PruningContentFilter**：无 query 时的替代，用文本密度/链接密度打分，`threshold=0.48` 固定或动态；已有 lxml 版（`content_filter_strategy_lxml.py`，注释称快 ~10×，BeautifulSoup 版标记 deprecated）。
- **LLMContentFilter**：调用 LLM 评分，带 `_get_cache_key` 缓存。
- **引用转换**（`convert_links_to_citations`）：预编译正则 `LINK_PATTERN`，`url_cache` 缓存 `fast_urljoin` 结果，同 URL 复用编号；输出 `⟨N⟩` 角括号形式避免与 Markdown 冲突。
- **并发**（`async_dispatcher.py`）：
  - `RateLimiter`：**按域名** `DomainState`，基础随机延迟 (1.0, 3.0)s，429/503 指数退避 ×2 ± 25% 抖动，上限 60s，超 `max_retries=3` 放弃。
  - `SemaphoreDispatcher`：`asyncio.Semaphore(semaphore_count=5)` + `max_session_permit=20`。
  - `MemoryAdaptiveDispatcher`：后台任务每 1s 读内存占用，≥90% 进压力模式、≥95% 临界、≤85% 恢复，持续高压 600s 抛 MemoryError；`asyncio.PriorityQueue`，等待超 `fairness_timeout=600s` 的 URL 提权，重试次数多的降权。
- **`fit_markdown` 的意义**：`raw_markdown` 全文给用户看，`fit_markdown` 按 query 裁剪后喂 LLM，两者共用同一套引用编号。

**缺陷**：Playwright 依赖重、内存占用高（所以才有 MemoryAdaptiveDispatcher）；BM25 是词袋模型，对同义改写无能为力；lxml 版与 BS4 版并存造成选择困惑。

### 1.6 Firecrawl（firecrawl/firecrawl）

**定位**：把网站变成 LLM 可用数据的抓取+搜索 API 服务（云/本地/自托管三形态）。

**数据流**（已读 `apps/api/src/scraper/scrapeURL/index.ts`、`scrapeURL/engines/index.ts`、`search/providers.ts`、`search/searxng.ts`、`search/execute.ts`、`service/search-providers.ts`、`lib/concurrency-limit.ts`、README）：

```
POST /v2/scrape → scrapeURLLoop(meta)
  → buildFallbackList(meta) → 引擎优先级列表 [fire-engine(playwright,stealth) → fetch → pdf/document …]
  → while remainingEngines: 启动下一个引擎，等待 getEngineMaxReasonableTime(engine)+SCRAPEURL_ENGINE_WATERFALL_DELAY_MS
       若上一引擎成功则 abort 其余 ("snipe")；失败/超时继续降级
  → transformers (html→markdown, jsonExtract, screenshot…) → Document

POST /v2/search → execute.ts
  → search-providers 注册表 (priority: searxng=50, duckduckgo=0) → 逐 provider 调用
  → operators.ts: 对 SearXNG 不支持的 inurl:/intitle: 等算子做结果级强制过滤
  → scrape.ts: scrapeSearchResults 对命中页面抓取正文 → mergeScrapedContent
```

**关键实现细节**：

- **引擎瀑布**（`scrapeURLLoop`）：每个引擎有 `maxReasonableTime(meta)`，超时后**并行**启动下一个引擎而非串行等待，首个成功即 `snipeAbort` 取消其他——这是"延迟"和"成功率"的折中。
- **搜索**：**不自己做元搜索聚合**，自托管只有 SearXNG（需配 `SEARXNG_ENDPOINT`）和 DuckDuckGo 两个 provider，按 `priority` 顺序尝试，不是并行融合；云版的 Google/Bing 等未在开源分支（**未核实**）。
- **SearXNG 适配**（`searxng.ts`）：每页 20 条，按 `num_results` 算 `pagesToFetch` 串行翻页，空页即停。
- **并发限流**（`concurrency-limit.ts`）：按 team 的 Redis key `concurrency-limit-queue:{team_id}`，`MAX_BACKLOG_TIMEOUT_MS` 排队超时，任务进 BullMQ（`services/queue-jobs.ts`），`redlock.ts` 做分布式锁。
- **自托管要求**（README）：Docker Compose 起 **Redis + PostgreSQL + 浏览器服务（playwright）**；`SELF_HOST.md` 当次未读到（路径返回不存在，**未核实**细节）；有 Kubernetes manifests 和 Helm chart； Alexandria 索引库仅云版。
- 许可：主体 AGPL-3.0，SDK 和部分 UI 为 MIT；默认遵守 robots.txt（`shouldCheckRobots.ts`）。

**缺陷**：自托管组件多（3 个服务 + 浏览器）；搜索能力自托管版很弱；AGPL；主仓库描述已转向"agent 基础设施"，开源部分与云版功能差距在扩大。

### 1.7 Jina Reader / Search（jina-ai/reader）

**定位**：`r.jina.ai/<url>` 把 URL 转 LLM 友好 Markdown；`s.jina.ai/<query>` 搜索并抓取结果页。

**数据流**（已读 `architecture.md`、`src/api/searcher.ts`、`src/services/serp/*`、`src/services/serper-search.ts`）：

```
s.jina.ai 请求 → SearcherHost.search(q, engine, fallback)
  → iterProviders(preference) 生成器给出 provider 顺序:
       default: serperGoogle(若有 SERPER_SEARCH_API_KEY) → googleSERP(自建 puppeteer 解析) → bingSERP → commonGoogleSerp
       preference=bing: serperBing → bingSERP
       preference=google: googleSERP → serperGoogle → commonGoogleSerp
  → cachedSearch(): 查本地索引缓存 (SaaS 用 MongoDB，开源分支 Stage 0 无持久化)
  → readerLocalSearch(): 在已抓取页面索引里本地检索，与 provider 竞速 (raceAsyncGenerators + delayGenerator)
  → 结果页逐个走 r.jina.ai 流程抓取正文 (crawlOpts.eligibleForPageIndex = true)
```

**关键实现细节**：

- **搜索聚合方式**：**顺序 fallback 而非并行**。`doSearch` 对每个 provider `maxTries=3`，失败换下一个；可用 `fallback=true` 在无结果时回退本地索引。**不用 Brave/SearXNG**；主依赖是 **Serper API**（Google/Bing 付费代理），没有 key 时用自建 puppeteer 解析 Google/Bing SERP 页面（`serp/google.ts` 25KB、`serp/bing.ts` 10KB，`serp/puppeteer.ts` 24KB 做反检测）。
- **计费**：`searchEngine==='bing'` 时 `chargeAmountScaler=3`，非 web variant ×5。
- **抓取引擎**（`architecture.md`）：Browser（puppeteer Chrome）/ CURL（`curl-impersonate` + 模拟 cookie 层）/ CF-Browser-Rendering / Auto（按内容特征组合）。
- **HTML→Markdown**：Readability 清洗 → 自研规则引擎（turndown 风格，`markify.ts` 27KB）；ReaderLM-v2 小模型为实验选项；HTML 节点/深度过大时降级为纯文本。
- **滥用防护**（SaaS）：同 URL 匿名流量过大临时封该站；请求节流；可疑地址过滤。
- **多线程 Node**（`threaded.ts`），`AsyncLocalContext` 传递请求上下文。

**缺陷**：开源分支是"Stage 0"——无缓存、无限流、无持久化，生产级能力在闭源分支；搜索依赖付费 Serper；自建 SERP 解析是逆向方案，与 Open-WebSearch 同类风险。

### 1.8 Open-WebSearch（Aas-ee/open-webSearch）

**定位**：无 API key 的多引擎搜索 MCP server / CLI / 本地守护进程，面向中文用户。

**数据流**（已读 `src/core/search/searchService.ts`、`searchEngines.ts`、`src/engines/bing/bing.ts`、`baidu.ts`、README）：

```
MCP tool / CLI / HTTP POST /search → createSearchService(engineMap).execute()
  → resolveRequestedEngines (白名单过滤) → distributeLimit(limit, n) 均分配额
  → engines.map(Promise.all 并发) → 每引擎 executor(query, engineLimit, {searchMode})
  → 失败的记入 partialFailures 不影响其他 → 合并 results
```

**关键实现细节**：

- **"免费"的实现 = 逆向 HTML 页面**：
  - Bing（`engines/bing/bing.ts` 31KB）：`https://cn.bing.com/search`，axios + cheerio 解析 `#b_results .b_algo`；带 `BOT_DETECTION_KEYWORDS`（captcha/验证码/请验证…）检测；**检测到反爬时可切 Playwright 真浏览器**（`acquirePooledPlaywrightPage`、`retryOnBrowserCrash`、页面池），`searchMode` 控制 http/auto/force-browser；允许 1 次区域重定向（cn.bing.com ↔ www.bing.com）。
  - 百度（`engines/baidu/baidu.ts`）：`https://www.baidu.com/s` + 固定 `tn=88093251_62_hao_pg`（注释称"长期固定的客户端 id，不是会过期的会话 token"），用这个 tn 避开 wappass 验证码 302；`isBaiduChallengeRedirect`/`isBaiduChallengePage` 识别被拦后抛错。
  - 其他：sogou、duckduckgo、brave、startpage、exa、csdn、juejin、linuxdo（已暂时下线）、hackernews、keenable。
- **稳定性**：代码里有大量反爬识别与浏览器降级逻辑，说明纯 HTTP 路径经常失效；README 有代理赞助商，推荐配 `USE_PROXY=true PROXY_URL=...` 走住宅代理。
- **条款风险**：(1) 百度/搜狗/Bing 用户协议禁止自动化抓取，`tn` 参数属于绕过验证的手段；(2) 这类项目寿命取决于上游封堵节奏——同类项目 **Whoogle 已于 2026-07-24 宣布停止维护**（README 原文：Google 从 2025 年起逐步关闭无 JS 查询、封掉所有可用 UA、CSE BYOK 回退也不再可行），仓库已 archived；(3) 对 agent 产品而言，用逆向源做默认召回层等于把可用性押在上游风控上。

**缺陷**：无融合排序（各引擎配额均分，结果简单拼接）；中文站点特化；长期可用性不可控。

### 1.9 GPTCache（zilliztech/GPTCache）

**定位**：LLM 语义缓存库——用 embedding 近似匹配替代精确 key 匹配。

**架构**（已读 `gptcache/core.py`、`adapter/adapter.py`、`similarity_evaluation/distance.py`、`manager/factory.py`、`manager/eviction_manager.py`、`manager/data_manager.py`）：

```
Cache.init(cache_enable_func, pre_embedding_func, embedding_func, data_manager,
           similarity_evaluation, post_process_messages_func, config, next_cache)
请求 → cache_enable_func? → pre_embedding_func(取最后一条消息) → embedding_func
     → data_manager.search(embedding, top_k=5) → 取距离最小的
     → similarity_evaluation.evaluation(src, cache) → 分数 ≥ rank_threshold 命中
     → post_process(temperature_softmax 选一条) ; 未命中 → 调 LLM → 保存 (问题,答案,embedding,session)
```

**关键实现细节**：

- **相似度评估**（`similarity_evaluation/`）：`SearchDistanceEvaluation(max_distance=4.0, positive=False)`——把 ANN 返回的距离截断到 [0, 4]，分数 = 4 − distance；`ExactMatchEvaluation`；可选 `onnx`/`np`（本地模型余弦）、`sbert_crossencoder`、`cohere_rerank`、`kreciprocal`、`time`（时间衰减）、`sequence_match`。阈值由 `config.similarity_threshold` × `evaluation.range()` 换算成 `rank_threshold`，adapter 还会按 `cache_factor`（温度≥2 不缓存）调整。
- **分层存储**（`manager/factory.py`）：scalar（sqlite / duckdb / postgresql / redis / mongodb）× vector（faiss / hnswlib / milvus / chromadb / qdrant / pgvector / docarray / elasticsearch…）× eviction（memory / redis / no_op）自由组合，`manager_factory("sqlite,faiss", data_dir=..., vector_params={dimension})`。redis scalar + redis eviction 时自动用 no_op 避免重复淘汰。
- **淘汰**（`eviction_manager.py`）：软删除——`mark_deleted` 打标；`check_evict()` 在"标记数 > 5000 或占比 > 10%"时触发 `delete()`；每删 5 次 `rebuild()` 一次向量索引（FAISS 删除代价高）。
- **多级缓存**：`next_cache` 链式指向下一级。
- **会话**：`add_session/list_sessions/delete_session`，`session_ids` 随条目存储。
- **报告**：`Report` 命中率、`report_cache()` 记录相似度与耗时。

**缺陷**：ANN 阈值是距离而非概率，不同 embedding 模型需重调 `max_distance`；向量删除需重建索引；项目活跃度一般（最近推送 2026-12-18，但主体代码成熟期在 2023）。

### 1.10 MindSearch（InternLM/MindSearch）

**定位**：把复杂查询建模为**有向图**，由 planner 逐步扩展节点，每个节点一个 searcher agent 并行搜索（论文 arXiv 2407.20183）。

**架构**（已读 `mindsearch/agent/graph.py`、`mindsearch_agent.py`、README）：

```
MindSearchAgent(planner LLM, max_turn=10, finish_condition='add_response_node' in content)
  每轮: planner 输出代码 → ExecutionAction.extract_code → 调用 WebSearchGraph 方法:
     add_root_node(question) / add_node(name, sub_question) / add_edge(a, b) / add_response_node()
  WebSearchGraph.add_node(): 找父节点，聚合父节点 memory 作为 history，
     提交 SearcherAgent 子任务到 ThreadPoolExecutor(max_workers=10)
  SearcherAgent.forward(question, topic, history): Lagent StreamingAgent + 搜索工具
     (DuckDuckGo / Bing / Brave / Google Serper / Tencent，可切换)
  全部节点完成 → add_response_node 汇总 → _generate_references_from_graph 重编号 [[n]] 引用
```

**关键实现细节**：

- **图即计划**：节点 = 子问题，边 = 依赖；planner 通过生成代码操作图（Lagent `ActionExecutor`），不是 JSON schema。
- **并发**：`ThreadPoolExecutor(max_workers=10)` 同步版；`AsyncSearcherAgent` + `_async_search_node_stream` 异步版（README 说 Lagent v0.5 重构后并发更好）；`asyncio.Queue` 流式回传每个 searcher 的部分输出。
- **引用合并**：`_update_ref` 对每个节点返回的 `[[k]]` 引用按偏移 `ptr` 重映射成全局编号，`ref2url` 合并。
- 搜索后端通过 `--search_engine` 切换，结果缓存（`app.py` 层，**未核实**细节）。
- 最近推送 2025-07-04，**已一年半未更新**；SailMind/MindSearch 组织仓库已 404。

**缺陷**：强依赖 InternLM 系列模型的代码输出格式；图调度用线程池，大图时上下文传递重；项目停滞。

### 1.11 Search-R1 / WebThinker（推理时检索 agent）

**Search-R1**（已读 `search_r1/llm_agent/generation.py`、`search_r1/search/retrieval_server.py`、README）：
- 定位：基于 veRL 的 RL 训练框架，训练"推理中调用搜索引擎"的 LLM（PPO/GRPO）。
- 交互协议：`LLMGenerationManager.run_llm_loop(max_turns)`——模型输出 `<search>query</search>` 则截断生成，调 `batch_search(queries)`，把结果包成 `\n\n<information>...</information>\n\n` 追加到上下文继续生成，直到输出 `<answer>...</answer>`；`_update_rolling_state` / `_info_masked_concatenate_with_padding` 处理多轮拼接与 loss mask（检索内容不计 loss）；`_postprocess_responses` 给格式错误的回合加提示重试。
- 检索服务：`retrieval_server.py` 提供 `BM25Retriever`（Pyserini Lucene）与 dense retriever（E5/Qwen embedding + Faiss，`index_cpu_to_all_gpus`），统一 `search/batch_search(query_list, num, return_score)`；`rerank_server.py` 可选重排；`google_search_server.py`/`serp_search_server.py` 接在线引擎。
- 启示：**把"何时搜、搜什么"训进模型**而非靠 prompt 编排；检索结果用显式标签包裹并 mask 掉是训练期做法，推理期不需要。

**WebThinker**（已读 README、`scripts/run_web_thinker.py`、`demo/`）：
- 定位：NeurIPS 2025，给大推理模型（QwQ-32B、R1 系列）加自主搜索/浏览/写报告能力，提出 **Deep Web Explorer**（在 `<think>` 中决定搜索与点击）和 **DAP（Deep Search Policy）** 优化，RL 训练。
- 代码：`scripts/run_web_thinker.py` 是主循环（`generate_deep_web_explorer` → `process_single_sequence`），`generate_response` 对 deepseek/R1 模型自动补 `<think>\n` 前缀；LoRA 适配器热加载（`load_lora_adapter` vLLM 端点）；`demo/bing_search.py` 28KB 做 Bing 搜索封装；`run_search_o1.py`/`run_naive_rag.py` 作为对比基线。
- 局限：脚本式研究代码，非服务化；搜索 API 以 Bing/Serper 为主。

### 1.12 其他项目一句话定位

| 项目 | 定位 | 备注 |
|---|---|---|
| **Kotaemon**（Cinnamon） | 面向终端用户的 RAG 对话 UI（Gradio），支持本地/云端 LLM 与多种向量库 | 25,976★，Apache-2.0，2026-07 后未推送 |
| **LLM-Powered SSG** | 用 LLM 把静态站点内容生成搜索索引的 SSG 插件 | 仓库 `noopstudios/llm-powered-sgs` 当日 404，**未核实**现状 |
| **FreeSearch** | 无索引的 SearXNG 替代（直接抓 Google 等页面） | **未核实**（未查到稳定仓库） |
| **Whoogle** | 自托管无广告 Google 前端 | 11,538★，**2026-07-24 宣布停止维护并 archived**（Google 封掉全部无 JS 路径） |
| **LibreX** | 元搜索聚合器，SearXNG 的轻量替代 | `LibreX/librexy` 当日 404，**未核实** |
| **4get** | 元搜索 + 隐私代理（支持 Yandex/Brave/Google 等） | `4get-irc/4get` 当日 404，**未核实** |
| **RightTube** | 无广告 YouTube 前端 | 未查到活跃仓库，**未核实** |
| **Presearch** | 基于区块链的去中心化搜索 + 关键词质押 | `presearch/presearch` 当日 404；主网为闭源，**未核实** |
| **YaCy**（yacy/yacy_search_server） | P2P 分布式全文搜索引擎，每个节点自建索引 | 4,134★，Java，许可证 API 返回 NOASSERTION（仓库内为 CC-BY-NC-SA 类，**未核实**），2026-12-26 仍活跃 |

---

## 2. 五层归纳：各项目做法对照

### 2.1 召回层（query → 候选 URL）

| 做法 | 项目 | 要点 |
|---|---|---|
| 多上游并行 + 倒数排名加权融合 | SearXNG | 每引擎一线程，`weight/position` 打分，熔断+暂停 |
| 单一 SearXNG 实例，用 `engines`/`categories` 参数切源 | Vane、Morphic、Firecrawl、Perplexica 系 | Morphic 按深度切换引擎集；Firecrawl 只配 `SEARXNG_ENGINES` |
| Provider 抽象 + 可恢复错误回退 | Morphic、Firecrawl | Morphic `classifyRecoverableSearchError`；Firecrawl `priority` 顺序 |
| Retriever 接口 + 插件 entry-point | GPT Researcher | `requires_scraping`/`cacheable` 声明式契约 |
| LLM 先分类再决定搜不搜/搜哪类源 | Vane | `classify()` 输出 skipSearch/academic/discussion |
| RL 训练模型自主发起搜索 | Search-R1、WebThinker | `<search>`/`<answer>` 协议 |
| 逆向 HTML SERP + 浏览器降级 | Open-WebSearch、Jina(自建 SERP) | 风险见 1.8 |
| 图结构子问题分解并行搜索 | MindSearch | planner 生成代码操作图 |

### 2.2 抓取层（URL → 正文）

| 做法 | 项目 | 要点 |
|---|---|---|
| 引擎瀑布 + 首个成功即取消其余 | Firecrawl | `buildFallbackList` + `snipeAbort` + `maxReasonableTime` |
| 多引擎按内容特征自动选择 | Jina Reader | Browser/CURL(curl-impersonate)/CF/Auto |
| 单例无头浏览器 + 空闲自杀 | Vane | `IDLE_KILL_TIMEOUT=30s`，mutex 保护 |
| 纯 HTTP + html-to-text，SSRF 防护 | Morphic `fetch.ts` | `safeFetch`/`assertPublicUrl`，50k 截断 |
| 按 query 的 BM25 正文过滤 | Crawl4AI | `BM25ContentFilter`，标签权重 × BM25 |
| 无 query 时按文本/链接密度剪枝 | Crawl4AI `PruningContentFilter` | 阈值 0.48，lxml 版快 10× |
| 多 scraper 后端（bs/playwright/firecrawl/tavily_extract/pdf） | GPT Researcher | `MAX_SCRAPER_WORKERS=15` + 域级延迟 |
| LLM 从正文抽"电报体事实" | Vane quality 模式 | `extracted_facts`，数字原样保留 |

### 2.3 重排层（候选 → 喂给 LLM 的上下文）

| 做法 | 项目 | 要点 |
|---|---|---|
| query embedding 余弦 > 0.5 过滤 + 结果间 > 0.75 去重 | Vane | O(n²)，embedding 失败降级全保留 |
| LLM picker 选 top-3 再抓取 | Vane quality | 考虑权威性、多样性 |
| BM25 相对阈值（≥最佳 × 0.5，≤25 块） | GPT Researcher | 评测显示优于 embeddings top-10 |
| 外部 rerank API（TypeSafe Jev 4 级有用度） | GPT Researcher | `Semaphore(64)` per loop，失败降级 BM25 |
| 链接转 `⟨N⟩` 引用编号 | Crawl4AI | raw 与 fit markdown 共用编号 |
| 模型侧结果瘦身（白名单字段 + 600 字符截断） | Morphic | `toModelOutput` |
| 同类目结果分组（max_count=8, max_distance=20） | SearXNG | 第二遍排序 |

### 2.4 缓存层

| 做法 | 项目 | 要点 |
|---|---|---|
| 磁盘 JSON 缓存，key 含 retriever 全部配置指纹 | GPT Researcher | 原子写、TTL 86400、500MB 上限、只缓存成功 |
| 语义缓存：embedding 距离阈值 + 分层存储 + 软删除重建 | GPTCache | `SearchDistanceEvaluation(max_distance=4)` |
| SQLite 过期缓存（HMAC key，7 天） | SearXNG `ExpireCache` | 用于 favicon 等，**不缓存搜索结果** |
| Valkey 用于限流/机器人检测 | SearXNG `limiter.py` | Lua 脚本 |
| Redis 日配额计数 | Morphic | `INCR` + 3s 超时 fail-open |
| Prompt cache 友好（稳定前缀、日期不带时间、`promptCacheKey`） | Morphic | `prepareStep` 用 `toolChoice:'none'` 保留工具定义 |
| 查询哈希缓存 + 本地页面索引竞速 | Jina（SaaS 闭源） | 开源分支无 |

### 2.5 编排层（多轮规划-检索-回答）

| 做法 | 项目 | 要点 |
|---|---|---|
| 分类 → 研究（工具循环）→ 写作，按模式定迭代上限 | Vane | speed=2 / balanced=6 / quality=25 |
| `ToolLoopAgent` + 步数/token 双预算，临尽时关工具 | Morphic | `RESEARCH_STEP_TOKEN_RESERVE=4096` |
| 选 agent 角色 → 生成子查询 → 并发子查询 → 向量库 → 分段写报告 | GPT Researcher | `MAX_ITERATIONS=3`，三档 LLM，美元预算 |
| 广度×深度递归 + 学习卡片 | GPT Researcher `deep_research.py` | `json_repair` 容错解析 |
| 图规划 + 线程池并行 searcher | MindSearch | `max_turn=10` |
| RL 训练的交错推理-检索 | Search-R1 / WebThinker | 检索内容 mask 不计 loss |

---

## 3. 各层最佳实践清单

### 召回层
1. **引擎熔断按错误类型分级**：CAPTCHA 1h、Cloudflare CAPTCHA 15 天、reCAPTCHA 7 天、AccessDenied 3min；成功即清零连续错误。— SearXNG `settings.yml: search.suspended_times` + `search/processors/abstract.py: SuspendedStatus`
2. **总超时 = min(引擎最大 timeout, 用户限制, 全局上限)，并把剩余预算传给每个 HTTP 请求**。— SearXNG `search/__init__.py: _get_requests` + `network.set_timeout_for_thread`
3 **超时结果用"容器关闭"丢弃而非杀线程**。— SearXNG `results.py: ResultContainer._closed`
4. **Retriever 契约显式声明"是否需要抓取"与"是否可缓存"**，不要用内容长度猜。— GPT Researcher `retrievers/base.py: requires_scraping / cacheable`
5. **Provider 失败分类为"可恢复"（HTTP/transport）才回退，并在结果里记录回退原因**。— Morphic `tools/search/providers/recoverable-error.ts` + `search.ts: fallback`
6. **先让 LLM 判断要不要搜、搜哪类源**，省钱且减少噪声。— Vane `agents/search/classifier.ts`
7. **`site:` 算子不信任上游，结果级二次过滤**。— Morphic `utils/domain-filter.ts`；Firecrawl `search/operators.ts`
8. **不要把逆向 SERP 当默认召回源**：Whoogle 2026-07 停维护是最新证据；可作为"带浏览器降级的可选 provider"。— Open-WebSearch `engines/bing/bing.ts` vs Whoogle README

### 抓取层
1. **引擎瀑布并行启动，首个成功即取消其余**，每引擎有独立 `maxReasonableTime`。— Firecrawl `scraper/scrapeURL/index.ts: scrapeURLLoop`
2. **按 query 做 BM25 正文过滤时乘以标签权重**（标题 ×5/×4，强调/代码 ×2），阈值过滤后**按原文顺序还原**。— Crawl4AI `content_filter_strategy.py: BM25ContentFilter.filter_content`
3. **CJK 分词与词干化分开处理**。— Crawl4AI `_tokenize_bm25_text` / `_clean_bm25_tokens`
4. **引用编号转换用预编译正则 + URL join 缓存**，raw/fit 两版 Markdown 共用编号。— Crawl4AI `markdown_generation_strategy.py: convert_links_to_citations`
5. **按域名限速**：随机基础延迟 + 429/503 指数退避带抖动，超次数放弃。— Crawl4AI `async_dispatcher.py: RateLimiter`
6. **内存压力自适应**：后台监控，≥90% 进压力模式，持续超时抛错；队列公平性提权。— Crawl4AI `MemoryAdaptiveDispatcher`
7. **无头浏览器单例 + mutex + 空闲自动关闭**。— Vane `lib/scraper.ts`
8. **SSRF 防护放在 fetch 工具入口**（校验 scheme、解析后 IP 非私网）。— Morphic `utils/safe-fetch.ts`
9. **只接受白名单 content-type，其他走透传**，避免 JSON 被标签剥离。— Morphic `tools/fetch.ts: fetchRegularData`

### 重排层
1. **embedding 过滤用绝对阈值（0.5）+ 结果间相似度去重（0.75）**，失败时降级为全保留。— Vane `actions/search/baseSearch.ts: executeSearch`
2. **BM25 用相对阈值（≥ 最佳 × 0.5）而非 top-k**，评测驱动选参。— GPT Researcher `context/select.py: KEYWORD_RELATIVE_THRESHOLD`
3. **多模式可切（BM25/Jev/embeddings/none），任何失败降级到 keyword**。— GPT Researcher `context/select.py: resolve_context_filter`
4. **外部 rerank API 用 per-event-loop 共享信号量限并发**。— GPT Researcher `context/jev_filter.py: _concurrency`
5. **喂给模型的搜索结果做字段白名单 + 单条截断（600 字符），不丢条目**。— Morphic `tools/search.ts: toModelOutput`
6. **质量模式用 LLM picker 选少量高质量源再抓取**，提示词明确权威性与多样性。— Vane `baseSearch.ts: pickerPrompt`
7. **展示层排序再做同类目分组**，避免一类结果刷屏。— SearXNG `results.py: get_ordered_results`

### 缓存层
1. **缓存 key 包含数据源的全部配置指纹**（API key、region、endpoint），递归描述对象而非 `repr`。— GPT Researcher `utils/research_cache.py: retriever_settings / _describe`
2. **只缓存成功结果**，空结果/失败抓取不入缓存；原子写；JSON 不用 pickle。— GPT Researcher `research_cache.py` 模块文档
3. **语义缓存用"距离截断到 [0, max] 再相减"得分数，阈值按模型调 `max_distance`**。— GPTCache `similarity_evaluation/distance.py`
4. **向量库软删除 + 批量阈值触发硬删 + 定期 rebuild**。— GPTCache `manager/eviction_manager.py`
5. **scalar/vector/eviction 三维可插拔组合**。— GPTCache `manager/factory.py: manager_factory`
6. **限流计数器 fail-open**（Redis 超时放行）并只在真正执行时打点。— Morphic `rate-limit/adaptive-limit.ts`
7. **prompt 前缀稳定**：日期不带时间、关工具用 `toolChoice:'none'` 而非删定义、按 chatId 设 `promptCacheKey`。— Morphic `agents/researcher.ts`
8. **搜索结果不做跨用户缓存**（隐私），Valkey 只用于限流与临时状态。— SearXNG `limiter.py`

### 编排层
1. **模式决定预算**：迭代上限、每步 query 数、是否抓取都由 speed/balanced/quality 决定。— Vane `researcher/index.ts: maxIteration`
2. **双预算守卫**：步数 + 剩余输入 token，临尽时强制收口。— Morphic `researcher.ts: prepareStep / shouldDisableResearchTools`
3. **动作注册表按分类动态暴露工具**，工具描述按模式变化。— Vane `actions/registry.ts` + `webSearch.ts: enabled/getDescription`
4. **三档 LLM 分工**（fast/smart/strategic）+ 美元预算在每子查询前检查。— GPT Researcher `config/variables/default.py` + `skills/researcher.py: _is_budget_exceeded`
5. **子查询间共享 `visited_urls`**，避免重复抓取。— GPT Researcher `skills/researcher.py: _get_new_urls`
6. **LLM 结构化输出用 `json_repair` + 多正则兜底 + 规范化函数**。— GPT Researcher `deep_research.py: _load_repaired_json`；`query_processing.py: _normalize_sub_queries`
7. **并行工具调用时同步预留引用编号块**。— Morphic `utils/citation.ts: CitationLabelAllocator.reserve`
8. **子问题依赖用图表达，父节点 memory 作为子 searcher 的 history**。— MindSearch `agent/graph.py: WebSearchGraph.add_node`

---

## 4. 对新 Agent 搜索引擎的架构建议（综合）

```
┌─ 编排层 ─────────────────────────────────────────────────────────┐
│  Query → classify(Vane) → plan(子查询/图, GPT-R/MindSearch)        │
│  → 双预算守卫(Morphic) → 工具循环(动作注册表按模式暴露, Vane)         │
├─ 缓存层 ─────────────────────────────────────────────────────────┤
│  L1 语义缓存(GPTCache, 距离阈值) → L2 磁盘 JSON 缓存(GPT-R, 配置指纹)  │
│  → Redis 限流/配额(fail-open, Morphic)                               │
├─ 召回层 ─────────────────────────────────────────────────────────┤
│  SearXNG(多引擎融合+熔断) 为主 ‖ 可选 provider(tavily/exa/brave)      │
│  Retriever 接口声明 requires_scraping/cacheable(GPT-R)               │
│  可恢复错误回退并记录原因(Morphic)；逆向 SERP 仅作可选 provider        │
├─ 抓取层 ─────────────────────────────────────────────────────────┤
│  引擎瀑布+snipe(Firecrawl) ‖ 单例浏览器空闲自杀(Vane)                 │
│  域名限速+内存自适应(Crawl4AI)；SSRF 防护(Morphic)                    │
├─ 重排层 ─────────────────────────────────────────────────────────┤
│  BM25+标签权重按 query 过滤正文(Crawl4AI) → 相对阈值选块(GPT-R)        │
│  → embedding 过滤+去重(Vane) / LLM picker(quality)                   │
│  → ⟨N⟩ 引用编号(Crawl4AI) → 模型侧白名单瘦身(Morphic)                 │
└──────────────────────────────────────────────────────────────────┘
```

许可证提醒：SearXNG 与 Firecrawl 为 AGPL-3.0，若通过网络提供服务需开源修改；Vane(MIT)、Morphic/Crawl4AI/GPT Researcher/Jina/MindSearch(Apache-2.0)、GPTCache/WebThinker(MIT) 可自由借鉴代码。
