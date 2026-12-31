# 无自建索引 Agent 搜索引擎：免费开放检索数据源清单

> 调研日期：2026-12-31。标注规则：**【实测】**= 当次从本机实际请求拿到响应；**【文档】**= 从官方页面/文档抓到原文；**未核实**= 本机网络不通或文档未抓到，仅凭既往认知，使用前需复核。
> 本机网络说明：Wikipedia/Wikimedia API、archive.org、Reddit、DDG、Open Library、huggingface.co、pypi.org、crates.io 当次均 ECONNREFUSED/超时（疑为本地网络环境），其配额数字除特别说明外标"未核实"。

---

## 一、A 档：可作核心召回源

| 数据源 | 官方 URL | 提供什么 | 访问方式 | 配额 / 限速 | 许可 / 条款 | Key | 覆盖 | 更新 |
|---|---|---|---|---|---|---|---|---|
| **Common Crawl** | commoncrawl.org | 全网 URL 索引 + WARC 原文 + WET 纯文本 | CDXJ HTTP API；Parquet 列式索引（S3/Athena/DuckDB）；S3 直下 | 无文档化配额；**当日实测 10 次请求中 4 次 503、2 次超时**【实测】 | ToU 第 1 条：有限、不可转让、不可再许可的许可；第 3 条：CC 建议"任何使用（包括商业使用）前咨询法律顾问"，内容版权归原网站 | 否 | 全网，约每月一版（CC-MAIN-2026-51 = 2026-12-01～12-14 抓取）【实测 collinfo】 | 月度 |
| **OpenAlex** | api.openalex.org | 学术 works/authors/institutions/sources/topics 元数据、引用图、摘要、全文 OA 链接 | REST + 批量快照（S3） | 响应头 `x-ratelimit-limit: 1000`；无 key 时与同 IP 共享 **$0.10/天**预算；免费 key 独享 **$1/天**【实测 meta.notice】 | CC0【文档，官网自述"free to search, analyze and reuse"】 | 否（有 key 额度独立） | 全球学术文献 5 亿+ | 持续 |
| **Crossref** | api.crossref.org | DOI 元数据（题录、参考文献、许可证、资助） | REST；`/works/{doi}`、`/works?query=` | 无硬配额；带 `mailto` 进 polite pool 优先；实测 `x-api-pool: public-array`【实测】 | 元数据公开免费再利用【文档自述 open infrastructure】 | 否 | 1.6 亿+ DOI 元数据 | 实时 |
| **arXiv** | export.arxiv.org/api | 论文元数据 + 摘要（Atom XML） | REST | 官方：单次 `max_results ≤ 30,000`，超出返回 400【文档】；建议每 3 秒 1 次【未核实，本次未抓到该句】 | API 元数据可自由使用；论文全文按各篇许可证（多为 CC） | 否 | 物理/数学/CS/定量生物等 预印本 | 持续 |
| **PubMed E-utilities** | eutils.ncbi.nlm.nih.gov | 生物医学题录 + MeSH + 全文链接 | REST（esearch/efetch/esummary） | 实测响应头 `x-ratelimit-limit: 3`（无 key 3 req/s）【实测】；带 API key 可到 10 req/s【未核实】 | 美国政府作品，公开 | 否（有 key 提速） | 生物医学 4000 万+ 引文 | 每日 |
| **Hacker News (Algolia)** | hn.algolia.com/api/v1 | HN 全部帖子/评论全文检索，含高亮 | REST `/search`、`/search_by_date`、`/items/{id}` | 无文档化配额，本次 4 次请求全部 200【实测】 | 未核实（Algolia 托管，HN 内容本身公开） | 否 | HN 全站 | 近实时 |
| **GitHub REST** | api.github.com | 仓库/代码/issue 搜索，README、tree、raw 文件 | REST；GraphQL（需 token） | **搜索 API 无 key 10 次/分钟**（实测头 `x-ratelimit-limit: 10`）；核心 API 无 key **60/h**、有 PAT **5,000/h**、Enterprise Cloud App 15,000/h【文档+实测】 | 代码搜索结果可用；作为搜索引擎再分发需看 GitHub ToS【未核实】 | 否（有则大幅提额） | 公开仓库 | 实时 |
| **Stack Exchange API** | api.stackexchange.com/2.3 | 全站问题/答案/评论（含正文，需 filter） | REST | 实测响应 `quota_max: 300, quota_remaining: 298`（无 key **300/天**）【实测】；有 key 10,000/天【未核实，本次未抓到】；匿名最大翻页 25【文档】 | 用户内容 CC BY-SA；API 需在 Stack Apps 注册 | 否（有 key 提额） | StackOverflow + 170 余站点 | 实时 |
| **GDELT DOC 2.0** | api.gdeltproject.org/api/v2/doc | 全球新闻标题/URL/时间/语言/国家 | REST | 官方 429 文案："每 5 秒 1 次"【实测】；高频建议改用 ngrams 数据集 | 免费开放【文档自述】 | 否 | 全球新闻 15 分钟粒度 | 15 分钟 |

---

## 二、B 档：可作领域补充源

| 数据源 | 提供什么 | 访问方式 | 配额 / 限速 | 条款 | Key | 备注 |
|---|---|---|---|---|---|---|
| **Semantic Scholar Graph** | 论文元数据、引用、SPECTRE2 向量 | REST `/graph/v1/paper/search` | 本次搜索接口直接 **429**，单篇接口 200【实测】；无 key 限速严格【具体数字未核实】 | 免费，商用需联系 | 否（可申请） | 不宜做主召回，适合按 DOI 补引用 |
| **Wikipedia / Wikimedia** | 全文（CirrusSearch `list=search`）、REST 摘要、HTML、dump | `en.wikipedia.org/w/api.php`、`api.wikimedia.org/core/v1`、`dumps.wikimedia.org` | Dumps：**每 IP 3 连接**、强制 User-Agent 政策【文档】；API 限速【未核实】 | CC BY-SA 4.0（文本）、CC BY-SA（媒体） | 否 | 本机当日不通；`dumps.wikimedia.org/enwiki/latest/` 可访问【实测】 |
| **npm registry** | 包元数据、README、下载量、搜索 | `registry.npmjs.org/-/v1/search`、`/{pkg}` | 无文档化配额【未核实】；实测 200 | 包代码各自许可；registry 数据开放 | 否 | 实测 `search` 返回 downloads/dependents/score |
| **PyPI JSON API** | 包元数据、README、release 列表 | `pypi.org/pypi/{pkg}/json`、`/pypi/{pkg}/versions` | 无文档化配额【未核实】；本机当日超时 | 元数据开放 | 否 | — |
| **crates.io** | crate 元数据、下载量、依赖 | `crates.io/api/v1/crates?q=` | 要求自定义 User-Agent【文档】；本机当日超时 | 元数据开放（MIT/Apache 索引） | 否 | — |
| **pkg.go.dev** | Go 模块/包/符号搜索、imported-by、vulns | `pkg.go.dev/v1/*`（OpenAPI 3.0，v1.3.0）【实测 openapi.yaml】 | 未核实 | BSD | 否 | 官方有 OpenAPI，可直接生成客户端 |
| **Hugging Face Hub** | 模型/数据集/空间元数据、README、下载量 | `huggingface.co/api/models?search=` | 未核实；本机经 **hf-mirror.com** 镜像通【实测】 | 各模型自带 license 字段 | 否（部分端点需） | 国内环境建议走镜像 |
| **Project Gutenberg** | 7 万+ 公版书全文 + RDF 目录 | `gutendex.com/books?search=`；`gutenberg.org/feeds/catalog.rdf.bz2` | 官方页面明示"**不要爬 HTML，用 catalog.rdf.bz2**，否则封 IP"【文档】 | 公版（美国）；书名/简介有商标限制 | 否 | Gutendex 本次超时【未核实】 |
| **Internet Archive CDX** | 全网历史快照索引 | `web.archive.org/cdx/search/cdx?url=…&output=json` | 未核实（本机不通） | 内容各自版权；IA 非营利 | 否 | 适合"页面失效时回溯" |
| **Marginalia Search** | 小站/非商业站全文检索 | `search.marginalia.nu/search?query=`；有公开 API【未核实】 | 本次出现 **人机验证拦截**【实测】 | AGPL（引擎开源） | 否 | 索引偏小众，适合发现长尾 |
| **Mwmbl** | 社区策展的小型搜索 | `api.mwmbl.org` | 未核实（本次 `/v1/search` 404） | AGPL | 否 | 自托管可行 |
| **Yacy 公共节点** | P2P 搜索 | `yacy.searchlab.eu` | 本次超时【未核实】 | GPL/LGPL | 否 | 节点不稳定 |
| **Yacy 搜索** | — | — | — | — | — | — |
| **Wikitia** | 中文/多语百科镜像 | `wikitia.org` | 本机 DNS 不解析【未核实】 | 未核实 | 否 | 不建议 |
| **Bing RSS** | 网页搜索前 10 条 | `bing.com/search?q=…&format=rss` | 无文档化配额；本机已稳定使用 | **版权声明原文**：仅限"在 RSS 聚合器中为个人非商业用途呈现"，其他用途需微软书面许可【实测】 | 否 | 可做**个人/本地**工具的兜底；不能作为产品数据源 |

---

## 三、C 档：不建议 / 条款不允许 / 不稳定

| 数据源 | 原因 |
|---|---|
| **DuckDuckGo Instant Answer API** | 本机不通【实测】；官方仅承诺零点信息，非网页搜索；条款禁止商用抓取【未核实】 |
| **Reddit API** | 2023 起免费额度大幅收紧、需 OAuth 注册；本机 ECONNRESET【实测】；条款禁止用作模型训练/再分发【未核实】 |
| **百度 / 搜狗 / 360 搜索 API** | **无面向第三方的免费网页搜索 API**。百度仅有百度智能云/AIP 开放平台（NLP、翻译等，付费）与站点地图/站长平台，未找到公开网页检索 API【未核实，bing_search 未命中】 |
| **中国知网 CNKI / 万方** | 无开放元数据 API；知网有付费机构接口与 "CNKI Scholar"，万方仅机构订阅【bing 结果仅见登录页/机构访问系统，未核实】 |
| **Open Library** | 本机不通【实测】；API 存在但限速未核实，暂列观察 |
| **Common Crawl CDXJ 作为在线查询主路径** | 当日 503 率 40%、超时 20%【实测】，**不能作为在线查询的主依赖**；应改为离线拉 Parquet 索引或 S3 直查 |

---

## 四、Common Crawl 专项（重点）

**1. CDXJ 索引服务器**（`index.commoncrawl.org`）

- 爬取列表：`GET https://index.commoncrawl.org/collinfo.json` → 返回所有 crawl 的 `id`、`cdx-api`、`from/to`【实测】。最新 `CC-MAIN-2026-51`，抓取窗口 2026-12-01～12-14。
- 查询：`GET https://index.commoncrawl.org/CC-MAIN-2026-51-index?url=example.com&output=json`【实测 200，`text/x-ndjson`】，每行一条 JSON：

```json
{"urlkey":"com,example)/","timestamp":"20261201090144","url":"https://example.com/","mime":"text/html","mime-detected":"text/html","status":"200","digest":"7R2CIN6GF6Q6ESDIBYADLOX3YVMSGQR3","length":"997","offset":"198631128","filename":"crawl-data/CC-MAIN-2026-51/segments/1796106874220.62/warc/CC-MAIN-20261201074856-20261201104856-00162.warc.gz","languages":"eng","recordid":"01a230d6-…","encoding":"UTF-8"}
```

- 常用参数：`url=`（支持 `*.domain` 通配）、`output=json`、`filter==status:200`、`limit=`、`showNumPages=true`、`page=N`；取到 `filename/offset/length` 后对 S3 发 **Range 请求** 取单条 WARC 记录。
- 稳定性：**当日 10 次请求 4 次 503、2 次超时、4 次成功**，需重试 + 退避。

**2. URL Index（原 Columnar Index，Parquet）**

- 官方路径：`s3://commoncrawl/cc-index/table/cc-main/warc/`，按 `crawl=CC-MAIN-YYYY-WW/subset=warc|crawldiagnostics|robotstxt` 分区【文档】。
- 列：`url_surtkey, url, url_host_registered_domain, url_host_tld, fetch_time, fetch_status, content_digest, content_mime_detected, content_languages, warc_filename, warc_record_offset, warc_record_length …`【文档】。
- 查询：Athena（需 AWS 账号，单月全表约 300GB ≈ $1.50）、DuckDB/Polars/Spark 本地读；**免费**，仅付计算。

**3. WARC/WET 路径格式**

- 路径清单：`https://data.commoncrawl.org/crawl-data/CC-MAIN-2026-51/warc.paths.gz` 与 `wet.paths.gz`【实测 200，gzip 文本，每行一个相对路径】。
- 文件：`crawl-data/{CRAWL}/segments/{segment-id}/warc/{CRAWL}-{timestamp}-{seq}.warc.gz`，WET 同结构替换 `warc/`→`wet/`【文档+实测】。
- HTTP 直下前缀：`https://data.commoncrawl.org/`（S3 外访问必须用此域名）【文档】。

**4. Terms of Use 商业条款**

- 第 1 条：有限、不可转让、不可再许可、非独占许可。
- 第 3 条末尾："CC 强烈建议在对 Service 和/或 Crawled Content 做**任何使用（包括商业使用）**前咨询法律顾问。使用 Crawled Content 即表示你同意尊重第三方版权。"
- **结论**：CC 自身**不禁止**商业使用，但把版权风险完全转移给使用者；作为搜索引擎需自行做 robots/版权过滤。

---

## 五、按查询类型路由到数据源（建议表）

| 查询类型 | 首选 | 次选 / 补充 | 说明 |
|---|---|---|---|
| **技术文档 / 库用法** | pkg.go.dev `/v1`、npm search、PyPI JSON、crates.io | GitHub（README/raw）、Stack Exchange（带 key）、HF（模型卡） | 先查 registry 元数据，再用 GitHub 拉全文，最后 SE 补问答 |
| **学术论文** | OpenAlex（拿 key） | arXiv（CS/物理全文）、Crossref（DOI 元数据）、PubMed（生物医学）、S2（引用图） | OpenAlex 做统一入口，DOI 回 Crossref，预印本回 arXiv |
| **时事新闻** | GDELT DOC（5 秒 1 次） | HN Algolia（科技圈）、Bing RSS（本地工具） | 无免费全量新闻 API；GDELT 只给标题+URL，正文需自取 |
| **中文内容** | Wikipedia zh + dumps（CC BY-SA） | Bing RSS（个人非商用）、百度百科（无 API，不建议） | **免费可编程的中文全网检索基本空白**；GDELT 可按 `sourcecountry:china` 过滤【实测返回 baijiahao 结果】 |
| **实体 / 公司** | Wikipedia（摘要）、OpenAlex institutions | Crossref funder、GitHub org、HN（公司名） | 公司财务数据无免费源，走 Alpha Vantage 等专用 API |
| **代码片段** | GitHub code search（需 PAT） | grep.app、pkg.go.dev symbols | 无 key 不可搜代码 |
| **历史快照 / 失效页** | Internet Archive CDX | Common Crawl CDXJ | 两者都是 URL→快照，不是全文检索 |
| **全网网页（无自建索引）** | Common Crawl URL Index（离线 Parquet） | Common Crawl CDXJ（在线，不稳定） | 全网**关键词**检索没有免费开放源；CC 只做 URL→内容 |

---

## 六、关键结论

1. **没有免费的"全网关键词检索"开放 API**。Common Crawl 是 URL→内容，不是倒排索引；要做全网关键词搜索必须自建索引（DuckDB/Parquet 可做轻量方案）或走 Bing RSS（条款只许个人非商用）。
2. **垂直领域源很充足且多数无需 key**：学术（OpenAlex/Crossref/arXiv/PubMed）、技术问答（SE/HN）、包元数据（npm/Go/HF）全部免费 REST。
3. **配额实测汇总**：GitHub 搜索 10/min；SE 无 key 300/天；PubMed 3 req/s；OpenAlex 1000 并发池 + $0.10/天共享预算；GDELT 5 秒 1 次；Wikimedia dumps 3 连接/IP。
4. **本机网络限制**：Wikipedia/IA/Reddit/DDG/Open Library/huggingface.co/pypi.org/crates.io 当日不可达，需用户确认是否走代理或镜像（hf-mirror.com 可用）。
5. **中文源缺口**：百度/搜狗/360 均无免费网页搜索 API，知网/万方无开放元数据；可用的只有 Wikipedia zh、GDELT 中文过滤、Bing RSS（限个人）。
