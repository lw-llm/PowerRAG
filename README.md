# PowerRAG 电力规范智能问答系统

面向电力设计院的规范/设备资料双库问答：**FAQ 精确匹配 + 条文级 RAG**，回答必须带标准号、条文号与版本状态；库内没有可靠依据时明确拒答并写入“条文补录待办”，不编造条文。

本项目由 EduRAG（教育域集成问答）改造而来，保留原有分层架构与工程骨架，改造集中在**语料、分块边界、元数据、阈值与权重、拒答策略**五处。

---

## 1. 与原 EduRAG 的差异

| 维度 | EduRAG | PowerRAG |
| --- | --- | --- |
| 领域 | IT 学科（ai/java/test/ops/bigdata） | 电力规范 / 设备手册 / 院标 / 设计说明 |
| 分块 | 按字数切分 | 按“第 X.Y.Z 条 / 3.1.4”条文定界，父块=条文，子块=条内句子并带条文锚点 |
| 元数据 | 学科、来源 | 9 项：标准号、版本状态、实施日期、被替代标准、条文号、强条标记、资料类型、父块 ID、来源+时间戳 |
| 检索 | 稠密检索 | BGE-M3 稠密+稀疏混合，WeightedRanker 0.6/0.4，父块去重后交叉编码器精排 |
| FAQ | BM25 分数直接卡 0.85 | BM25L + sigmoid 有界归一化，阈值 0.72（原始分无上界，直接卡阈值不成立） |
| 版本 | 无 | 检索期硬过滤作废/未生效标准；引用期再校验一次版本 |
| 拒答 | 无 | 精排分低于 0.35 或无召回即拒答，并写补录待办 |
| 评估 | 无 | 领域五指标（确定性）+ RAGAS 四指标（已跑 58 条） |

## 2. 分层架构

```
接入层   FastAPI（POST /api/v1/chat SSE、WS /api/stream、兼容旧接口）+ static/index.html
编排层   power_qa.PowerQASystem：缓存 -> FAQ -> 意图分类 -> 检索/直答 -> 生成 -> 后处理 -> 落库
检索层   mysql_qa：BM25L FAQ 检索 / Redis 缓存 / MySQL 会话与待办
生成层   rag_qa：RAGSystem（四策略 + 条文直锁）、VectorStore（Milvus 混合检索+精排）
数据层   Milvus（条文子块+稀疏/稠密向量）、MySQL（FAQ/会话/待办/反馈）、Redis（答案缓存）
配置层   base/config.py + config.ini（阈值/权重/路径全部外置）
```

一次提问的路径：

```
Redis 缓存（带库版本键）
  └─ 命中 -> 直接返回
FAQ BM25L（归一化后 >= 0.72）
  └─ 命中 -> 返回标准答案 + FAQ 出处
意图分类（通用电气概念 / 项目专属问题 / 边界问题）
  ├─ 边界 -> 澄清话术，不硬答
  ├─ 通用 -> 概念直答，不检索
  └─ 项目 -> 检索策略（直接 / HyDE / 子查询 / 回溯）+ 标准号条文号直锁
        -> 混合召回 -> 父块去重 -> 精排 -> 置信度 < 0.35 拒答
        -> 生成（强制引用）-> 引用/版本/强条/单位后校验 -> 落库 + 缓存
```

## 3. 目录结构

```
integrated_qa_system/
├─ app.py                     # FastAPI 入口（v1 接口 + SSE + WebSocket + 旧接口兼容）
├─ power_qa.py                # PowerQASystem 门面（双库分流、降级、落库）
├─ config.ini                 # 全部可调参数
├─ base/                      # 配置、日志（trace_id）
├─ rag_qa/
│  ├─ core/
│  │  ├─ standards.py         # 标准登记表：版本/实施日期/替代关系/强条清单
│  │  ├─ clause_splitter.py   # 条文定界分块 + 表格按行成块 + 父子块
│  │  ├─ document_processor.py# 多格式解析 -> 元数据补全 -> 分块
│  │  ├─ vector_store.py      # Milvus schema、混合检索、精排、条文直锁
│  │  ├─ query_classifier.py  # 三分类意图 + 规则兜底 + 微调
│  │  ├─ strategy_selector.py # 四策略 + 枚举白名单 + 条文号直锁
│  │  ├─ prompts.py           # RAG/概念/HyDE/子查询/回溯/澄清提示词
│  │  ├─ citation.py          # 引用抽取、单位检查、引用校验、后处理
│  │  └─ rag_system.py        # 主链路（事件流）
│  ├─ data/power_data/        # 演示语料（spec/manual/standard/note）
│  ├─ classify_data/          # 意图分类训练样本
│  └─ models/                 # bge-m3 / bge-reranker-large / bert-base-chinese
├─ mysql_qa/
│  ├─ db/mysql_client.py      # FAQ/会话/待办/反馈表
│  ├─ cache/redis_client.py   # 带库版本的答案缓存
│  ├─ retrieval/bm25_search.py# BM25L + 有界归一化 + 同义词扩展
│  └─ data/power_faq.csv      # 68 条 FAQ（答案自带依据）
├─ scripts/                   # ingest / ask / train_classifier / smoke_test
├─ evaluation/                # 评测集构建与评测脚本
├─ static/index.html          # 前端（品牌、资料类型筛选、引用展示）
└─ _legacy_edurag_backup_*/   # 改造前的 EduRAG 原文件备份
```

## 4. 快速开始

环境：Python 3.10、MySQL 8、Redis、Milvus 2.4+、可选 CUDA（本项目在 RTX 4060 Laptop 8G 上验证）。

模型（不入库，需自行下载到 `rag_qa/models/`）：

```powershell
huggingface-cli download BAAI/bge-m3 --local-dir rag_qa/models/bge-m3
huggingface-cli download BAAI/bge-reranker-large --local-dir rag_qa/models/bge-reranker-large
huggingface-cli download bert-base-chinese --local-dir rag_qa/models/bert-base-chinese
```

```powershell
# 1. 安装依赖（如未安装）
pip install -r requirements.txt

# 2. 启动依赖服务（示例：Docker）
docker start milvus-etcd milvus-minio milvus-redis milvus-standalone

# 3. 配置
#    首次: copy config.example.ini config.ini, 再填 MySQL/Redis 密码与模型 Key
#    [llm] 默认 qwen4-max; qwen-plus 需百炼 Plus 套餐, 套餐到期后会不可用
#    备选: deepseek-v4.1-flash / glm-5.4 / kimi-k3.1-pro; enable_thinking=false 可降延迟
#    Key 优先级: POWERRAG_DASHSCOPE_API_KEY > config.ini > DASHSCOPE_API_KEY
#    config.ini 已被 .gitignore 排除, 不会上传; 模型不可用时生成降级为“返回条文原文”

# 4. 建表 + 导入 FAQ（幂等）
python -c "from mysql_qa.db.mysql_client import MySQLClient; c=MySQLClient(); c.ensure_tables(); c.import_faq_csv('mysql_qa/data/power_faq.csv', replace=True)"

# 5. 资料入库（首次或换库版本时加 --rebuild）
python scripts/ingest.py --rebuild

# 6. 训练电力域意图分类（可选，不训练则规则兜底）
python scripts/train_classifier.py --build-data

# 7. 自检
python scripts/smoke_test.py --with-rag

# 8. 启动服务
python app.py            # http://127.0.0.1:8000
```

命令行问答：

```powershell
python scripts/ask.py "GB 50054-2011 第3.1.4条怎么规定的"
python rag_qa/main.py ask "手车柜检修通道留多少" --json
```

## 5. 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/v1/chat` | 问答；`stream=true` 返回 SSE（`meta`/`token`/`end`），否则一次性返回 |
| POST | `/api/v1/ingest` | 上传/指定路径入库，`doc_type` 指定资料类型，`rebuild` 重建集合 |
| GET | `/api/v1/faq` | FAQ 列表（分页） |
| POST | `/api/v1/feedback` | 答案反馈 |
| GET | `/api/v1/pending` | 条文补录待办 |
| GET | `/api/v1/standards` | 标准登记表与版本状态 |
| GET | `/health` | 依赖与集合状态、库版本 |
| WS | `/api/stream` | 旧前端协议：`start` / `token` / `end` |
| POST | `/api/query` | 旧接口兼容（FAQ 命中直接答，否则提示走流式） |

`end` 事件关键字段：`answer`、`citations`、`sources[{std_no,clause_no,citation,is_mandatory,std_status}]`、`confidence`、`intent`、`strategy`、`need_pending`、`citation_ok`、`citation_issues`、`contexts`。

## 6. 关键设计决策

1. **阈值必须先归一化**：BM25 原始分无上界、随语料规模漂移，`score > 0.85` 不成立。改为 BM25L 打分后用 sigmoid 映射，锚点取 FAQ 自匹配分中位数的 0.45 倍、尺度取中位数 0.25 倍（下限 0.5）。
2. **版本在检索期硬过滤**：作废标准不进入候选，不靠提示词“请勿引用作废版本”；引用后处理再校验一次，双保险。
3. **条文号直锁**：问题里同时出现标准号与条文号时直接按 `std_no + clause_no` 精确查询，不让 HyDE/子查询改写把锚点带偏。
4. **精排分数不要二次 sigmoid**：`bge-reranker` 的 CrossEncoder 已带 sigmoid，输出即 0~1 概率；再套一层会把相关 1.0 压成 0.73、无关 0.0 压成 0.5，拒答阈值直接失效。代码按“越界才归一化”处理。
5. **拒答要可运营**：拒答不是一句“不知道”，同时写 `power_pending_clause` 待办，形成“缺口发现 -> 条文补录 -> 重新入库”的闭环。
6. **FAQ 与条文库分工**：FAQ 答复高频、口径固定的问题（零 Token、毫秒级）；条文库答复需要定位到条的开放问题。两者都带出处，前端统一展示。

## 7. 评测

```powershell
python evaluation/build_eval_set.py          # FAQ 问法 + 条文定位 + 负样本
python evaluation/run_eval.py                # 领域五指标
python evaluation/run_eval.py --ragas        # 追加 RAGAS（裁判 deepseek-v4.1-flash，嵌入复用本地 BGE-M3）
```

领域指标定义：

- **条文引用准确率**：来源 citation 同时含期望标准号与条文号的比例；
- **强条召回率**：期望强条样本中，召回来源带 `is_mandatory` 的比例；
- **版本正确率**：有来源的样本中，来源全部为现行版本的比例；
- **单位合规率**：答案中数字均带单位（或本身无量纲）的比例；
- **拒答正确率**：负样本正确拒答 + 正样本正常作答的占比。

> 说明：本仓库的演示语料为条文摘录（每个文件首行已标注），指标用于验证链路与回归，不等同于在完整现行标准上的效果。

本次在演示语料上的实测（`evaluation/report.md`，151 条 = FAQ 68 + 条文 53 + 负样本 30）：

| 指标 | 数值 | 口径 |
| --- | --- | --- |
| 条文引用准确率 | 1.0 | 来源 citation 同时含期望标准号与条文号 |
| 强条召回率 | 1.0 | 8 条强条样本全部召回并带 `is_mandatory` |
| 版本正确率 | 1.0 | 召回来源全部为现行版本 |
| 单位合规率 | 1.0 | 规则检查无裸数字 |
| 拒答正确率 | 1.0 | 负样本 30 条全部拒答，正样本正常作答 |

> 这组数字衡量的是“链路是否按规则工作”（评测条文样本由同一份语料生成），**不是**真实规范全文上的泛化准确率。RAGAS 在同一批数据上跑 58 条“有召回上下文的条文样本”（FAQ 与拒答样本不参与）：

| RAGAS 指标 | 数值 | 说明 |
| --- | --- | --- |
| 忠实度 Faithfulness | 0.5439 | 答案中可被检索条文直接支持的比例 |
| 答案相关性 Answer Relevancy | 0.6574 | 答案对问题的回应程度 |
| 上下文精确率 Context Precision | 1.0000 | 命中条文排在前面、无噪声上下文 |
| 上下文召回率 Context Recall | 1.0000 | 参考要点均被召回上下文覆盖 |

> 忠实度约 0.54 的主要原因：答案会附带“规范库未覆盖/取值由设计人核定”等边界说明，这些句子不在条文原文中，会被判为不完全支持。该指标适合做版本间横向回归，不宜当作绝对准确率。

## 8. 已知边界

- 演示语料只覆盖 5 部现行规范 + 3 部作废版的部分条文，正式使用需替换为完整标准原文；
- LLM 依赖 DashScope（`config.ini [llm]`，默认 `qwen4-max`）；未配置 Key 或模型不可用时，条文问答降级为“返回条文原文”，概念问答不可用；
- 意图分类模型为冷启动样本（300 条）微调，线上应回流真实问题增量训练；
- PDF/扫描件走 OCR 加载器，表格结构还原能力有限，复杂跨页表建议人工校对后入库。

## 9. 简历口径（诚实版）

> **PowerRAG 电力规范智能问答系统**（个人项目，可演示）
> 基于 EduRAG 改造：条文级父子块分块 + 9 项元数据；BGE-M3 稠密/稀疏混合检索（0.6/0.4）+ BGE-Reranker 精排；BM25L FAQ 与条文库双路分流；意图三分类 + 四种检索策略 + 条文号直锁；引用/版本/强条/单位四类后校验与低置信拒答；FastAPI（SSE/WS）+ MySQL/Redis/Milvus；RAGAS 与领域五指标评测。
> 结果口径：演示语料 106 个子块，FAQ 68 条；指标以 `evaluation/report.md` 实跑为准，不把目标值写成实测值。
