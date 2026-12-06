# 该脚本用于: 向量存储与混合检索(PowerRAG 版).
# 相对 EduRAG 的改造:
#   1. schema 增加 条文号/标准号/版本状态/实施日期/强条标记/资料类型/内容类型 等字段;
#   2. 检索阶段做"版本硬过滤": 作废版本与未生效版本直接排除, 不靠事后叮嘱模型;
#   3. 融合权重从配置读取(评测集网格搜索定值), 不再写死 1:0.7;
#   4. 父块按 parent_id 去重, 精排只对少量父块做(交叉编码器开销随候选数线性上涨);
#   5. 支持"标准号+条文号"精确直锁查询, 给策略选择器的规则兜底用.

import hashlib
import os
import sys
from datetime import date

import numpy as np
import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from langchain_core.documents import Document
from milvus_model.hybrid import BGEM3EmbeddingFunction
from pymilvus import AnnSearchRequest, DataType, MilvusClient, WeightedRanker
from sentence_transformers import CrossEncoder

from base.config import Config
from base.logger import logger

conf = Config()

RAG_QA_PATH = os.path.join(_PROJECT_ROOT, 'rag_qa')

# 必须存在的字段: 用来判断已有集合是不是 PowerRAG 的 schema
REQUIRED_FIELDS = {
    'id', 'text', 'dense_vector', 'sparse_vector', 'parent_id', 'parent_content',
    'std_no', 'clause_no', 'doc_type', 'std_status', 'effective_date',
    'is_mandatory', 'content_type', 'source', 'timestamp',
}

OUTPUT_FIELDS = [
    'text', 'parent_id', 'parent_content', 'std_no', 'clause_no', 'doc_type',
    'std_status', 'effective_date', 'is_mandatory', 'content_type', 'source', 'timestamp',
]


def _escape(value):
    """Milvus 表达式里的字符串转义."""
    return str(value).replace('\\', '\\\\').replace('"', '\\"')


class VectorStore:
    def __init__(self, collection_name=None, host=None, port=None, database=None,
                 recreate=False, load_models=True):
        """
        :param collection_name: 集合名, 默认取配置
        :param host: Milvus 主机
        :param port: Milvus 端口
        :param database: Milvus 数据库
        :param recreate: 集合 schema 不匹配时是否删除重建(入库脚本 --rebuild 时用)
        :param load_models: 是否加载本地模型(健康检查时可用 False 只测连接)
        """
        self.collection_name = collection_name or conf.MILVUS_COLLECTION_NAME
        self.host = host or conf.MILVUS_HOST
        self.port = port or conf.MILVUS_PORT
        self.database = database or conf.MILVUS_DATABASE_NAME
        self.logger = logger
        self.recreate = recreate

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.logger.info(f'向量检索设备: {self.device}')

        self.embedding_function = None
        self.reranker = None
        if load_models:
            # BGE-M3: 一次编码同时给出稠密向量与稀疏词权重
            self.embedding_function = BGEM3EmbeddingFunction(
                model_name_or_path=os.path.join(RAG_QA_PATH, 'models', 'bge-m3'),
                device=self.device,
                use_fp16=(self.device == 'cuda'),
            )
            self.dense_dim = self.embedding_function.dim['dense']
            # BGE-Reranker: 交叉编码器, 只对少量父块做精排
            self.reranker = CrossEncoder(
                os.path.join(RAG_QA_PATH, 'models', 'bge-reranker-large'), device=self.device)
        else:
            self.dense_dim = 1024

        uri = f'http://{self.host}:{self.port}'
        self._ensure_database(uri)
        self.client = MilvusClient(uri=uri, db_name=self.database)
        self._create_or_load_collection()

    def _ensure_database(self, uri):
        """Milvus 的 database 也要先建: 直接连不存在的库会报错, 这里幂等创建."""
        try:
            admin = MilvusClient(uri=uri)
            names = []
            for item in admin.list_databases():
                names.append(item if isinstance(item, str) else getattr(item, 'name', str(item)))
            if self.database not in names:
                admin.create_database(self.database)
                self.logger.info(f'Milvus 数据库 {self.database} 创建成功')
            admin.close()
        except Exception as e:
            self.logger.warning(f'Milvus 数据库检查失败(继续尝试连接): {e}')

    # todo 1. 集合管理
    def _create_or_load_collection(self):
        if self.client.has_collection(self.collection_name):
            if self._schema_ok():
                self.logger.info(f'已加载集合 {self.collection_name}')
            elif self.recreate:
                self.logger.warning(f'集合 {self.collection_name} schema 不匹配, 删除重建')
                self.client.drop_collection(self.collection_name)
                self._create_collection()
            else:
                raise RuntimeError(
                    f'集合 {self.collection_name} 的 schema 不是 PowerRAG 版本, '
                    f'请用入库脚本加 --rebuild 重建, 或修改 config.ini 的 collection_name')
        else:
            self._create_collection()
        self.client.load_collection(self.collection_name)

    def _schema_ok(self):
        try:
            desc = self.client.describe_collection(self.collection_name)
            names = {f['name'] for f in desc.get('fields', [])}
            return REQUIRED_FIELDS.issubset(names)
        except Exception as e:
            self.logger.error(f'读取集合结构失败: {e}')
            return False

    def _create_collection(self):
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field(field_name='id', datatype=DataType.VARCHAR, is_primary=True, max_length=64)
        schema.add_field(field_name='text', datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name='dense_vector', datatype=DataType.FLOAT_VECTOR, dim=self.dense_dim)
        schema.add_field(field_name='sparse_vector', datatype=DataType.SPARSE_FLOAT_VECTOR)
        schema.add_field(field_name='parent_id', datatype=DataType.VARCHAR, max_length=128)
        schema.add_field(field_name='parent_content', datatype=DataType.VARCHAR, max_length=65535)
        # ---- PowerRAG 新增的元数据字段 ----
        schema.add_field(field_name='std_no', datatype=DataType.VARCHAR, max_length=64)
        schema.add_field(field_name='clause_no', datatype=DataType.VARCHAR, max_length=32)
        schema.add_field(field_name='doc_type', datatype=DataType.VARCHAR, max_length=32)
        schema.add_field(field_name='std_status', datatype=DataType.VARCHAR, max_length=16)
        schema.add_field(field_name='effective_date', datatype=DataType.VARCHAR, max_length=16)
        schema.add_field(field_name='is_mandatory', datatype=DataType.BOOL)
        schema.add_field(field_name='content_type', datatype=DataType.VARCHAR, max_length=16)
        schema.add_field(field_name='source', datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name='timestamp', datatype=DataType.VARCHAR, max_length=64)

        index_params = self.client.prepare_index_params()
        # 稠密: IVF_FLAT + 内积; nlist 与检索参数集中在配置里体现工程习惯
        index_params.add_index(
            field_name='dense_vector', index_name='dense_index',
            index_type='IVF_FLAT', metric_type='IP', params={'nlist': 128})
        # 稀疏: 倒排索引, 构建时丢弃低权重项
        index_params.add_index(
            field_name='sparse_vector', index_name='sparse_index',
            index_type='SPARSE_INVERTED_INDEX', metric_type='IP',
            params={'drop_ratio_build': 0.2})
        self.client.create_collection(
            collection_name=self.collection_name, schema=schema, index_params=index_params)
        self.logger.info(f'集合 {self.collection_name} 创建成功')

    def has_collection(self):
        return self.client.has_collection(self.collection_name)

    def count(self):
        try:
            return self.client.query(
                collection_name=self.collection_name, filter='id != ""', output_fields=['count(*)'])[0]['count(*)']
        except Exception:
            try:
                stats = self.client.get_collection_stats(self.collection_name)
                return int(stats.get('row_count', 0))
            except Exception:
                return -1

    # todo 2. 入库
    def add_documents(self, documents, batch_size=None):
        """
        子块 -> BGE-M3 向量 -> Milvus upsert.
        :param documents: list[Document]
        :param batch_size: 批大小, 默认取配置
        :return: 写入条数
        """
        if not documents:
            return 0
        batch_size = batch_size or conf.INGEST_BATCH_SIZE
        total = 0
        for start in range(0, len(documents), batch_size):
            batch = documents[start:start + batch_size]
            texts = [doc.page_content for doc in batch]
            embeddings = self.embedding_function(texts)
            data = []
            for i, doc in enumerate(batch):
                meta = doc.metadata or {}
                # 主键: 父块 ID + 文本, 同一内容重复入库会覆盖而不是产生重复记录
                doc_id = hashlib.md5(
                    f"{meta.get('parent_id', '')}|{doc.page_content}".encode('utf-8')).hexdigest()
                sparse = {}
                row = embeddings['sparse'][[i]]
                for idx, value in zip(row.indices, row.data):
                    sparse[int(idx)] = float(value)
                data.append({
                    'id': doc_id,
                    'text': doc.page_content,
                    'dense_vector': np.asarray(embeddings['dense'][i], dtype=np.float32),
                    'sparse_vector': sparse,
                    'parent_id': str(meta.get('parent_id', ''))[:128],
                    'parent_content': str(meta.get('parent_content', doc.page_content))[:20000],
                    'std_no': str(meta.get('std_no', ''))[:64],
                    'clause_no': str(meta.get('clause_no', ''))[:32],
                    'doc_type': str(meta.get('doc_type', ''))[:32],
                    'std_status': str(meta.get('std_status', 'current'))[:16],
                    'effective_date': str(meta.get('effective_date', ''))[:16],
                    'is_mandatory': bool(meta.get('is_mandatory', False)),
                    'content_type': str(meta.get('content_type', 'text'))[:16],
                    'source': str(meta.get('source', ''))[:512],
                    'timestamp': str(meta.get('timestamp', ''))[:64],
                })
            self.client.upsert(collection_name=self.collection_name, data=data)
            total += len(data)
            self.logger.info(f'已写入 {total}/{len(documents)} 条')
        return total

    # todo 3. 检索过滤表达式
    def _build_filter(self, doc_type=None, std_no=None, current_only=None, extra=None):
        """
        组装 Milvus 过滤表达式:
          - doc_type: 资料类型过滤(规范/手册/院标/说明)
          - std_no: 指定标准号(条文直锁时用)
          - current_only: 只取现行版本
          - extra: 额外表达式
        """
        current_only = conf.FILTER_CURRENT_ONLY if current_only is None else current_only
        exprs = []
        if doc_type:
            exprs.append(f'doc_type == "{_escape(doc_type)}"')
        if std_no:
            exprs.append(f'std_no == "{_escape(std_no)}"')
        if current_only:
            exprs.append('std_status == "current"')
            # 未生效的标准不参与回答; 没填实施日期的(院标/手册)照常参与
            exprs.append(f'(effective_date == "" or effective_date <= "{date.today().isoformat()}")')
        if extra:
            exprs.append(extra)
        return ' and '.join(exprs)

    # todo 4. 混合检索 + 精排
    def hybrid_search_with_rerank(self, query, k=None, doc_type=None, std_no=None,
                                  source_filter=None, current_only=None):
        """
        稠密 + 稀疏双路召回, 加权融合, 父块去重, 交叉编码器精排.
        :param query: 检索文本(原始问题或 HyDE 假设答案)
        :param k: 召回候选子块数
        :param doc_type: 资料类型过滤
        :param std_no: 标准号过滤
        :param source_filter: 兼容旧参数, 等同 doc_type
        :param current_only: 是否只取现行版本
        :return: list[Document], page_content 为父块正文, metadata 含引用所需字段
        """
        k = k or conf.RETRIEVAL_K
        doc_type = doc_type or source_filter
        query_embeddings = self.embedding_function([query])
        dense_query = np.asarray(query_embeddings['dense'][0], dtype=np.float32)
        sparse_row = query_embeddings['sparse'][[0]]
        sparse_query = {int(i): float(v) for i, v in zip(sparse_row.indices, sparse_row.data)}

        expr = self._build_filter(doc_type=doc_type, std_no=std_no, current_only=current_only)
        dense_req = AnnSearchRequest(
            data=[dense_query], anns_field='dense_vector',
            param={'metric_type': 'IP', 'params': {'nprobe': 10}}, limit=k, expr=expr)
        sparse_req = AnnSearchRequest(
            data=[sparse_query], anns_field='sparse_vector',
            param={'metric_type': 'IP', 'params': {}}, limit=k, expr=expr)
        # 融合权重来自配置(评测集网格搜索定值), 不再写死
        ranker = WeightedRanker(conf.DENSE_WEIGHT, conf.SPARSE_WEIGHT)
        results = self.client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_req, sparse_req],
            ranker=ranker,
            limit=k,
            output_fields=OUTPUT_FIELDS,
        )[0]

        sub_chunks = [self._doc_from_hit(hit['entity']) for hit in results]
        parent_docs = self._get_unique_parent_docs(sub_chunks)
        self.logger.info(f'混合检索: 子块 {len(sub_chunks)} -> 去重父块 {len(parent_docs)}')

        # 没有比较对象时不精排: 直接返回, 省掉交叉编码器的开销
        if len(parent_docs) < conf.RERANK_SKIP_LT or self.reranker is None:
            return parent_docs[:conf.CANDIDATE_M]

        pairs = [[query, doc.page_content] for doc in parent_docs]
        scores = [float(s) for s in self.reranker.predict(pairs)]
        # bge-reranker 的 CrossEncoder 已带 sigmoid 激活, 输出就是 0~1 概率;
        # 只有拿到未激活的 logits(存在越界值)时才补一次 sigmoid, 否则二次压缩会把区分度抹平.
        if scores and (max(scores) > 1.0 or min(scores) < 0.0):
            scores = [1 / (1 + np.exp(-s)) for s in scores]
        for score, doc in zip(scores, parent_docs):
            doc.metadata['rerank_score'] = float(score)
        ranked = [doc for _, doc in sorted(zip(scores, parent_docs), key=lambda x: x[0], reverse=True)]
        return ranked[:conf.CANDIDATE_M]

    def _get_unique_parent_docs(self, sub_chunks):
        """按 parent_id 去重: 同一父块的多个子块只保留一次, 并保留最高 rerank 依据."""
        seen, unique_docs = {}, []
        for chunk in sub_chunks:
            parent_id = chunk.metadata.get('parent_id') or chunk.page_content[:64]
            if parent_id in seen:
                continue
            seen[parent_id] = True
            unique_docs.append(Document(
                page_content=chunk.metadata.get('parent_content') or chunk.page_content,
                metadata=dict(chunk.metadata),
            ))
        return unique_docs

    # todo 5. 条文号直锁: 标准号 + 条文号精确查询
    def search_exact_clause(self, std_no, clause_no, limit=3):
        """
        按"标准号 + 条文号"直接取条文, 给策略选择器的规则兜底用.
        精确锚点查询不需要向量检索, 也不该被 HyDE 改写带偏.
        """
        expr = f'std_no == "{_escape(std_no)}" and clause_no == "{_escape(clause_no)}"'
        try:
            hits = self.client.query(
                collection_name=self.collection_name, filter=expr,
                output_fields=OUTPUT_FIELDS, limit=limit)
        except Exception as e:
            self.logger.error(f'条文直锁查询失败: {e}')
            return []
        docs = [self._doc_from_hit(h) for h in hits]
        return self._get_unique_parent_docs(docs)[:limit]

    def _doc_from_hit(self, hit):
        return Document(
            page_content=hit.get('parent_content') or hit.get('text', ''),
            metadata={
                'parent_id': hit.get('parent_id', ''),
                'text': hit.get('text', ''),
                'std_no': hit.get('std_no', ''),
                'clause_no': hit.get('clause_no', ''),
                'doc_type': hit.get('doc_type', ''),
                'std_status': hit.get('std_status', ''),
                'effective_date': hit.get('effective_date', ''),
                'is_mandatory': hit.get('is_mandatory', False),
                'content_type': hit.get('content_type', 'text'),
                'source': hit.get('source', ''),
                'timestamp': hit.get('timestamp', ''),
            },
        )


if __name__ == '__main__':
    # 仅测试连接与集合状态, 不加载模型
    store = VectorStore(load_models=False)
    print('collection:', store.collection_name, 'count:', store.count())
