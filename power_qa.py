# 该脚本用于: PowerRAG 系统门面(双库分流).
# 一次提问的走向:
#   缓存(库版本 + 查询哈希) -> FAQ 精确匹配(BM25L) -> 意图分类 -> 条文检索增强生成.
# 把"最贵的那条路"(检索+生成)留给最需要的问题; FAQ 命中零 Token、毫秒级返回.
# 依赖缺失时的降级策略:
#   Redis 不可用   -> 不缓存, 照常问答;
#   MySQL 不可用   -> FAQ 回退本地 CSV, 会话历史不落库;
#   Milvus 不可用  -> 条文问答明确报错, FAQ 与通用概念仍可用.

import os
import sys
import threading
import time

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from openai import OpenAI

from base.config import config as conf
from base.logger import new_trace_id, logger
from mysql_qa import BM25Search, MySQLClient, RedisClient
from rag_qa import RAGSystem, VectorStore
from rag_qa.core.citation import extract_citations

REFUSAL_TEXT = '规范库未覆盖该条文，请核对现行版本或咨询专业负责人。'


class PowerQASystem:
    def __init__(self, auto_init=False):
        self.config = conf
        self.logger = logger
        self.mysql_client = None
        self.redis_client = None
        self.vector_store = None
        self.bm25_search = None
        self.rag_system = None
        self.llm_client = None
        self.status = {
            'ready': False, 'error': '', 'mysql': False, 'redis': False,
            'milvus': False, 'models': False,
        }
        self._lock = threading.Lock()
        if auto_init:
            self.initialize()

    # todo 1. 初始化(懒加载): 模型加载很重, 不放在模块导入时
    def initialize(self):
        with self._lock:
            if self.status['ready']:
                return self.status
            errors = []

            # 1. MySQL: FAQ 与会话历史
            try:
                self.mysql_client = MySQLClient()
                self.mysql_client.ensure_tables()
                self.status['mysql'] = True
            except Exception as e:
                errors.append(f'MySQL: {e}')
                self.logger.error(f'MySQL 初始化失败, 降级运行: {e}')

            # 2. Redis: 缓存
            try:
                self.redis_client = RedisClient()
                self.status['redis'] = True
            except Exception as e:
                errors.append(f'Redis: {e}')
                self.logger.error(f'Redis 初始化失败, 关闭缓存: {e}')

            # 3. FAQ 检索: MySQL 不可用时自动回退 CSV
            try:
                self.bm25_search = BM25Search(self.redis_client, self.mysql_client)
            except Exception as e:
                errors.append(f'FAQ: {e}')
                self.logger.error(f'FAQ 初始化失败: {e}')

            # 4. LLM 客户端
            try:
                self.llm_client = OpenAI(
                    api_key=self.config.DASHSCOPE_API_KEY,
                    base_url=self.config.DASHSCOPE_BASE_URL,
                    timeout=60,
                )
            except Exception as e:
                errors.append(f'LLM: {e}')
                self.logger.error(f'LLM 客户端初始化失败: {e}')

            # 5. 向量库与本地模型(最重的一步)
            try:
                self.vector_store = VectorStore()
                self.status['milvus'] = True
                self.status['models'] = True
            except Exception as e:
                errors.append(f'Milvus/模型: {e}')
                self.logger.error(f'向量库初始化失败, 条文检索不可用: {e}')

            # 6. RAG 链路: 即使向量库不可用也建起来, 便于 FAQ/概念问答继续工作
            if self.llm_client is not None:
                try:
                    self.rag_system = RAGSystem(
                        self.vector_store, self.call_llm,
                        use_classifier_model=self.status['models'])
                except Exception as e:
                    errors.append(f'RAG: {e}')
                    self.logger.error(f'RAG 链路初始化失败: {e}')

            self.status['ready'] = self.rag_system is not None
            self.status['error'] = '; '.join(errors)
            self.logger.info(f'PowerRAG 初始化完成: {self.status}')
            return self.status

    def ensure_ready(self):
        if not self.status['ready']:
            self.initialize()
        return self.status

    # todo 2. LLM 调用(流式, 供 RAGSystem 使用)
    def call_llm(self, prompt):
        if self.llm_client is None:
            raise RuntimeError('LLM 客户端不可用')
        completion = self.llm_client.chat.completions.create(
            model=self.config.LLM_MODEL,
            messages=[
                {'role': 'system',
                 'content': '你是电力设计院的规范问答助手，严格依据给定条文回答，不编造标准号和条文号。'},
                {'role': 'user', 'content': prompt},
            ],
            temperature=0.1,
            max_tokens=self.config.LLM_MAX_TOKENS,
            extra_body={'enable_thinking': self.config.LLM_ENABLE_THINKING},
            stream=True,
        )
        for chunk in completion:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    # todo 3. 辅助
    def _history(self, session_id):
        if not session_id or self.mysql_client is None:
            return []
        try:
            return self.mysql_client.fetch_recent_history(session_id, limit=5)
        except Exception as e:
            self.logger.error(f'读取会话历史失败: {e}')
            return []

    def _faq_sources(self, hit):
        return [{
            'std_no': hit.get('std_no', ''),
            'clause_no': hit.get('clause_no', ''),
            'doc_title': 'FAQ 标准答案',
            'doc_type': hit.get('doc_type', ''),
            'source': f"FAQ: {hit.get('question', '')[:40]}",
            'is_mandatory': False,
            'std_status': 'current',
            'effective_date': '',
            'citation': (f"{hit['std_no']} 第{hit['clause_no']}条" if hit.get('std_no') and hit.get('clause_no')
                         else 'FAQ 收录答案'),
        }]

    def _cache_payload(self, end_event):
        keys = ['answer', 'citations', 'sources', 'confidence', 'intent', 'strategy',
                'citation_ok', 'appended', 'need_pending']
        return {k: end_event.get(k) for k in keys}

    # todo 4. 流式问答(主入口)
    def stream(self, query, doc_type=None, session_id=None, use_cache=True, persist=True):
        """
        产出事件流, 与 RAGSystem.stream_answer 的事件格式一致.
        :param persist: 是否落库会话历史与补录待办; 离线评测必须传 False.
        """
        new_trace_id()
        start = time.time()
        query = (query or '').strip()
        if not query:
            yield {'type': 'end', 'answer': '请输入问题。', 'citations': [], 'sources': [],
                   'confidence': 0.0, 'intent': '', 'strategy': '', 'need_pending': False,
                   'citation_ok': True, 'appended': '', 'elapsed': 0.0}
            return

        status = self.ensure_ready()
        if self.rag_system is None:
            yield {'type': 'token', 'content': f'系统初始化失败：{status["error"]}'}
            yield {'type': 'end', 'answer': f'系统初始化失败：{status["error"]}', 'citations': [],
                   'sources': [], 'confidence': 0.0, 'intent': '', 'strategy': '',
                   'need_pending': False, 'citation_ok': False, 'appended': '', 'elapsed': 0.0}
            return

        history = self._history(session_id)

        # 1. 缓存: 多轮对话不缓存(历史不同, 答案可能不同); 键里带库版本
        if use_cache and self.redis_client is not None and not history:
            cached = self.redis_client.get_answer(query, doc_type or '')
            if cached:
                yield {'type': 'meta', 'intent': cached.get('intent', ''), 'strategy': cached.get('strategy', ''),
                       'locked': False, 'cached': True}
                yield {'type': 'token', 'content': cached.get('answer', '')}
                end = dict(cached)
                end.update({'type': 'end', 'elapsed': round(time.time() - start, 3), 'cached': True})
                yield end
                return

        # 2. FAQ 精确匹配
        if self.bm25_search is not None:
            hit = self.bm25_search.search_faq(query, doc_type=doc_type)
            if hit:
                answer = hit['answer']
                end_event = {
                    'type': 'end', 'answer': answer, 'appended': '', 'citations': extract_citations(answer),
                    'sources': self._faq_sources(hit), 'confidence': hit['confidence'],
                    'intent': '项目专属问题', 'strategy': 'FAQ 精确匹配', 'need_pending': False,
                    'citation_ok': True, 'elapsed': round(time.time() - start, 3),
                }
                yield {'type': 'meta', 'intent': '项目专属问题', 'strategy': 'FAQ 精确匹配',
                       'locked': False, 'source': 'faq'}
                yield {'type': 'token', 'content': answer}
                if persist:
                    self._persist(session_id, query, end_event)
                if use_cache and self.redis_client is not None:
                    self.redis_client.set_answer(query, self._cache_payload(end_event), doc_type or '')
                yield end_event
                return

        # 3. 条文知识库(或通用概念直答)
        if self.vector_store is None:
            answer = (f'{REFUSAL_TEXT}\n（说明：向量库未连接，当前只能回答 FAQ 与通用概念问题，'
                      f'请联系管理员检查 Milvus 服务。）')
            yield {'type': 'token', 'content': answer}
            end_event = {'type': 'end', 'answer': answer, 'citations': [], 'sources': [],
                         'confidence': 0.0, 'intent': '', 'strategy': '降级',
                         'need_pending': False, 'citation_ok': False, 'appended': '',
                         'elapsed': round(time.time() - start, 3)}
            if persist:
                self._persist(session_id, query, end_event)
            yield end_event
            return

        end_event = None
        for event in self.rag_system.stream_answer(query, doc_type=doc_type, history=history):
            if event['type'] == 'end':
                end_event = event
            yield event

        if end_event:
            if persist:
                self._persist(session_id, query, end_event)
            if use_cache and self.redis_client is not None and not history and end_event.get('citation_ok'):
                self.redis_client.set_answer(query, self._cache_payload(end_event), doc_type or '')

    def answer(self, query, doc_type=None, session_id=None, use_cache=True, persist=True):
        """非流式封装, 返回完整结果. 离线评测传 persist=False, 不写会话与补录."""
        result = {'answer': '', 'citations': [], 'sources': [], 'confidence': 0.0,
                  'intent': '', 'strategy': '', 'need_pending': False, 'citation_ok': False,
                  'appended': '', 'elapsed': 0.0}
        for event in self.stream(query, doc_type=doc_type, session_id=session_id,
                                 use_cache=use_cache, persist=persist):
            if event['type'] == 'end':
                result.update(event)
        result.pop('type', None)
        return result

    # todo 5. 落库: 会话历史 + 补录待办
    def _persist(self, session_id, query, end_event):
        if self.mysql_client is None:
            return
        try:
            if session_id:
                self.mysql_client.append_conversation(
                    session_id, query, end_event.get('answer', ''),
                    citations=str(end_event.get('citations', [])),
                    strategy=end_event.get('strategy', ''),
                    confidence=end_event.get('confidence'),
                )
            if end_event.get('need_pending'):
                self.mysql_client.add_pending_clause(
                    query, reason=f"confidence={end_event.get('confidence', 0)}")
        except Exception as e:
            self.logger.error(f'会话/待办落库失败: {e}')

    # todo 6. 对外能力: 历史/清理/反馈/待办
    def get_history(self, session_id):
        return self._history(session_id) if session_id else []

    def clear_history(self, session_id):
        if self.mysql_client is None:
            return False
        try:
            return self.mysql_client.clear_history(session_id)
        except Exception as e:
            self.logger.error(f'清除历史失败: {e}')
            return False

    def feedback(self, session_id, question, answer, reason=''):
        if self.mysql_client is None:
            return False
        try:
            self.mysql_client.add_feedback(session_id, question, answer, reason)
            return True
        except Exception as e:
            self.logger.error(f'反馈落库失败: {e}')
            return False

    def list_pending(self, limit=50):
        if self.mysql_client is None:
            return []
        try:
            return self.mysql_client.list_pending_clause(limit)
        except Exception as e:
            self.logger.error(f'读取补录待办失败: {e}')
            return []

    def list_faq(self, limit=50):
        if self.mysql_client is None:
            return []
        try:
            return self.mysql_client.list_faq(limit)
        except Exception as e:
            self.logger.error(f'读取 FAQ 失败: {e}')
            return []

    # todo 7. 入库
    def ingest(self, path=None, doc_type='spec', rebuild=False):
        """
        资料入库: 解析 -> 条文定界 -> 父子块 -> 向量化 -> Milvus.
        :param path: 文件或目录, 为空则处理 data/power_data 下所有类型
        :param doc_type: 资料类型(spec/manual/standard/note)
        :param rebuild: 是否重建集合(换库版本时用)
        :return: dict(文件/子块/写入条数)
        """
        from rag_qa.core.document_processor import process_all_data, process_documents, process_file

        if rebuild:
            self.vector_store = VectorStore(recreate=True)
        if self.vector_store is None:
            self.vector_store = VectorStore()

        if path:
            if os.path.isdir(path):
                chunks = process_documents(path, doc_type=doc_type)
            else:
                chunks = process_file(path, doc_type=doc_type)
        else:
            chunks, _ = process_all_data()
        written = self.vector_store.add_documents(chunks)
        return {'chunks': len(chunks), 'written': written, 'collection': self.vector_store.collection_name}

    # todo 8. 健康自检(不加载模型, 只看依赖可达性)
    def health(self):
        import socket

        def tcp_ok(host, port):
            try:
                with socket.create_connection((host, int(port)), timeout=1):
                    return True
            except Exception:
                return False

        mysql_ok = bool(self.mysql_client and self.mysql_client.ping()) or \
            tcp_ok(self.config.MYSQL_HOST, 3306)
        redis_ok = bool(self.redis_client and self.redis_client.ping()) or \
            tcp_ok(self.config.REDIS_HOST, self.config.REDIS_PORT)
        milvus_ok = bool(self.vector_store) or tcp_ok(self.config.MILVUS_HOST, self.config.MILVUS_PORT)
        return {
            'status': 'ok' if (mysql_ok and redis_ok and milvus_ok) else 'degraded',
            'system_ready': self.status['ready'],
            'dependencies': {
                'mysql': mysql_ok,
                'redis': redis_ok,
                'milvus': milvus_ok,
                'models': self.status['models'],
            },
            'library_version': self.config.LIBRARY_VERSION,
            'collection': self.config.MILVUS_COLLECTION_NAME,
            'error': self.status['error'],
        }


if __name__ == '__main__':
    qa = PowerQASystem(auto_init=True)
    for q in ['25平方铜芯电缆空气中载流量是多少', '什么是集肤效应']:
        print(q)
        for e in qa.stream(q):
            if e['type'] == 'end':
                print('  answer:', e['answer'][:120], '| conf:', e.get('confidence'), '| strategy:',
                      e.get('strategy'))
