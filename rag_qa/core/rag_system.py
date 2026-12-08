# 该脚本用于: RAG 核心链路(PowerRAG 版).
# 一次提问的完整处理:
#   意图分类 -> 检索策略(白名单+条文号直锁) -> 混合召回 -> 父块去重/精排
#   -> 低置信拒答(写入补录待办) -> 强制引用生成 -> 引用/版本/强条/单位后校验.
# 与 EduRAG 的差异集中在: 条文级上下文、版本过滤、引用校验、拒答策略四件事上.

import os
import re
import sys
import time

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from langchain_core.documents import Document

from base.config import config as conf
from base.logger import logger
from rag_qa.core.citation import format_citation, post_process
from rag_qa.core.prompts import RAGPrompts
from rag_qa.core.query_classifier import (LABEL_AMBIGUOUS, LABEL_GENERAL, LABEL_PROJECT,
                                          QueryClassifier)
from rag_qa.core.standards import (CLAUSE_NO_PATTERN, STD_NO_PATTERN, describe_version,
                                   find_standard, get_standard, is_mandatory_clause, normalize_std_no)
from rag_qa.core.strategy_selector import (STRATEGY_BACKTRACK, STRATEGY_DIRECT, STRATEGY_HYDE,
                                           STRATEGY_SUBQUERY, StrategySelector)

REFUSAL_TEXT = '规范库未覆盖该条文，请核对现行版本或咨询专业负责人。'
CLARIFY_TEXT = ('为了给你准确的依据，请补充一句：你要查的是哪部标准（或哪个电压等级/设备）的条文，'
                '还是只需要通用概念解释？')
# 结论性参数不在系统边界内: 方案明确"只给条文依据, 不给截面/整定/容量等结论"
BOUNDARY_TEXT = ('本系统只提供规范条文依据，不提供造价、报价、实测值、设备选型结论等结论性参数；'
                 '此类问题请咨询专业负责人核定。')
OUT_OF_SCOPE_PATTERN = re.compile(
    r'造价|概算|预算|报价|多少钱|价格|工资|补贴|政策|实测值|实测数据|结论|推荐|'
    r'选型.*还是|(选|选择).{0,12}还是|型号.*还是|'
    # 域外话题门禁: 生活/IT/天气/金融/医疗等, 避免分类模型过度自信把闲聊带进概念直答
    r'红烧肉|菜谱|做饭|美食|餐厅|川菜|Excel|Word|PPT|Python|Java|Docker|代码|编程|算法|'
    r'天气|下雨|气温|股票|股市|股价|大盘|涨停|跌停|涨吗|跌吗|基金|铜价|金价|'
    r'失业|社保|公积金|劳动合同|租房|简历|面试|投资|'
    r'体检|挂号|医院|转氨酶|写一首|写诗|作诗|翻译')
MANDATORY_QUERY_PATTERN = re.compile(r'强条|强制性条文|强制条文|强制性标准')


class RAGSystem:
    def __init__(self, vector_store, llm, classifier=None, use_classifier_model=True):
        """
        :param vector_store: 向量库对象, 需实现 hybrid_search_with_rerank / search_exact_clause
        :param llm: LLM 调用函数, 返回字符串或逐 token 的生成器
        :param classifier: 意图分类器, 默认新建
        """
        self.vector_store = vector_store
        self.llm = llm
        self.classifier = classifier or QueryClassifier(use_model=use_classifier_model)
        self.strategy_selector = StrategySelector()
        self.rag_prompt = RAGPrompts.rag_prompt()
        self.concept_prompt = RAGPrompts.concept_prompt()
        self.hyde_prompt = RAGPrompts.hyde_prompt()
        self.subquery_prompt = RAGPrompts.subquery_prompt()
        self.backtrack_prompt = RAGPrompts.backtracking_prompt()

    # todo 1. LLM 流式适配: 兼容"返回字符串"和"返回生成器"两种实现
    def _stream_llm(self, prompt):
        result = self.llm(prompt)
        if isinstance(result, str):
            yield result
            return
        for token in result:
            if token:
                yield token

    # todo 2. 四种检索策略
    def _retrieve_direct(self, query, doc_type=None, std_no=None):
        return self.vector_store.hybrid_search_with_rerank(
            query, k=conf.RETRIEVAL_K, doc_type=doc_type, std_no=std_no)

    def _retrieve_with_hyde(self, query, doc_type=None):
        logger.info(f'HyDE 检索: {query[:40]}')
        try:
            hypothesis = ''.join(self._stream_llm(self.hyde_prompt.format(query=query))).strip()
            logger.info(f'HyDE 假设条文: {hypothesis[:80]}')
            return self.vector_store.hybrid_search_with_rerank(
                hypothesis, k=conf.RETRIEVAL_K, doc_type=doc_type)
        except Exception as e:
            logger.error(f'HyDE 检索失败, 回退直接检索: {e}')
            return self._retrieve_direct(query, doc_type)

    def _retrieve_with_subqueries(self, query, doc_type=None):
        logger.info(f'子查询检索: {query[:40]}')
        try:
            text = ''.join(self._stream_llm(self.subquery_prompt.format(query=query))).strip()
            subqueries = [line.strip(' -*0123456789.、') for line in text.splitlines() if line.strip()]
            subqueries = [q for q in subqueries if q][:4]
            logger.info(f'子查询: {subqueries}')
            if not subqueries:
                return self._retrieve_direct(query, doc_type)
            all_docs = []
            for sub_query in subqueries:
                all_docs.extend(self.vector_store.hybrid_search_with_rerank(
                    sub_query, k=conf.RETRIEVAL_K, doc_type=doc_type))
            return self._dedupe(all_docs)
        except Exception as e:
            logger.error(f'子查询检索失败, 回退直接检索: {e}')
            return self._retrieve_direct(query, doc_type)

    def _retrieve_with_backtracking(self, query, doc_type=None):
        logger.info(f'回溯检索: {query[:40]}')
        try:
            simplified = ''.join(self._stream_llm(self.backtrack_prompt.format(query=query))).strip()
            logger.info(f'回溯问题: {simplified[:80]}')
            return self.vector_store.hybrid_search_with_rerank(
                simplified or query, k=conf.RETRIEVAL_K, doc_type=doc_type)
        except Exception as e:
            logger.error(f'回溯检索失败, 回退直接检索: {e}')
            return self._retrieve_direct(query, doc_type)

    @staticmethod
    def _dedupe(docs):
        seen, unique = set(), []
        for doc in docs:
            key = doc.metadata.get('parent_id') or doc.page_content[:64]
            if key in seen:
                continue
            seen.add(key)
            unique.append(doc)
        return unique

    # todo 3. 条文直锁: "标准号 + 条文号" 直接取条文, 不走向量、不被 HyDE 改写
    @staticmethod
    def _parse_clause_lock(query):
        std_match = STD_NO_PATTERN.search(query or '')
        clause_match = CLAUSE_NO_PATTERN.search(query or '')
        std_no = normalize_std_no(std_match.group(0)) if std_match else ''
        clause_no = clause_match.group(1) if clause_match else ''
        return std_no, clause_no

    def retrieve(self, query, doc_type=None, strategy=None):
        """
        检索入口.
        :return: (docs, trace dict)
        """
        trace = {'strategy': strategy or '', 'locked': False, 'candidates': 0}
        std_no, clause_no = self._parse_clause_lock(query)
        if std_no and clause_no:
            docs = self.vector_store.search_exact_clause(std_no, clause_no)
            if docs:
                trace.update(strategy=STRATEGY_DIRECT, locked=True, candidates=len(docs))
                logger.info(f'条文直锁命中: {std_no} 第{clause_no}条')
                return docs[:conf.CANDIDATE_M], trace
            # 点名了标准号与条文号却查不到: 直接拒答, 不用语义检索"凑"一条相近条文
            logger.info(f'条文直锁未命中: {std_no} 第{clause_no}条, 转拒答')
            trace.update(strategy='条文直锁(未命中)', locked=True, candidates=0)
            return [], trace

        if not strategy:
            decision = self.strategy_selector.select(query)
            strategy = decision['strategy']
            trace.update(strategy=strategy, locked=decision.get('locked', False))

        if strategy == STRATEGY_HYDE:
            docs = self._retrieve_with_hyde(query, doc_type)
        elif strategy == STRATEGY_SUBQUERY:
            docs = self._retrieve_with_subqueries(query, doc_type)
        elif strategy == STRATEGY_BACKTRACK:
            docs = self._retrieve_with_backtracking(query, doc_type)
        else:
            docs = self._retrieve_direct(query, doc_type, std_no=std_no)

        docs = self._dedupe(docs)[:conf.CANDIDATE_M]
        trace['candidates'] = len(docs)
        return docs, trace

    # todo 4. 上下文拼装: 每条都带引用头, 方便模型照抄引用格式
    @staticmethod
    def _format_context(docs):
        blocks = []
        for index, doc in enumerate(docs, 1):
            meta = doc.metadata
            tags = [meta.get('doc_type', '')]
            if meta.get('std_status') == 'superseded':
                tags.append('已废止')
            if meta.get('is_mandatory'):
                tags.append('强制性条文')
            header = f"[{index}] {format_citation(meta)}｜{'/'.join(t for t in tags if t)}"
            blocks.append(f"{header}\n{doc.page_content}")
        return '\n\n'.join(blocks)

    @staticmethod
    def _format_history(history):
        if not history:
            return ''
        lines = []
        for item in history[-5:]:
            if isinstance(item, dict) and item.get('question'):
                lines.append(f"Q: {item['question']}\nA: {item.get('answer', '')}")
        return '\n'.join(lines)

    @staticmethod
    def _confidence(docs, locked=False):
        if locked:
            return 0.99
        scores = [float(d.metadata.get('rerank_score', 0) or 0) for d in docs]
        if not scores:
            return 0.0
        return max(scores)

    def _sources(self, docs):
        sources = []
        for doc in docs:
            meta = doc.metadata
            sources.append({
                'std_no': meta.get('std_no', ''),
                'std_name': '',
                'clause_no': meta.get('clause_no', ''),
                'doc_title': meta.get('doc_title', ''),
                'doc_type': meta.get('doc_type', ''),
                'source': meta.get('source', ''),
                'is_mandatory': bool(meta.get('is_mandatory', False)),
                'std_status': meta.get('std_status', ''),
                'effective_date': meta.get('effective_date', ''),
                'citation': format_citation(meta),
            })
        return sources

    # todo 5. 流式回答: 事件流供 SSE / WebSocket 使用
    def stream_answer(self, query, doc_type=None, history=None):
        """
        产出事件:
          {'type': 'meta', 'intent', 'strategy', 'locked'}
          {'type': 'token', 'content'}
          {'type': 'end', 'answer', 'appended', 'citations', 'sources', 'confidence', ...}
        """
        start = time.time()
        history_text = self._format_history(history)
        decision = self.classifier.predict(query)
        intent = decision['label']
        logger.info(f'意图={intent}({decision["confidence"]:.2f}, {decision["mode"]}), 问题={query[:40]}')
        yield {'type': 'meta', 'intent': intent, 'intent_confidence': decision['confidence'],
               'mode': decision['mode'], 'strategy': '', 'locked': False}

        # 前置校验 1: 点名了作废标准 -> 不引用旧条文, 明确告知替代关系
        std_hint, clause_hint = self._parse_clause_lock(query)
        if std_hint:
            info = get_standard(std_hint)
            if info and info.get('status') == 'superseded':
                text = (f'{std_hint} 已废止，由 {info.get("superseded_by")} 替代。'
                        f'本系统不引用作废版本条文，请按现行版本查询。')
                yield {'type': 'token', 'content': text}
                yield {'type': 'end', 'answer': text, 'appended': '', 'citations': [], 'sources': [],
                       'confidence': 0.0, 'intent': intent, 'strategy': '版本拒答',
                       'need_pending': False, 'citation_ok': True,
                       'elapsed': round(time.time() - start, 3)}
                return

        # 前置校验 1.1: 问“这本规范有哪些强条”时, 直接查标准登记表, 不依赖 OCR 分块
        if MANDATORY_QUERY_PATTERN.search(query) and not clause_hint:
            target_std = std_hint or find_standard(query)
            if not target_std:
                text = '请补充标准号或标准名称（例如“GB 50054-2011”），我再查它的强制性条文。'
                yield {'type': 'token', 'content': text}
                yield {'type': 'end', 'answer': text, 'appended': '', 'citations': [], 'sources': [],
                       'confidence': 0.0, 'intent': intent, 'strategy': '澄清',
                       'need_pending': False, 'citation_ok': True,
                       'elapsed': round(time.time() - start, 3)}
                return
            info = get_standard(target_std)
            if info and info.get('status') == 'superseded':
                text = (f'{target_std} 已废止，由 {info.get("superseded_by")} 替代，'
                        f'不引用旧版强制性条文，请按现行版本查询。')
                yield {'type': 'token', 'content': text}
                yield {'type': 'end', 'answer': text, 'appended': '', 'citations': [], 'sources': [],
                       'confidence': 0.0, 'intent': intent, 'strategy': '版本拒答',
                       'need_pending': False, 'citation_ok': True,
                       'elapsed': round(time.time() - start, 3)}
                return
            clauses = (info or {}).get('mandatory_clauses', [])
            if clauses:
                clause_text = '、'.join(f'第{c}条' for c in clauses)
                text = (f'{target_std} 共有 {len(clauses)} 条强制性条文：{clause_text}，'
                        f'必须严格执行。')
            else:
                text = f'{target_std} 登记表中未记录强制性条文，请以住建部公告原文为准。'
            source = {
                'std_no': target_std,
                'std_name': (info or {}).get('name', ''),
                'clause_no': '',
                'doc_title': '住房和城乡建设部公告',
                'doc_type': 'spec',
                'source': '标准登记表（公告）',
                'is_mandatory': bool(clauses),
                'std_status': (info or {}).get('status', ''),
                'effective_date': (info or {}).get('effective_date', ''),
                'citation': f'{target_std} 公告',
            }
            yield {'type': 'token', 'content': text}
            yield {'type': 'end', 'answer': text, 'appended': '', 'citations': [],
                   'sources': [source], 'confidence': 1.0, 'intent': intent,
                   'strategy': '标准登记表', 'need_pending': False, 'citation_ok': True,
                   'elapsed': round(time.time() - start, 3)}
            return

        # 前置校验 2: 造价/报价/实测值/选型结论等超出系统边界, 不检索也不硬答
        if OUT_OF_SCOPE_PATTERN.search(query):
            yield {'type': 'token', 'content': BOUNDARY_TEXT}
            yield {'type': 'end', 'answer': BOUNDARY_TEXT, 'appended': '', 'citations': [],
                   'sources': [], 'confidence': 0.0, 'intent': intent, 'strategy': '边界拒答',
                   'need_pending': False, 'citation_ok': True,
                   'elapsed': round(time.time() - start, 3)}
            return

        # 情况 A: 边界问题 -> 澄清, 不硬答
        if intent == LABEL_AMBIGUOUS:
            yield {'type': 'token', 'content': CLARIFY_TEXT}
            yield {'type': 'end', 'answer': CLARIFY_TEXT, 'appended': '', 'citations': [],
                   'sources': [], 'confidence': 0.0, 'intent': intent, 'strategy': '澄清',
                   'need_pending': False, 'citation_ok': True,
                   'elapsed': round(time.time() - start, 3)}
            return

        # 情况 B: 通用电气概念 -> 直答, 不检索
        if intent == LABEL_GENERAL:
            prompt = self.concept_prompt.format(history=history_text, question=query)
            parts = []
            try:
                for token in self._stream_llm(prompt):
                    parts.append(token)
                    yield {'type': 'token', 'content': token}
                answer = ''.join(parts).strip()
                citation_ok = True
            except Exception as e:
                logger.error(f'通用概念回答失败: {e}')
                answer = f'抱歉，处理该问题时出错，请稍后重试或联系管理员（{conf.CUSTOMER_SERVICE_PHONE}）。'
                citation_ok = False
                yield {'type': 'token', 'content': answer}
            yield {'type': 'end', 'answer': answer, 'appended': '', 'citations': [],
                   'sources': [], 'confidence': 1.0, 'intent': intent, 'strategy': '直答(不检索)',
                   'need_pending': False, 'citation_ok': citation_ok,
                   'elapsed': round(time.time() - start, 3)}
            return

        # 情况 C: 项目专属问题 -> 检索增强
        docs, trace = self.retrieve(query, doc_type)
        confidence = self._confidence(docs, locked=trace.get('locked', False))
        yield {'type': 'meta', 'intent': intent, 'intent_confidence': decision['confidence'],
               'mode': decision['mode'], 'strategy': trace['strategy'], 'locked': trace['locked']}

        # 低置信/无召回 -> 拒答优先于硬答, 并记补录待办
        if not docs or confidence < conf.RERANK_REJECT_THRESHOLD:
            logger.info(f'拒答: docs={len(docs)}, confidence={confidence:.3f}')
            # 无召回时置信度必须是 0, 否则前端会显示"0.99 置信度 + 拒答"的自相矛盾结果
            confidence = 0.0 if not docs else confidence
            answer = REFUSAL_TEXT
            if docs:
                answer += f'\n\n最接近的条文是 {format_citation(docs[0].metadata)}，但置信度不足，未直接采信。'
            yield {'type': 'token', 'content': answer}
            yield {'type': 'end', 'answer': answer, 'appended': '', 'citations': [], 'sources': self._sources(docs),
                   'confidence': confidence, 'intent': intent, 'strategy': trace['strategy'],
                   'need_pending': True, 'citation_ok': False, 'elapsed': round(time.time() - start, 3)}
            return

        context = self._format_context(docs)
        prompt = self.rag_prompt.format(history=history_text, context=context, question=query)
        parts = []
        try:
            for token in self._stream_llm(prompt):
                parts.append(token)
                yield {'type': 'token', 'content': token}
            raw_answer = ''.join(parts).strip()
        except Exception as e:
            logger.error(f'生成失败, 返回条文原文: {e}')
            fallback = (f'生成服务暂时不可用，先给你条文原文：\n{context}\n'
                        f'如需人工支持请联系 {conf.CUSTOMER_SERVICE_PHONE}。')
            yield {'type': 'token', 'content': fallback}
            yield {'type': 'end', 'answer': fallback, 'appended': '', 'citations': [],
                   'sources': self._sources(docs), 'confidence': confidence, 'intent': intent,
                   'strategy': trace['strategy'], 'need_pending': False, 'citation_ok': True,
                   'elapsed': round(time.time() - start, 3)}
            return

        # 后处理: 补引用块、换版提示、强条标注、单位提示
        final_answer, report = post_process(raw_answer, docs, boundary_note=conf.BOUNDARY_NOTE)
        appended = final_answer[len(raw_answer):].lstrip('\n') if final_answer.startswith(raw_answer) else final_answer

        yield {'type': 'end', 'answer': final_answer, 'appended': appended,
               'citations': report['citations'], 'sources': self._sources(docs),
               'contexts': [d.page_content for d in docs],
               'confidence': confidence, 'intent': intent, 'strategy': trace['strategy'],
               'need_pending': False, 'citation_ok': report['citation_ok'],
               'citation_issues': report['issues'],
               'elapsed': round(time.time() - start, 3)}

    # todo 6. 非流式封装
    def generate_answer(self, query, doc_type=None, history=None):
        """返回完整结果 dict(答案/引用/来源/置信度/策略), 供非流式接口与评测使用."""
        result = {'answer': '', 'citations': [], 'sources': [], 'confidence': 0.0,
                  'intent': '', 'strategy': '', 'need_pending': False, 'citation_ok': False,
                  'appended': '', 'elapsed': 0.0}
        for event in self.stream_answer(query, doc_type=doc_type, history=history):
            if event['type'] == 'end':
                result.update(event)
        result.pop('type', None)
        return result


if __name__ == '__main__':
    # 仅测试分类/策略/上下文拼接, 不连 Milvus: vector_store 传 None 会报错, 这里用桩对象
    class DummyStore:
        def hybrid_search_with_rerank(self, *args, **kwargs):
            return []

        def search_exact_clause(self, *args, **kwargs):
            return []

    rag = RAGSystem(DummyStore(), lambda p: '测试回答', use_classifier_model=False)
    for q in ['什么是集肤效应', '35kV侧要不要设母线PT', '这个方案行不行']:
        print(q, '->', rag.generate_answer(q))
