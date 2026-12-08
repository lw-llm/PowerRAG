# 该脚本用于: 离线评测(PowerRAG).
# 指标分两层:
#   A. 领域指标(确定性, 不依赖裁判模型): 条文引用准确率 / 强条召回率 / 版本正确率 / 单位合规率 / 拒答正确率;
#   B. RAGAS 四指标(可选 --ragas): faithfulness / answer_relevancy / context_precision / context_recall,
#      需要可用的裁判 LLM 与 embedding, 失败时跳过并说明原因, 不影响 A 的结果.
# 用法:
#   python evaluation/build_eval_set.py
#   python evaluation/run_eval.py                 # 只跑领域指标
#   python evaluation/run_eval.py --ragas         # 追加 RAGAS
#   python evaluation/run_eval.py --limit 20      # 先小样本试跑

import argparse
import json
import math
import os
import sys
import time

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from base.config import config as conf
from rag_qa.core.citation import check_units
from power_qa import PowerQASystem, REFUSAL_TEXT

EVAL_SET = os.path.join(_PROJECT_ROOT, 'evaluation', 'power_eval_set.jsonl')
REPORT_JSON = os.path.join(_PROJECT_ROOT, 'evaluation', 'report.json')
REPORT_MD = os.path.join(_PROJECT_ROOT, 'evaluation', 'report.md')


def load_eval_set(limit=None):
    items = []
    with open(EVAL_SET, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items[:limit] if limit else items


def citation_hit(item, result):
    """答案或来源里是否同时出现期望的标准号与条文号."""
    std_no, clause_no = item['expected_std'], item['expected_clause']
    if not std_no or not clause_no:
        return False
    for source in result.get('sources', []):
        citation = source.get('citation', '') or ''
        if std_no in citation and clause_no in citation:
            return True
    answer = result.get('answer', '') or ''
    return std_no in answer and clause_no in answer


def is_refused(result):
    """三类都算拒答: 条文缺口拒答、边界拒答、版本拒答.

    注意: 正常答案末尾可能带"规范库未覆盖该条文..."的边界提示,
    因此只认“答案以拒答语开头”, 不能全篇包含即判拒答.
    """
    if result.get('strategy') in ('版本拒答', '边界拒答', '澄清'):
        return True
    answer = (result.get('answer') or '').strip()
    return answer.startswith(REFUSAL_TEXT) or result.get('need_pending') is True


def compute_metrics(rows):
    """从已保存的 rows 计算领域指标(可复用缓存结果, 不重复调模型)."""
    positives = [r for r in rows if not r['item']['should_refuse']]
    negatives = [r for r in rows if r['item']['should_refuse']]
    with_expect = [r for r in positives if r['item']['expected_std'] and r['item']['expected_clause']]

    cite_hits = [r for r in with_expect if citation_hit(r['item'], r['result'])]
    mandatory = [r for r in positives if r['item'].get('expected_mandatory')]
    mandatory_hits = [r for r in mandatory
                      if any(s.get('is_mandatory') for s in r['result']['sources'])]
    with_sources = [r for r in rows if r['result']['sources']]
    version_ok = [r for r in with_sources
                  if all(s.get('std_status') in ('', 'current') for s in r['result']['sources'])]
    unit_ok = [r for r in rows if not check_units(r['result']['answer'])]
    refused_neg = [r for r in negatives if is_refused(r['result'])]
    answered_pos = [r for r in positives if not is_refused(r['result'])]

    def ratio(a, b):
        return round(len(a) / b, 4) if b else None

    return {
        '样本数': len(rows),
        '条文引用准确率': ratio(cite_hits, len(with_expect)),
        '强条召回率': ratio(mandatory_hits, len(mandatory)),
        '版本正确率': ratio(version_ok, len(with_sources)),
        '单位合规率': ratio(unit_ok, len(rows)),
        '拒答正确率': ratio(refused_neg + answered_pos, len(rows)),
        '负样本拒答率': ratio(refused_neg, len(negatives)),
        '正样本作答率': ratio(answered_pos, len(positives)),
        '拒答样本数': len(negatives),
        '引用样本数': len(with_expect),
        '强条样本数': len(mandatory),
        '平均耗时(s)': round(sum(r['result']['elapsed'] or 0 for r in rows) / max(len(rows), 1), 3),
    }


def run(items):
    qa = PowerQASystem(auto_init=True)
    rows = []
    start = time.time()
    for index, item in enumerate(items, 1):
        # 评测只读: 不能把负样本/缺口样本写进生产会话与补录表
        result = qa.answer(item['question'], use_cache=False, persist=False)
        rows.append({'item': item, 'result': {
            'answer': result.get('answer', ''),
            'sources': result.get('sources', []),
            'contexts': result.get('contexts', []),
            'confidence': result.get('confidence'),
            'strategy': result.get('strategy'),
            'intent': result.get('intent'),
            'citation_ok': result.get('citation_ok'),
            'need_pending': result.get('need_pending'),
            'elapsed': result.get('elapsed'),
        }})
        print(f"[{index}/{len(items)}] {item['type']} | {result.get('strategy')} | "
              f"conf={result.get('confidence')} | {item['question'][:40]}")
    print(f'推理完成, 耗时 {time.time() - start:.1f}s')

    # ---- A. 领域指标 ----
    metrics = compute_metrics(rows)

    return metrics, rows, qa


def run_ragas(rows, embedding_function=None):
    """RAGAS 四指标: 只对"有召回上下文"的样本计算.

    默认复用项目已加载的 BGE-M3 做评测嵌入, 规避 DashScope embedding 免费额度耗尽;
    裁判模型走 config.ini 的 ragas_judge_model(默认 deepseek-v4.1-flash).
    """
    try:
        from langchain_core.embeddings import Embeddings
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas import EvaluationDataset, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (AnswerRelevancy, Faithfulness, LLMContextPrecisionWithReference,
                                   LLMContextRecall)
    except Exception as e:
        print(f'RAGAS 依赖不完整, 跳过: {e}')
        return None, 0

    usable = [r for r in rows if r['result']['contexts'] and not r['item']['should_refuse']]
    if not usable:
        print('没有带上下文的样本, 跳过 RAGAS')
        return None, 0

    class BgeM3Embeddings(Embeddings):
        def __init__(self, fn):
            self.fn = fn

        def embed_documents(self, texts):
            return [[float(x) for x in vec] for vec in self.fn(list(texts))['dense']]

        def embed_query(self, text):
            return [float(x) for x in self.fn([text])['dense'][0]]

    judge = ChatOpenAI(model=conf.RAGAS_JUDGE_MODEL, api_key=conf.DASHSCOPE_API_KEY,
                       base_url=conf.DASHSCOPE_BASE_URL, temperature=0.0, max_tokens=4096,
                       extra_body={'enable_thinking': False})
    if embedding_function is not None:
        embeddings = BgeM3Embeddings(embedding_function)
    else:
        embeddings = OpenAIEmbeddings(model='text-embedding-v3', api_key=conf.DASHSCOPE_API_KEY,
                                      base_url=conf.DASHSCOPE_BASE_URL,
                                      check_embedding_ctx_length=False)
    dataset = EvaluationDataset.from_list([{
        'user_input': r['item']['question'],
        'response': r['result']['answer'],
        'retrieved_contexts': r['result']['contexts'],
        'reference': r['item'].get('reference') or r['result']['answer'],
    } for r in usable])
    try:
        result = evaluate(
            dataset=dataset,
            metrics=[Faithfulness(), AnswerRelevancy(strictness=1),
                     LLMContextPrecisionWithReference(), LLMContextRecall()],
            llm=LangchainLLMWrapper(judge),
            embeddings=LangchainEmbeddingsWrapper(embeddings),
            raise_exceptions=False,
        )
        df = result.to_pandas()
        scores = {}
        for col in ('faithfulness', 'answer_relevancy',
                    'llm_context_precision_with_reference', 'context_recall'):
            if col in df.columns:
                value = float(df[col].mean())
                scores[col] = None if math.isnan(value) else round(value, 4)
        print(f'RAGAS 完成: {len(usable)} 条, 裁判={conf.RAGAS_JUDGE_MODEL}')
        return scores, len(usable)
    except Exception as e:
        print(f'RAGAS 评测失败, 跳过: {e}')
        return None, 0


def write_report(metrics, ragas_scores, rows, ragas_sample_size=0):
    os.makedirs(os.path.dirname(REPORT_JSON), exist_ok=True)
    with open(REPORT_JSON, 'w', encoding='utf-8') as f:
        json.dump({'domain_metrics': metrics, 'ragas': ragas_scores,
                   'ragas_sample_size': ragas_sample_size,
                   'details': rows}, f, ensure_ascii=False, indent=2)

    lines = ['# PowerRAG 评测报告', '', f'- 库版本: {conf.LIBRARY_VERSION}',
             f'- 集合: {conf.MILVUS_COLLECTION_NAME}',
             f'- 样本数: {metrics["样本数"]}', '', '## 领域指标', '',
             '| 指标 | 数值 |', '| --- | --- |']
    for key, value in metrics.items():
        lines.append(f'| {key} | {value} |')
    if ragas_scores:
        labels = {
            'faithfulness': '忠实度',
            'answer_relevancy': '答案相关性',
            'llm_context_precision_with_reference': '上下文精确率',
            'context_recall': '上下文召回率',
        }
        lines += ['', '## RAGAS', '', f'- 裁判模型: {conf.RAGAS_JUDGE_MODEL}',
                  f'- 样本数: {ragas_sample_size}', '', '| 指标 | 数值 |', '| --- | --- |']
        for key, value in ragas_scores.items():
            shown = 'N/A' if value is None else f'{value:.4f}'
            lines.append(f'| {labels.get(key, key)} | {shown} |')
        lines += ['',
                  f'> RAGAS 只统计“有召回上下文的非拒答样本”（本次 {ragas_sample_size} 条），'
                  'FAQ 命中与拒答样本不参与；用于观察生成忠实度，不代表全库泛化。']
    else:
        lines += ['', 'RAGAS 未运行(或裁判模型不可用), 只统计确定性领域指标。']
    lines += ['', '## 说明', '',
              '> 本报告是**演示语料上的链路自洽性验证**：评测集的条文样本由同一份语料生成，',
              '> 引用/版本/单位等指标衡量的是"链路是否按规则工作"，不等同于真实规范全文与真实用户问题上的准确率。',
              '',
              '- 引用准确率按"来源 citation 同时含标准号与条文号"判定;',
              '- 版本正确率要求召回来源全部为现行版本(std_status=current);',
              '- 单位合规率用 citation.check_units 检查裸数字是否缺单位;',
              '- 拒答正确率 = 负样本正确拒答 + 正样本正常作答 的占比。']
    with open(REPORT_MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f'报告已写入 {REPORT_JSON} / {REPORT_MD}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--ragas', action='store_true')
    args = parser.parse_args()

    items = load_eval_set(args.limit)
    metrics, rows, qa = run(items)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    # 先落领域指标, 再跑耗时的 RAGAS; 中途失败也不会丢已有结果
    write_report(metrics, None, rows)

    ragas_scores, ragas_n = None, 0
    if args.ragas:
        embedding_fn = qa.vector_store.embedding_function if qa.vector_store else None
        ragas_scores, ragas_n = run_ragas(rows, embedding_fn)
        if ragas_scores:
            print(json.dumps(ragas_scores, ensure_ascii=False, indent=2))
    write_report(metrics, ragas_scores, rows, ragas_n)
    return 0


if __name__ == '__main__':
    sys.exit(main())
