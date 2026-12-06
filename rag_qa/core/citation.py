# 该脚本用于: 生成结果的引用抽取、校验与后处理.
# 方案要求: 每条结论必须能落到"标准号 + 条文号 + 版本"; 引用强条要单独标注; 不得给结论性参数.
# 这里不依赖模型自觉, 而是在生成后用规则再校验一遍:
#   1. 答案里没有引用 -> 自动补"依据"块, 并标记 citation_ok=False;
#   2. 引用了上下文里不存在的条文 -> 标为可疑引用;
#   3. 引用了作废版本 -> 追加换版提示;
#   4. 引用了强制性条文但没标注 -> 自动补标注;
#   5. 数值答案缺单位 -> 记入单位合规问题(用于领域指标统计).

import re
import sys
import os

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from rag_qa.core.standards import (
    CLAUSE_NO_PATTERN,
    STD_NO_PATTERN,
    describe_version,
    get_standard,
    is_mandatory_clause,
    normalize_std_no,
    standard_name,
)

# 需要单位的量: 命中这些词又出现裸数字时, 提示缺单位
UNIT_HINTS = {
    '载流量': ('a', '安'),
    '电流': ('a', '安'),
    '电压': ('v', '伏', 'kv'),
    '截面': ('mm', '平方', '㎜'),
    '宽度': ('mm', 'm', '毫米', '米'),
    '距离': ('mm', 'm', '毫米', '米'),
    '时间': ('s', '秒', 'min', '分'),
    '温度': ('℃', '度'),
    '容量': ('kva', 'mva', 'kw', 'mw', 'va'),
    '电阻': ('ω', '欧'),
}


def extract_citations(text):
    """从答案文本里抽取 (标准号, 条文号) 引用对."""
    if not text:
        return []
    citations = []
    std_matches = list(STD_NO_PATTERN.finditer(text))
    for m in std_matches:
        std_no = normalize_std_no(m.group(0))
        # 在标准号后 120 字内找条文号, 找不到就只记标准号
        window = text[m.end(): m.end() + 120]
        clause_match = CLAUSE_NO_PATTERN.search(window)
        citations.append({
            'std_no': std_no,
            'clause_no': clause_match.group(1) if clause_match else '',
            'raw': (m.group(0) + (clause_match.group(0) if clause_match else '')).strip(),
        })
    # 只有条文号没有标准号的情况(例如"依据第3.1.4条")
    if not citations:
        for m in CLAUSE_NO_PATTERN.finditer(text):
            citations.append({'std_no': '', 'clause_no': m.group(1), 'raw': m.group(0)})
    return citations


def format_citation(doc_or_meta):
    """把一条检索结果格式化成可写进回答的引用串."""
    meta = doc_or_meta.metadata if hasattr(doc_or_meta, 'metadata') else doc_or_meta
    std_no = normalize_std_no(meta.get('std_no', ''))
    clause_no = meta.get('clause_no', '')
    if std_no and clause_no:
        return f"{std_no} 第{clause_no}条（{describe_version(std_no)}）"
    if std_no:
        return f"{std_no}（{describe_version(std_no)}）"
    # 院标/手册/设计说明: 用文件名 + 条文号
    title = meta.get('doc_title') or meta.get('source') or '院内资料'
    return f"{title} 第{clause_no}条" if clause_no else str(title)


def build_citation_block(docs, limit=3):
    """把 Top 文档拼成"依据"块, 供答案缺引用时兜底."""
    lines = []
    seen = set()
    for doc in docs[:limit]:
        meta = doc.metadata
        key = (meta.get('std_no', ''), meta.get('clause_no', ''), meta.get('source', ''))
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"- {format_citation(meta)}；出处：{meta.get('source', '')}")
    return '依据：\n' + '\n'.join(lines) if lines else ''


def check_units(text):
    """粗查数值答案是否带单位: 只查业务关键词附近的裸数字, 避免误报."""
    issues = []
    for keyword, units in UNIT_HINTS.items():
        for sentence in re.split(r'[。；\n]', text or ''):
            if keyword not in sentence:
                continue
            # 功率因数是无量纲量(超前/滞后0.95), 不能按"电压"去要求单位
            if '功率因数' in sentence:
                continue
            # "距离保护"是保护类型, 不是物理距离, 不能按距离去要求 mm/m
            if keyword == '距离' and '距离保护' in sentence:
                continue
            # 只查关键词之后的数值, 避免把型号(KYN61-40.5)里的数字当成答案数值
            segment = sentence[sentence.find(keyword):]
            segment = STD_NO_PATTERN.sub('', segment)
            segment = CLAUSE_NO_PATTERN.sub('', segment)
            # 去掉表号/图号(表5.2.1)与型号/回路编号, 这些不是答案数值
            segment = re.sub(r'[表图]\s*\d+(?:\.\d+)*', ' ', segment)
            segment = re.sub(r'[A-Za-z]{1,8}\s*\d+(?:\.\d+)*(?:\s*-\s*\d+(?:\.\d+)*)?', ' ', segment)
            numbers = list(re.finditer(r'\d+(?:\.\d+)?', segment))
            if not numbers:
                continue
            # 只看关键词后的第一个数值: 一句话里常同时出现截面、载流量等多个量,
            # 拿"截面"去要求后面载流量的 95A 带 mm 单位属于误报.
            match = numbers[0]
            tail = segment[match.end(): match.end() + 6].lower()
            if any(unit in tail for unit in units):
                continue
            # 单位写在数值前(如"最小通道宽度(mm): 800"), 视为该数值已带单位
            if any(unit in segment[:match.start()].lower() for unit in units):
                continue
            # 比值/连乘表达式(如 110±8×1.25%/37kV)不算裸数值
            if re.match(r'\s*(±|×|\*|/|－|-)', tail):
                continue
            # 数字后面紧跟"条/款/倍/%/台/回/组/个"等非量纲词时不算问题
            if re.match(r'\s*(条|款|倍|%|台|回|组|个|年|月|日|号|级|相|芯|根)', tail):
                continue
            issues.append({'keyword': keyword, 'sentence': sentence.strip()[:80]})
    return issues


def validate_citations(answer, docs):
    """
    校验答案中的引用是否与检索到的条文一致, 并检查版本与强条标注.
    :return: dict(has_citation, citation_ok, citations, issues)
    """
    citations = extract_citations(answer)
    doc_keys = {
        (normalize_std_no(d.metadata.get('std_no', '')), d.metadata.get('clause_no', ''))
        for d in docs
    }
    doc_std_nos = {normalize_std_no(d.metadata.get('std_no', '')) for d in docs if d.metadata.get('std_no')}
    issues = []

    if not citations:
        issues.append({'type': 'missing_citation', 'detail': '答案未给出标准号/条文号'})

    for citation in citations:
        std_no, clause_no = citation['std_no'], citation['clause_no']
        # 1. 版本状态
        info = get_standard(std_no) if std_no else None
        citation['std_status'] = info['status'] if info else ''
        if info and info['status'] == 'superseded':
            issues.append({
                'type': 'superseded_version',
                'detail': f"{std_no} 已废止, 应由 {info['superseded_by']} 替代",
            })
            citation['superseded_by'] = info['superseded_by']
        # 2. 引用是否来自本次上下文
        if docs:
            if std_no and std_no not in doc_std_nos:
                issues.append({'type': 'std_not_in_context', 'detail': f'{std_no} 不在本次检索结果中'})
            elif clause_no and (std_no, clause_no) not in doc_keys:
                issues.append({
                    'type': 'clause_not_in_context',
                    'detail': f'{std_no or "院内资料"} 第{clause_no}条 不在本次检索结果中',
                })
        # 3. 强条标注
        if std_no and clause_no and is_mandatory_clause(std_no, clause_no):
            citation['is_mandatory'] = True
            if '强制性条文' not in (answer or ''):
                issues.append({
                    'type': 'mandatory_not_marked',
                    'detail': f'{std_no} 第{clause_no}条 为强制性条文, 回答未单独标注',
                })

    blocking = {'superseded_version', 'std_not_in_context', 'clause_not_in_context'}
    citation_ok = bool(citations) and not any(i['type'] in blocking for i in issues)
    return {
        'has_citation': bool(citations),
        'citation_ok': citation_ok,
        'citations': citations,
        'issues': issues,
    }


def post_process(answer, docs, boundary_note=''):
    """
    生成后的规则后处理.
    :return: (处理后的答案, 校验信息)
    """
    answer = (answer or '').strip()
    report = validate_citations(answer, docs)
    issues = report['issues']
    additions = []

    # 1. 没引用: 自动补依据块(明确告诉用户依据来自哪几条, 不假装模型自己知道)
    if not report['has_citation'] and docs:
        block = build_citation_block(docs)
        if block:
            additions.append(block)
        report['citation_ok'] = False

    # 2. 引用了作废版本: 明确提示换版
    for issue in issues:
        if issue['type'] == 'superseded_version':
            additions.append(f"注意：{issue['detail']}。请核对现行版本后再用于设计文件。")

    # 3. 引用了强条但没标注: 补标注, 并提示原文不得改写
    for issue in issues:
        if issue['type'] == 'mandatory_not_marked':
            additions.append(f"注：{issue['detail'].split(',')[0]}，属强制性条文，原文不得改写或概括。")
            break

    # 4. 单位问题只记录, 不改写答案(避免规则改坏技术表述)
    unit_issues = check_units(answer)
    if unit_issues:
        report['unit_issues'] = unit_issues
        additions.append('提示：回答中的数值请核对单位与条文一致性。')

    if boundary_note:
        additions.append(f"说明：{boundary_note}。")

    if additions:
        answer = answer + '\n\n' + '\n'.join(additions)
    return answer, report


if __name__ == '__main__':
    from langchain_core.documents import Document
    doc = Document(page_content='导体截面应满足载流量要求。', metadata={
        'std_no': 'GB 50054-2011', 'clause_no': '3.1.4', 'doc_type': 'spec',
        'source': 'GB_50054-2011_低压配电设计规范.txt', 'doc_title': '低压配电设计规范'})
    a = '导体截面应满足载流量、短路热稳定和电压损失的要求。依据 GB 50054-2011 第3.1.4条。'
    print(post_process(a, [doc], '取值由设计人核定'))
    print(post_process('导体截面按 25 平方毫米选择。', [doc], '取值由设计人核定'))
    print(post_process('旧版 GB 51048-2014 第5.2.2条规定了排风。', [doc], ''))
