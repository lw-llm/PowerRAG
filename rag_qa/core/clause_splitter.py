# 该脚本用于: 电力规范/手册的条文定界与父子块切分.
# 与通用分块器的区别(本项目的核心改造点):
#   1. 先定界再切分: 先用 "第 X.Y.Z 条" 或 "3.1.4" 编号把正文切成条文级单元, 该单元就是父块;
#   2. 子块在条文内部按句号/分号切, 并强制带上 "[标准号 第X条]" 锚点, 让稀疏检索能命中条文号;
#   3. 表格按行成块: 每行拼成 "表名；表头字段=数值" 的文本, 问具体参数时命中的是那一行而不是整张表;
#   4. 每个父块/子块携带同一套元数据(标准号/条文号/版本状态/实施日期/强条标记...), 供检索过滤与引用校验.
# 说明: 演示语料为节选, 正式建库时把现行标准原文放进 rag_qa/data/power_data/spec 即可, 解析逻辑不变.

import hashlib
import os
import re
import sys

# 直接以脚本运行时, 把项目根目录加入 sys.path, 保证 rag_qa / base 可导入
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from langchain_core.documents import Document

from rag_qa.core.standards import (
    CLAUSE_NO_PATTERN,
    effective_date,
    is_current,
    is_mandatory_clause,
    normalize_std_no,
    superseded_by,
)

# todo 1. 正则与常量
# 条文头(两种写法):
#   第 3.1.4 条 导体截面...
#   3.1.4 导体截面...  (国标正文常见写法, 至少两段编号才算条文)
CLAUSE_HEAD_PATTERNS = [
    re.compile(r'^\s*第\s*(\d+(?:\.\d+)*)\s*条\s*[、,，:：]?\s*(.*)$'),
    re.compile(r'^\s*(\d+\.\d+(?:\.\d+)*)\s+(?=\S)(.{0,80})$'),
    re.compile(r'^\s*(\d+\.\d+(?:\.\d+)*)\s*$'),
]
# 章节标题: 3 基本规定 / 3.1 一般规定
SECTION_HEAD_RE = re.compile(r'^\s*(\d+(?:\.\d+)?)\s+([^\n]{2,40})$')
# 表标题: 表 5-1 / 表5.2.1 / 表 A.0.1
TABLE_TITLE_RE = re.compile(r'^\s*(表\s*[A-Z]?\d+(?:[\.\-]\d+)*)\s*(.*)$')
# 正文结束标记: 条文说明之后不再是正文
STOP_HEAD_RE = re.compile(r'^\s*(条文说明|本规范用词说明|本标准的用词说明)')

# 单个父块字符上限(中文字符在 Milvus VARCHAR 里按字节算, 这里留足余量)
MAX_PARENT_CHARS = 6000
MAX_META_CHARS = 2000


def _clamp(text, limit=MAX_META_CHARS):
    text = '' if text is None else str(text)
    return text if len(text) <= limit else text[:limit]


def _doc_key(meta, fallback='doc'):
    """给父块 ID 用的稳定前缀: 优先标准号, 否则用文件名哈希."""
    std_no = normalize_std_no(meta.get('std_no', ''))
    if std_no:
        return re.sub(r'[^0-9A-Za-z]+', '', std_no)
    source = meta.get('file_path') or meta.get('source') or fallback
    return hashlib.md5(str(source).encode('utf-8')).hexdigest()[:8]


def _base_meta(meta):
    """构造所有块共享的基础元数据(9 项字段的公共部分)."""
    std_no = normalize_std_no(meta.get('std_no', ''))
    return {
        'std_no': std_no,
        'std_status': 'current' if is_current(std_no) else 'superseded',
        'effective_date': effective_date(std_no),
        'superseded_by': superseded_by(std_no) or '',
        'doc_type': meta.get('doc_type', 'spec'),
        'doc_title': _clamp(meta.get('doc_title', ''), 120),
        'source': _clamp(meta.get('source', ''), 200),
        'file_path': _clamp(meta.get('file_path', ''), 500),
        'timestamp': _clamp(meta.get('timestamp', ''), 50),
    }


def _looks_like_clause_text(remainder):
    """判断编号后面的内容是"条文正文"还是"章节标题".
    章节标题短且不带句读(如 "3.1 一般规定"); 条文正文通常较长或带句读.
    """
    remainder = (remainder or '').strip()
    if len(remainder) >= 12:
        return True
    return len(remainder) >= 8 and bool(re.search(r'[。，；：、]', remainder))


def _is_table_row(line):
    """判断一行是否像表格行: 用 | / tab / 连续两个以上空格分列, 且至少两列."""
    if not line or len(line.strip()) < 3:
        return False
    if '|' in line:
        return len([c for c in line.split('|') if c.strip()]) >= 2
    if '\t' in line:
        return len([c for c in line.split('\t') if c.strip()]) >= 2
    return len([c for c in re.split(r'\s{2,}', line.strip()) if c.strip()]) >= 2


def _parse_row(line):
    """把一行表格拆成单元格列表."""
    line = line.strip()
    if '|' in line:
        cells = line.split('|')
    elif '\t' in line:
        cells = line.split('\t')
    else:
        cells = re.split(r'\s{2,}', line)
    return [c.strip() for c in cells if c.strip() != '']


def _split_sentences(text, limit):
    """条文内部按句号/分号/换行切子块, 并保证单块不超过 limit 字符."""
    parts = re.split(r'(?<=[。；;！？\n])', text)
    chunks, buf = [], ''
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(buf) + len(part) <= limit:
            buf += part
        else:
            if buf:
                chunks.append(buf)
            while len(part) > limit:
                chunks.append(part[:limit])
                part = part[limit:]
            buf = part
    if buf:
        chunks.append(buf)
    return chunks


def _child(meta, parent_id, parent_content, text, content_type='text', extra=None):
    """构造一条子块 Document, 继承父块全部元数据."""
    row_meta = dict(meta)
    row_meta.update({
        'parent_id': parent_id,
        'parent_content': _clamp(parent_content, MAX_PARENT_CHARS),
        'content_type': content_type,
    })
    if extra:
        row_meta.update({k: _clamp(v, 500) for k, v in extra.items()})
    return Document(page_content=text, metadata=row_meta)


def _make_clause_block(meta, clause_no, clause_title, body_lines, section, children_limit):
    """把一条条文做成 1 个父块 + N 个子块."""
    std_no = meta['std_no']
    # 没有标准号时(院标/手册/设计说明)用文件标题做锚点, 保证回答能说清出处
    ident = std_no or meta.get('doc_title', '')
    # clause_no 为 0 表示条文之前的引言/前言, 不加"第0条"这种别扭的锚点
    clause_part = '' if str(clause_no) in ('0', '') else f"第{clause_no}条"
    anchor = "【" + " ".join(x for x in (ident, clause_part) if x) + "】"
    body = '\n'.join(body_lines).strip()
    parent_id = f"{_doc_key(meta)}_c{clause_no.replace('.', '_')}"

    parent_meta = dict(meta)
    parent_meta.update({
        'parent_id': parent_id,
        'clause_no': clause_no,
        'clause_title': _clamp(clause_title, 200),
        'section': _clamp(section, 120),
        'is_mandatory': is_mandatory_clause(std_no, clause_no),
    })
    parent_content = f"{anchor}{clause_title}\n{body}".strip()
    parent_meta['content'] = _clamp(parent_content, MAX_PARENT_CHARS)

    docs = []
    for sentence in _split_sentences(body or clause_title, children_limit):
        child_text = f"{anchor} {sentence}"
        docs.append(_child(parent_meta, parent_id, parent_content, child_text, 'text'))
    if not docs:
        docs.append(_child(parent_meta, parent_id, parent_content,
                           f"{anchor} {clause_title}", 'text'))
    return docs


def _make_table_blocks(meta, clause_no, title, rows, section):
    """把一张表按行成块: 父块是整表, 子块是每一行(带表名与表头)."""
    if not rows:
        return []
    header, data_rows = rows[0], rows[1:]
    if not data_rows:
        # 只有一行, 当普通文本处理
        return []

    std_no = meta['std_no']
    ident = std_no or meta.get('doc_title', '')
    clause_part = '' if str(clause_no) in ('0', '') else f"第{clause_no}条"
    anchor = "【" + " ".join(x for x in (ident, clause_part, title) if x) + "】"
    table_text = '\n'.join(' | '.join(r) for r in rows)
    parent_id = f"{_doc_key(meta)}_c{clause_no.replace('.', '_')}_t" \
                f"{hashlib.md5(title.encode('utf-8')).hexdigest()[:6]}"

    parent_meta = dict(meta)
    parent_meta.update({
        'parent_id': parent_id,
        'clause_no': clause_no,
        'clause_title': _clamp(title, 200),
        'section': _clamp(section, 120),
        'is_mandatory': is_mandatory_clause(std_no, clause_no),
    })
    parent_content = _clamp(f"{anchor}\n{table_text}", MAX_PARENT_CHARS)
    parent_meta['content'] = parent_content

    docs = []
    for idx, row in enumerate(data_rows):
        if len(row) < 2:
            continue
        pairs = []
        for i, value in enumerate(row):
            column = header[i] if i < len(header) else f"列{i + 1}"
            pairs.append(f"{column}={value}")
        row_text = f"{anchor}" + "；".join(pairs)
        docs.append(_child(
            parent_meta, parent_id, parent_content, row_text,
            content_type='table_row',
            extra={'table_name': title, 'row_index': str(idx + 1)}
        ))
    return docs


# todo 2. 主入口: 把一个文档切成条文级父子块
def split_document(text, meta, child_chunk_size=None):
    """
    把文档正文按条文定界切成父子块.
    :param text: 文档全文(多格式解析器已转成纯文本)
    :param meta: 文档级元数据, 至少含 std_no / doc_type / source / file_path / timestamp
    :param child_chunk_size: 子块长度上限, 默认取配置
    :return: list[Document], 每个元素是一条子块, 携带父块正文与完整元数据
    """
    from base.config import config as conf
    child_chunk_size = child_chunk_size or conf.CHILD_CHUNK_SIZE

    base = _base_meta(meta)
    lines = [ln.rstrip() for ln in str(text).splitlines()]
    line_count = len(lines)

    docs = []
    section = ''
    clause_no = ''
    clause_title = ''
    body_lines = []

    def flush():
        """把当前缓存的条文/表格落成块."""
        nonlocal body_lines, clause_title
        if not clause_no and not body_lines:
            return
        # 条文之前的封面/文件头(公告、标准号、名称)不成块, 避免污染检索
        if str(clause_no) in ('', '0') and len('\n'.join(body_lines)) < 150:
            body_lines = []
            clause_title = ''
            return
        docs.extend(_make_clause_block(
            base, clause_no or '0', clause_title or section or '正文',
            body_lines, section, child_chunk_size))
        body_lines = []
        clause_title = ''

    i = 0
    while i < line_count:
        line = lines[i]
        if STOP_HEAD_RE.match(line):
            flush()
            break

        # 1. 条文头: 开启新条文
        matched = False
        for pattern_index, pattern in enumerate(CLAUSE_HEAD_PATTERNS):
            m = pattern.match(line)
            if not m:
                continue
            number = m.group(1)
            # 数字编号: 至少三段(3.1.4)直接算条文; 两段(1.1)要看后面像不像正文;
            # 只有一段(3)是章节标题. "第 X 条" 写法不受限制.
            if pattern_index > 0:
                dots = number.count('.')
                remainder = (m.group(2) if (m.lastindex and m.lastindex >= 2) else '') or ''
                if dots == 0:
                    continue
                if dots == 1 and not _looks_like_clause_text(remainder):
                    continue
            flush()
            clause_no = number
            clause_title = (m.group(2).strip() if m.lastindex and m.lastindex >= 2 else '')
            matched = True
            break
        if matched:
            i += 1
            continue

        # 2. 章节标题: 更新 section(例如 "3 基本规定"、"3.1 一般规定")
        m_section = SECTION_HEAD_RE.match(line)
        if m_section and m_section.group(1).count('.') <= 1 and not line.strip().startswith('表'):
            section = line.strip()
            i += 1
            continue

        # 3. 表格: 表标题 + 连续表格行
        m_table = TABLE_TITLE_RE.match(line)
        if m_table and i + 1 < line_count and _is_table_row(lines[i + 1]):
            title = line.strip()
            rows = []
            j = i + 1
            while j < line_count and _is_table_row(lines[j]):
                cells = _parse_row(lines[j])
                if len(cells) >= 2:
                    rows.append(cells)
                j += 1
            docs.extend(_make_table_blocks(base, clause_no or '0', title, rows, section))
            i = j
            continue

        # 3.2 跨页续表: 表标题在上页, 这里只剩连续表格行, 单独成块避免整表丢失
        if _is_table_row(line) and i + 1 < line_count and _is_table_row(lines[i + 1]):
            rows, j = [], i
            while j < line_count and _is_table_row(lines[j]):
                cells = _parse_row(lines[j])
                if len(cells) >= 2:
                    rows.append(cells)
                j += 1
            table_name = f"第{clause_no}条 数据表" if clause_no else "数据表"
            docs.extend(_make_table_blocks(base, clause_no or '0', table_name, rows, section))
            i = j
            continue

        # 4. 普通正文
        if line.strip():
            body_lines.append(line.strip())
        i += 1

    flush()

    # 5. 兜底: 文档里一条条文都没识别出来(例如纯说明性文档), 按字数切
    if not docs:
        docs = _fallback_split(text, base, child_chunk_size)

    return docs


def _fallback_split(text, base, child_chunk_size):
    """识别不出条文时的兜底切分: 父块按段落聚合, 子块按句子切."""
    from base.config import config as conf
    docs = []
    paragraphs = [p.strip() for p in re.split(r'\n{2,}', str(text)) if p.strip()]
    if not paragraphs:
        paragraphs = [str(text)]

    buf, index = '', 0
    parents = []
    for para in paragraphs:
        if len(buf) + len(para) <= conf.PARENT_CHUNK_SIZE:
            buf = f"{buf}\n{para}".strip()
        else:
            if buf:
                parents.append(buf)
            buf = para
    if buf:
        parents.append(buf)

    for p_index, parent in enumerate(parents):
        parent_id = f"{_doc_key(base)}_p{p_index}"
        meta = dict(base)
        meta.update({
            'parent_id': parent_id,
            'clause_no': '',
            'clause_title': '',
            'section': '',
            'is_mandatory': False,
            'content': _clamp(parent, MAX_PARENT_CHARS),
        })
        for sentence in _split_sentences(parent, child_chunk_size):
            docs.append(_child(meta, parent_id, parent, sentence, 'text'))
    return docs


if __name__ == '__main__':
    demo = """3.1.4 导体截面应按下列规定选择：
导体截面应满足载流量、短路热稳定与电压损失的要求。
3.1.5 保护电器应装设在每段配电线路的电源侧。
表3.1.5 聚氯乙烯绝缘电缆载流量（A）
截面(mm²) | 铜芯空气中 | 铜芯穿管 | 铝芯空气中
25 | 95 | 79 | 72
35 | 118 | 98 | 89
"""
    chunks = split_document(demo, {'std_no': 'GB 50054-2011', 'doc_type': 'spec',
                                   'source': 'demo', 'file_path': 'demo.txt'})
    for c in chunks:
        print(c.metadata['parent_id'], '|', c.metadata['clause_no'],
              '|', c.metadata['is_mandatory'], '|', c.page_content)
    print('total', len(chunks))
