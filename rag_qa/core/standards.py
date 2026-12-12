# 该脚本用于: 电力规范登记表(版本/实施日期/替代关系/强制性条文).
# 作用:
#   1. 入库时按标准号补齐元数据(std_status / effective_date / superseded_by / is_mandatory);
#   2. 检索时据此做版本硬过滤, 作废版本直接排除;
#   3. 生成时据此校验引用版本是否正确, 并单独标注强制性条文.
# 说明: 登记信息按 2026 年 11 月核对; 条文正文以现行标准原文为准, 本工程内的语料为演示节选.

import re
from datetime import date

# todo 1. 规范登记表
# status: current=现行, superseded=已废止/被替代
STANDARDS = {
    "GB 50059-2011": {
        "name": "35kV～110kV 变电站设计规范",
        "effective_date": "2012-08-01",
        "status": "current",
        "superseded_by": None,
        # 住建部公告: 仅第 3.1.3 条为强制性条文
        "mandatory_clauses": ["3.1.3"],
        "doc_type": "spec",
    },
    "GB 50054-2011": {
        "name": "低压配电设计规范",
        "effective_date": "2012-06-01",
        "status": "current",
        "superseded_by": None,
        # 3.1.4、3.1.7、3.1.10、3.1.12、3.2.13、4.2.6、7.4.1 共七条
        "mandatory_clauses": ["3.1.4", "3.1.7", "3.1.10", "3.1.12", "3.2.13", "4.2.6", "7.4.1"],
        "doc_type": "spec",
    },
    "GB/T 14285-2023": {
        "name": "继电保护和安全自动装置技术规程",
        "effective_date": "2024-03-01",
        "status": "current",
        "superseded_by": None,
        "mandatory_clauses": [],
        "doc_type": "spec",
    },
    "GB/T 14285-2006": {
        "name": "继电保护和安全自动装置技术规程",
        "effective_date": "2007-03-01",
        "status": "superseded",
        "superseded_by": "GB/T 14285-2023",
        "mandatory_clauses": [],
        "doc_type": "spec",
    },
    "GB/T 19964-2024": {
        "name": "光伏发电站接入电力系统技术规定",
        "effective_date": "2024-03-15",
        "status": "current",
        "superseded_by": None,
        "mandatory_clauses": [],
        "doc_type": "spec",
    },
    "GB/T 19964-2012": {
        "name": "光伏发电站接入电力系统技术规定",
        "effective_date": "2013-03-01",
        "status": "superseded",
        "superseded_by": "GB/T 19964-2024",
        "mandatory_clauses": [],
        "doc_type": "spec",
    },
    "GB/T 51048-2025": {
        "name": "电化学储能电站设计标准",
        "effective_date": "2026-04-01",
        "status": "current",
        "superseded_by": None,
        "mandatory_clauses": [],
        "doc_type": "spec",
    },
    "GB 51048-2014": {
        "name": "电化学储能电站设计规范",
        "effective_date": "2015-05-01",
        "status": "superseded",
        "superseded_by": "GB/T 51048-2025",
        "mandatory_clauses": [],
        "doc_type": "spec",
    },
}

# 标准号正则: GB 50054-2011 / GB/T 14285-2023 / DL/T 5222-2021 / NB/T 31000-2019
STD_NO_PATTERN = re.compile(
    r'(?P<code>GB|DL|NB|JGJ|CJJ|Q/GDW)\s*/?\s*(?P<t>[A-Z])?\s*(?P<num>\d{3,5})(?:\.\d+)?\s*-\s*(?P<year>\d{4})',
    re.IGNORECASE)

# 条文号正则: 第 3.1.4 条 / 第3.1.4条 / 3.1.4 条
CLAUSE_NO_PATTERN = re.compile(r'第\s*(\d+(?:\.\d+)*)\s*条')

# 用于策略直锁: 必须出现"第 X.Y.Z 条"; 只有标准号不算直锁(否则"GB 50054 有什么要求"会被误判为锁定)
CLAUSE_LOCK_PATTERN = re.compile(r'第\s*\d+(?:\.\d+)*\s*条')


# todo 2. 标准号规范化
def normalize_std_no(std_no):
    """
    把各种写法统一成 "GB 50054-2011" / "GB/T 14285-2023" 这种形式.
    :param std_no: 原始标准号, 例如 "GB50054-2011"、"gb/t14285-2023"
    :return: 规范化后的标准号; 无法识别时返回原串(去空格)
    """
    if not std_no:
        return ""
    raw = str(std_no).strip().upper()
    m = STD_NO_PATTERN.search(raw)
    if not m:
        return re.sub(r'\s+', '', raw)
    code = m.group('code').upper()
    t = m.group('t')
    prefix = f"{code}/T" if t and t.upper() == 'T' else code
    return f"{prefix} {m.group('num')}-{m.group('year')}"


def get_standard(std_no):
    """按标准号取登记信息, 找不到返回 None."""
    return STANDARDS.get(normalize_std_no(std_no))


def standard_name(std_no):
    info = get_standard(std_no)
    return info['name'] if info else ""


def is_current(std_no):
    """是否现行版本: 登记表里没有的按现行处理(避免误杀院标/企标)."""
    info = get_standard(std_no)
    return True if info is None else info['status'] == 'current'


def superseded_by(std_no):
    info = get_standard(std_no)
    return info.get('superseded_by') if info else None


def is_mandatory_clause(std_no, clause_no):
    """是否为强制性条文: 只认登记表(以住建部公告为准), 不靠模型判断."""
    info = get_standard(std_no)
    if not info:
        return False
    target = str(clause_no).strip()
    return target in info.get('mandatory_clauses', [])


def effective_date(std_no):
    info = get_standard(std_no)
    return info.get('effective_date', '') if info else ''


def is_effective(std_no, today=None):
    """是否已到实施日期: 未生效的标准不参与回答."""
    info = get_standard(std_no)
    if not info or not info.get('effective_date'):
        return True
    today = today or date.today().isoformat()
    return info['effective_date'] <= today


def parse_std_no_from_text(text):
    """从文件名或正文首行里抽标准号."""
    if not text:
        return ""
    m = STD_NO_PATTERN.search(str(text).upper())
    return normalize_std_no(m.group(0)) if m else ""


def find_standard(text):
    """从问题里识别标准: 优先标准号, 其次登记表中的标准名称."""
    if not text:
        return ""
    std_no = parse_std_no_from_text(text)
    if std_no and get_standard(std_no):
        return std_no
    for key, info in STANDARDS.items():
        if key in text or (info.get('name') and info['name'] in text):
            return key
    return ""


# 公告页强条声明: "其中，第3.1.4、3.1.7、…条为强制性条文，必须严格执行"
# OCR 可能把公告页的行序打乱, 编号清单会被拆成多段; 每段独立抽取后合并去重.
MANDATORY_ANNOUNCE_RE = re.compile(
    r'((?:第\s*)?\d+\.\d+(?:\.\d+)*(?:[、，,和及\s]+\d+\.\d+(?:\.\d+)*)*)\s*条为强制性条文')


def extract_mandatory_clauses(text):
    """从公告页文本抽取强条编号清单(可能因 OCR 缺漏而不完整, 只作比对提示, 不自动生效)."""
    clauses = []
    for m in MANDATORY_ANNOUNCE_RE.finditer(text or ''):
        for no in re.findall(r'\d+\.\d+(?:\.\d+)*', m.group(1)):
            if no not in clauses:
                clauses.append(no)
    return clauses


def describe_version(std_no):
    """给回答用的版本说明, 例如 '现行, 2012-06-01 实施'."""
    info = get_standard(std_no)
    if not info:
        return ""
    if info['status'] == 'superseded':
        return f"已废止, 由 {info['superseded_by']} 替代"
    return f"现行, {info['effective_date']} 实施"


def all_current_standards():
    return {k: v for k, v in STANDARDS.items() if v['status'] == 'current'}


if __name__ == '__main__':
    for raw in ['GB50054-2011', 'gb/t 14285-2023', 'DL/T5222-2021']:
        print(raw, '->', normalize_std_no(raw))
    print(is_mandatory_clause('GB 50054-2011', '3.1.4'))
    print(describe_version('GB 51048-2014'))
    print(parse_std_no_from_text('GB_50054-2011_低压配电设计规范.txt'))
