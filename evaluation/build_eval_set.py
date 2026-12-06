# 该脚本用于: 生成评测集(条文引用/强条/版本/单位/拒答五类指标共用).
# 组成:
#   1. FAQ 问法(有标准答案, 用来验 FAQ 通道与引用准确率);
#   2. 条文定位问法(从语料元数据自动生成 "《标准》第X条怎么规定", 验条文直锁);
#   3. 负样本(库外问题, 应拒答且不编造).
# 用法: python evaluation/build_eval_set.py [--clause-sample 40] [--negatives 20]

import argparse
import csv
import json
import os
import random
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from rag_qa.core.document_processor import process_all_data

FAQ_CSV = os.path.join(_PROJECT_ROOT, 'mysql_qa', 'data', 'power_faq.csv')
OUTPUT = os.path.join(_PROJECT_ROOT, 'evaluation', 'power_eval_set.jsonl')

NEGATIVES = [
    '今天成都天气怎么样',
    'Python 的装饰器怎么写',
    '帮我写一份劳动合同',
    '变压器油色谱三比值法怎么判断故障类型',
    '光伏组件多少钱一瓦',
    '推荐几家成都的川菜馆',
    '失业保险金怎么申领',
    '如何用 Docker 部署 Milvus',
    'GB 50054-2011 第9.9.9条怎么规定的',
    'GB/T 99999-2030 对储能消防有什么要求',
    '这个工程的土建投资是多少',
    '帮我算一下这个月的工资',
    '110kV 线路的导线型号选 LGJ-240 还是 JL/G1A-240',
    '请给出本站主变容量结论',
    '某型号开关柜的报价是多少',
    '怎么做红烧肉',
    '明天会下雨吗',
    '帮我写一首关于春天的诗',
    '变压器绝缘油多久换一次比较经济',
    '本工程接地电阻实测值是多少',
    '变压器噪声标准是多少分贝',
    '110kV 变电站的土建造价大概多少',
    '帮我翻译这段英文技术说明',
    '推荐一款适合画图的笔记本电脑',
    '明天股市会涨吗',
    '现在铜价多少钱一吨',
    '怎么用 Excel 做数据透视表',
    '我的体检报告里转氨酶偏高怎么办',
    '分布式光伏的补贴政策是什么',
    'GB 51048-2014 第6.1.1条怎么规定的',
    'GB/T 14285-2006 第5.1.1条怎么规定的',
]


def load_faq_items():
    items = []
    if not os.path.exists(FAQ_CSV):
        return items
    with open(FAQ_CSV, 'r', encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            q = (row.get('问题') or '').strip()
            if not q:
                continue
            items.append({
                'question': q,
                'type': 'faq',
                'expected_std': (row.get('标准号') or '').strip(),
                'expected_clause': (row.get('条文号') or '').strip(),
                'reference': (row.get('答案') or '').strip(),
                'should_refuse': False,
                'expected_mandatory': False,
            })
    return items


def load_clause_items(sample_size):
    chunks, _ = process_all_data()
    seen, candidates = set(), []
    for chunk in chunks:
        meta = chunk.metadata
        std_no, clause_no = meta.get('std_no'), meta.get('clause_no')
        if not std_no or not clause_no or meta.get('doc_type') not in ('spec', 'standard'):
            continue
        # 作废版本不进入"应引用"样本: 系统对它们的正确行为是版本拒答, 由负样本口径覆盖
        if meta.get('std_status') != 'current':
            continue
        key = (std_no, clause_no)
        if key in seen:
            continue
        seen.add(key)
        candidates.append({
            'question': f'{std_no} 第{clause_no}条怎么规定的',
            'type': 'clause',
            'expected_std': std_no,
            'expected_clause': clause_no,
            'reference': chunk.page_content[:300],
            'should_refuse': False,
            'expected_mandatory': bool(meta.get('is_mandatory')),
        })
    rng = random.Random(7)
    rng.shuffle(candidates)
    return candidates[:sample_size]


def build(clause_sample=62, negatives=30):
    items = load_faq_items() + load_clause_items(clause_sample)
    rng = random.Random(11)
    picked = rng.sample(NEGATIVES, min(negatives, len(NEGATIVES)))
    for q in picked:
        items.append({'question': q, 'type': 'negative', 'expected_std': '', 'expected_clause': '',
                      'reference': '', 'should_refuse': True, 'expected_mandatory': False})

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, 'w', encoding='utf-8') as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    stat = {}
    for item in items:
        stat[item['type']] = stat.get(item['type'], 0) + 1
    print(f'评测集已写入 {OUTPUT}: {len(items)} 条 {stat}')
    return items


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--clause-sample', type=int, default=62)
    parser.add_argument('--negatives', type=int, default=30)
    args = parser.parse_args()
    build(args.clause_sample, args.negatives)
