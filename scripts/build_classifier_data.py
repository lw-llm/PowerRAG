# 该脚本用于: 生成电力域意图分类训练样本(JSONL).
# 样本来源:
#   1. FAQ 库里的真实问法(项目专属问题, 天然覆盖现场口径);
#   2. 电气概念模板("什么是X / X的原理 / X和Y的区别"), 标签=通用电气概念;
#   3. 项目口径模板("本工程要不要X / 院标对X怎么规定 / X的选型要求"), 标签=项目专属问题.
# 说明: 这是冷启动样本, 上线后应把线上真实问题按"人工确认过的标签"增量回流再训练.

import csv
import json
import os
import random
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from rag_qa.core.query_classifier import LABEL_GENERAL, LABEL_PROJECT

FAQ_CSV = os.path.join(_PROJECT_ROOT, 'mysql_qa', 'data', 'power_faq.csv')
OUTPUT = os.path.join(_PROJECT_ROOT, 'rag_qa', 'classify_data', 'power_cls_train.json')

CONCEPTS = [
    '集肤效应', '邻近效应', '短路电流', '无功补偿', '母线PT', '电流互感器', '电压互感器',
    '中性点接地方式', '电缆载流量', '功率因数', '谐波', '继电保护', '差动保护', '距离保护',
    '备自投', '五防', '放电间隙', '避雷器', '接地电阻', '跨步电压', '感应电压', '谐波畸变率',
    '三相不平衡', '需要系数', '同时系数', '电压偏差', '电压波动', '闪变', '短路容量',
    '开断能力', '热稳定', '动稳定', '绝缘配合', '爬电比距', '污秽等级', '防火封堵',
    '直流电源系统', '蓄电池容量', '充电装置', '站用电', '双电源切换', '环网供电',
    '手车式开关柜', 'GIS组合电器', '主变压器', '有载调压', 'SVG', 'SVC', '电容器组',
    '电抗率', '铁磁谐振', '消弧线圈', '小电阻接地', '单相接地故障', '零序保护', '重合闸',
]

DEVICES = [
    '35kV开关柜', '10kV开关柜', '主变压器', '母线PT', '电流互感器', '避雷器', '接地变',
    '消弧线圈', '站用变', '直流屏', 'UPS', '电缆桥架', '接地网', '二次屏柜',
]

CONCEPT_TEMPLATES = [
    '什么是{term}', '{term}是什么', '{term}的原理是什么', '解释一下{term}',
    '{term}怎么计算', '{term}和{term2}有什么区别', '为什么会出现{term}',
]

PROJECT_TEMPLATES = [
    '本工程{device}要不要设', '本站{device}的选型要求是什么', '我院院标对{device}怎么规定',
    '{device}的布置有什么要求', '这个方案里{device}的短路电流怎么考虑',
    '{device}的整定值怎么取', '设计说明里{device}的参数够不够', '{device}留多少检修通道',
]


def load_faq_questions():
    questions = []
    if not os.path.exists(FAQ_CSV):
        return questions
    with open(FAQ_CSV, 'r', encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            q = (row.get('问题') or '').strip()
            if q:
                questions.append(q)
    return questions


def build():
    rng = random.Random(42)
    rows, seen = [], set()

    def add(query, label):
        query = ' '.join(query.split())
        if query and query not in seen:
            seen.add(query)
            rows.append({'query': query, 'label': label})

    # 1. FAQ 真实问法
    for q in load_faq_questions():
        add(q, LABEL_PROJECT)

    # 2. 概念问法
    for term in CONCEPTS:
        for tpl in rng.sample(CONCEPT_TEMPLATES, 3):
            term2 = rng.choice([t for t in CONCEPTS if t != term])
            add(tpl.format(term=term, term2=term2), LABEL_GENERAL)

    # 3. 项目口径问法
    for device in DEVICES:
        for tpl in rng.sample(PROJECT_TEMPLATES, 4):
            add(tpl.format(device=device), LABEL_PROJECT)

    # 4. 带标准号/条文号的问题一定是项目专属
    for std, clause in [('GB 50054-2011', '3.1.4'), ('GB 50059-2011', '3.2.1'),
                        ('GB/T 14285-2023', '4.1.1'), ('GB/T 19964-2024', '5.2.1')]:
        add(f'{std} 第{clause}条怎么规定的', LABEL_PROJECT)
        add(f'{std}对电缆截面有什么要求', LABEL_PROJECT)

    rng.shuffle(rows)
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')

    general = sum(1 for r in rows if r['label'] == LABEL_GENERAL)
    print(f'样本已写入 {OUTPUT}: 共 {len(rows)} 条 (通用 {general} / 项目 {len(rows) - general})')
    return rows


if __name__ == '__main__':
    build()
