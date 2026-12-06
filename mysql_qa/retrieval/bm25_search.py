# 该脚本用于: FAQ 精确匹配(BM25L + 有界归一化).
# 相对 EduRAG 的改造:
#   1. 原来阈值直接卡 "BM25 > 0.85", 但 BM25 分数没有上界, 跨文档集不可比, 这个阈值在数学上不成立;
#      这里改成 BM25L 打分 -> sigmoid 映射到 0~1 -> 再与阈值比较;
#   2. sigmoid 的锚点用 FAQ 语料"自匹配分数中位数"标定: 精确命中约 0.9, 低于中位数 45% 视为不可靠;
#   3. 保留 minmax 归一化选项, 但额外加原始分下限, 因为 minmax 会把每次查询的最高分都拉成 1.0;
#   4. MySQL 不可用时回退本地 CSV, 保证离线也能演示 FAQ 链路(日志明确标注降级).

import math
import os
import re
import sys
import unicodedata

import jieba
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from base import Config, logger

conf = Config()

# 中文按 jieba 切, 英文/数字/型号/标准号整体保留
TOKEN_RE = re.compile(r'[A-Za-z0-9]+(?:[./\-][A-Za-z0-9]+)*|[\u4e00-\u9fff]+')
STOPWORDS = {
    '的', '了', '是', '和', '与', '及', '或', '在', '对', '为', '中', '上', '下', '有', '要', '应',
    '请问', '一下', '怎么', '如何', '什么', '多少', '是否', '可以', '我们', '这个', '那个', '吗', '呢',
}
# 电力领域词典: 不加词典时 jieba 会把 "设母线电压互感器" 切成 "设母/线电压/互感器",
# 查询与文档分词口径不一致, BM25 的字面匹配直接失效.
DOMAIN_WORDS = [
    '母线', '母线电压互感器', '电压互感器', '电流互感器', '母线PT', '断路器', '隔离开关',
    '手车式开关柜', '开关柜', '环网柜', '主变压器', '站用变', '接地变', '消弧线圈', '避雷器',
    '电容器组', '电抗器', '载流量', '短路电流', '短路容量', '继电保护', '差动保护', '距离保护',
    '零序保护', '备自投', '重合闸', '无功补偿', '功率因数', '谐波', '电压偏差', '电压波动',
    '开断电流', '热稳定', '动稳定', '绝缘配合', '爬电比距', '污秽等级', '防火封堵', '五防',
    '蓄电池', '直流电源', '不间断电源', '电缆桥架', '电缆沟', '接地网', '接地电阻', '强条',
    '条文', '截面', '敷设', '穿管', '检修通道', '安全净距', '单母线分段', '双母线',
]
for _word in DOMAIN_WORDS:
    jieba.add_word(_word)

# 现场缩写 -> 标准术语: BM25 是字面匹配, 不加这一层 "PT" 永远匹配不上 "电压互感器"
SYNONYMS = {
    'pt': '电压互感器', 'ct': '电流互感器', '主变': '主变压器',
    '手车柜': '手车式开关柜', 'gis': '组合电器', 'ups': '不间断电源',
    'svg': '静止无功发生器', '避雷针': '接闪器',
}


def tokenize(text):
    """中文分词 + 英文/数字整体保留, 统一小写并去掉停用词."""
    if not text:
        return []
    text = unicodedata.normalize('NFKC', str(text)).lower()
    tokens = []
    for match in TOKEN_RE.finditer(text):
        segment = match.group(0)
        if re.match(r'[\u4e00-\u9fff]', segment):
            tokens.extend([t for t in jieba.lcut(segment) if t.strip()])
        else:
            tokens.append(segment)
    return [t for t in tokens if t not in STOPWORDS]


def expand_tokens(tokens):
    """把现场缩写展开成标准术语(只扩查询侧, 不改文档侧, 避免影响 idf)."""
    expanded = list(tokens)
    for token in tokens:
        full = SYNONYMS.get(token)
        if full:
            expanded.extend(tokenize(full))
    return expanded


class BM25L:
    """BM25L: 对长文档的低频词做下界修正, 比 BM25Okapi 更适合短问题匹配."""

    def __init__(self, corpus, k1=1.2, b=0.75, delta=0.5):
        self.corpus = corpus
        self.k1, self.b, self.delta = k1, b, delta
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        self.doc_freqs = []
        doc_freq = {}
        for doc in corpus:
            freq = {}
            for word in doc:
                freq[word] = freq.get(word, 0) + 1
            self.doc_freqs.append(freq)
            for word in freq:
                doc_freq[word] = doc_freq.get(word, 0) + 1
        total = len(corpus)
        # idf 采用 BM25L 常用的正值形式, 避免高频词出现负分
        self.idf = {
            word: math.log(1 + (total - df + 0.5) / (df + 0.5))
            for word, df in doc_freq.items()
        }

    def get_scores(self, query_tokens):
        scores = np.zeros(len(self.corpus), dtype=np.float64)
        if not self.corpus or not self.avgdl:
            return scores
        for token in query_tokens:
            idf = self.idf.get(token)
            if idf is None:
                continue
            for i, freq in enumerate(self.doc_freqs):
                tf = freq.get(token, 0)
                if tf == 0:
                    continue
                # BM25L 的下界修正项
                ctd = tf / (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                scores[i] += idf * (ctd + self.delta) / (self.k1 + ctd + self.delta)
        return scores


class BM25Search:
    def __init__(self, redis_client=None, mysql_client=None, rows=None,
                 csv_fallback=None, k1=None, b=None, delta=None):
        """
        :param redis_client: 缓存客户端, 可为 None(离线测试)
        :param mysql_client: MySQL 客户端, 可为 None(离线测试)
        :param rows: 直接注入的 FAQ 行, 便于单测
        :param csv_fallback: 离线 CSV 路径, 默认 mysql_qa/data/power_faq.csv
        :param k1/b/delta: BM25L 参数, 默认取配置
        """
        self.logger = logger
        self.redis_client = redis_client
        self.mysql_client = mysql_client
        self.k1 = conf.BM25_K1 if k1 is None else k1
        self.b = conf.BM25_B if b is None else b
        self.delta = conf.BM25_DELTA if delta is None else delta
        self.csv_fallback = csv_fallback or os.path.join(
            _PROJECT_ROOT, 'mysql_qa', 'data', 'power_faq.csv')

        self.rows = rows if rows is not None else self._load_rows()
        self.questions = [r['question'] for r in self.rows]
        self.corpus = [tokenize(q) for q in self.questions]
        self.bm25 = BM25L(self.corpus, k1=self.k1, b=self.b, delta=self.delta)
        self.center, self.scale = self._calibrate()
        self.logger.info(
            f'BM25L 初始化完成: {len(self.rows)} 条 FAQ, 归一化锚点 center={self.center:.3f}, '
            f'scale={self.scale:.3f}')

    # todo 1. 数据加载
    def _load_rows(self):
        if self.mysql_client is not None:
            try:
                rows = self.mysql_client.fetch_faq_rows()
                if rows:
                    return rows
                self.logger.warning('MySQL 中 FAQ 为空')
            except Exception as e:
                self.logger.error(f'从 MySQL 读取 FAQ 失败, 尝试回退 CSV: {e}')

        if os.path.exists(self.csv_fallback):
            import pandas as pd
            df = pd.read_csv(self.csv_fallback)
            rows = [{
                'question': str(r['问题']),
                'answer': str(r['答案']),
                'doc_type': str(r.get('资料类型', 'spec') or 'spec'),
                'std_no': str(r.get('标准号', '') or ''),
                'clause_no': str(r.get('条文号', '') or ''),
                'version': str(r.get('版本', '') or ''),
            } for _, r in df.iterrows()]
            self.logger.warning(f'FAQ 使用本地 CSV 降级数据: {self.csv_fallback}')
            return rows

        self.logger.warning('FAQ 无可用数据(MySQL 与 CSV 均不可用)')
        return []

    # todo 2. 归一化标定
    def _calibrate(self):
        """用每条 FAQ 提问自身打分的中位数做锚点, 把无上界的 BM25 分数映射到可解释的 0~1."""
        if not self.corpus:
            return 0.0, conf.FAQ_SCALE_FLOOR
        self_scores = []
        for i, tokens in enumerate(self.corpus):
            if tokens:
                self_scores.append(float(self.bm25.get_scores(tokens)[i]))
        if not self_scores:
            return 0.0, conf.FAQ_SCALE_FLOOR
        median = float(np.median(self_scores))
        # 精确命中 -> 约 0.9; 低于中位数的 45% -> 0.5 以下; 尺度下限防止小语料抖动
        center = 0.45 * median
        scale = max(0.25 * median, conf.FAQ_SCALE_FLOOR)
        return center, scale

    def _confidence(self, raw_score, all_scores=None):
        if conf.FAQ_NORMALIZE == 'minmax' and all_scores is not None and len(all_scores):
            low, high = float(np.min(all_scores)), float(np.max(all_scores))
            normalized = (raw_score - low) / (high - low) if high > low else 0.0
            return normalized
        # 默认 sigmoid: 有界、单调, 且跨 FAQ 规模可迁移
        return 1.0 / (1.0 + math.exp(-(raw_score - self.center) / max(self.scale, 1e-6)))

    # todo 3. 检索
    def search_faq(self, query, threshold=None, doc_type=None):
        """
        在 FAQ 库里做精确匹配.
        :return: dict(答案/命中问题/置信度/标准号/条文号) 或 None
        """
        if not query or not self.rows:
            return None
        threshold = conf.FAQ_THRESHOLD if threshold is None else threshold
        query_tokens = expand_tokens(tokenize(query))
        if not query_tokens:
            return None

        scores = self.bm25.get_scores(query_tokens)
        if doc_type:
            # 资料类型过滤: 不匹配的置为 -1, 不影响其它类型的 FAQ 命中
            scores = np.array([
                s if (self.rows[i].get('doc_type') or 'spec') == doc_type else -1.0
                for i, s in enumerate(scores)
            ])
        if not len(scores) or float(np.max(scores)) <= 0:
            return None

        best_idx = int(np.argmax(scores))
        raw = float(scores[best_idx])
        confidence = self._confidence(raw, scores)
        # minmax 模式下最高分必然是 1.0, 所以额外要求原始分不低于锚点, 否则阈值形同虚设
        if raw < self.center:
            return None
        if confidence < threshold:
            self.logger.info(f'FAQ 未过阈值: raw={raw:.3f}, conf={confidence:.3f} < {threshold}')
            return None

        row = self.rows[best_idx]
        self.logger.info(f'FAQ 命中: "{row["question"][:30]}" raw={raw:.3f}, conf={confidence:.3f}')
        return {
            'source': 'faq',
            'answer': row['answer'],
            'question': row['question'],
            'doc_type': row.get('doc_type', ''),
            'std_no': row.get('std_no', ''),
            'clause_no': row.get('clause_no', ''),
            'version': row.get('version', ''),
            'raw_score': raw,
            'confidence': confidence,
        }

    def search(self, query, threshold=None, doc_type=None):
        """兼容旧调用: 返回 (答案, 是否需要走 RAG)."""
        hit = self.search_faq(query, threshold=threshold, doc_type=doc_type)
        if hit:
            return hit['answer'], False
        return None, True


if __name__ == '__main__':
    # 离线自测: 直接注入两行, 验证归一化行为
    demo_rows = [
        {'question': '35kV侧要不要设母线电压互感器', 'answer': '应装设母线电压互感器，用于测量、保护及同期。',
         'doc_type': 'standard', 'std_no': '', 'clause_no': '1.1', 'version': '2026.11'},
        {'question': '手车柜检修通道留多少', 'answer': '柜后检修通道净宽不应小于1000mm。',
         'doc_type': 'manual', 'std_no': '', 'clause_no': '2.2', 'version': '2026.11'},
    ]
    searcher = BM25Search(rows=demo_rows)
    for q in ['35kV侧要不要设母线电压互感器', '35kV母线要不要装PT', '储能电站消防怎么设计']:
        print(q, '->', searcher.search_faq(q))
