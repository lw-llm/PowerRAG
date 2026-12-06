# 该脚本用于: 上线前/改动后的冒烟自检.
# 检查项: 依赖可达性 -> 语料分块 -> 集合条数 -> FAQ 命中/不误报 -> 引用与版本规则 -> (可选)整链问答.
# 用法:
#   python scripts/smoke_test.py            # 结构化自检(不加载大模型)
#   python scripts/smoke_test.py --with-rag # 追加一条真实条文问答(会加载 BGE-M3/精排)

import argparse
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from base.config import config as conf
from mysql_qa.cache.redis_client import RedisClient
from mysql_qa.db.mysql_client import MySQLClient
from mysql_qa.retrieval.bm25_search import BM25Search
from rag_qa.core.document_processor import process_all_data
from rag_qa.core.standards import STANDARDS, all_current_standards
from pymilvus import MilvusClient

RESULTS = []

FAQ_HIT_QUESTIONS = [
    '25平方铜芯电缆空气中载流量是多少',
    '手车柜检修通道留多少',
    '35kV侧要不要设母线PT',
]
FAQ_MISS_QUESTIONS = [
    '今天成都天气怎么样',
    'Python 的装饰器怎么写',
    '变压器油色谱三比值法怎么判断故障类型',
]


def check(name, ok, detail=''):
    RESULTS.append((name, bool(ok), detail))
    print(('[PASS] ' if ok else '[FAIL] ') + name + (f' | {detail}' if detail else ''))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--with-rag', action='store_true', help='追加整链条文问答')
    args = parser.parse_args()

    # 1. 依赖
    mysql = MySQLClient()
    check('MySQL 可连接', mysql.ping())
    faq_rows = mysql.fetch_faq_rows()
    check('FAQ 已入库', len(faq_rows) >= 60, f'{len(faq_rows)} 条')

    redis = RedisClient()
    check('Redis 可连接', redis.ping(), f'{conf.REDIS_HOST}:{conf.REDIS_PORT}')

    client = MilvusClient(uri=f'http://{conf.MILVUS_HOST}:{conf.MILVUS_PORT}',
                          db_name=conf.MILVUS_DATABASE_NAME)
    count = client.query(conf.MILVUS_COLLECTION_NAME, filter='id != ""',
                         output_fields=['count(*)'])[0]['count(*)']
    check('Milvus 集合有数据', count > 0, f'{conf.MILVUS_COLLECTION_NAME}: {count} 条')

    # 2. 语料分块
    chunks, stats = process_all_data()
    mandatory = sum(1 for c in chunks if c.metadata.get('is_mandatory'))
    superseded = sum(1 for c in chunks if c.metadata.get('std_status') == 'superseded')
    check('条文级分块', len(chunks) > 0, f'{len(chunks)} 子块 / {stats}')
    check('强条标记存在', mandatory > 0, f'{mandatory} 条')
    check('作废版本可入库(用于换版提示)', superseded > 0, f'{superseded} 条')
    check('标准登记表与语料一致',
          {c.metadata.get('std_no') for c in chunks if c.metadata.get('std_no')}
          <= set(STANDARDS), f'现行 {len(all_current_standards())} 部')

    # 3. FAQ 命中与不误报(阈值已做有界归一化)
    bm25 = BM25Search(redis, mysql)
    hits = [bm25.search_faq(q) for q in FAQ_HIT_QUESTIONS]
    check('FAQ 命中库内问题', all(hits), f'{sum(1 for h in hits if h)}/{len(hits)}')
    misses = [bm25.search_faq(q) for q in FAQ_MISS_QUESTIONS]
    check('FAQ 不误报库外问题', all(m is None for m in misses),
          f'{sum(1 for m in misses if m is None)}/{len(misses)} 正确拒识')

    # 4. 整链问答(可选)
    if args.with_rag:
        from power_qa import PowerQASystem
        qa = PowerQASystem(auto_init=True)
        result = qa.answer('GB 50054-2011 第3.1.4条怎么规定的', use_cache=False)
        check('整链条文问答有返回', bool(result.get('answer')), result.get('strategy', ''))
        check('问答带引用来源', bool(result.get('sources')),
              str([s.get('citation') for s in result.get('sources', [])][:2]))
        check('引用校验通过', result.get('citation_ok') is not False,
              str(result.get('citation_issues')))

    failed = [r for r in RESULTS if not r[1]]
    print(f'\n共 {len(RESULTS)} 项, 失败 {len(failed)} 项')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
