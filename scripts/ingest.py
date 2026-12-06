# 该脚本用于: 资料入库(离线重操作).
# 流程: 解析 -> 条文定界 -> 父子块 -> BGE-M3 稠密/稀疏向量 -> Milvus upsert.
# 用法:
#   python scripts/ingest.py                      # 处理 rag_qa/data/power_data 下全部资料类型
#   python scripts/ingest.py --path xxx.pdf --doc-type spec
#   python scripts/ingest.py --rebuild            # 换库版本/改 schema 后重建集合
# 说明: 入库不占用在线问答; 重复入库按 (parent_id|text) 哈希 upsert, 不会产生重复记录.

import argparse
import os
import sys
import time

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from base.config import config as conf
from base.logger import logger
from rag_qa.core.document_processor import process_all_data, process_documents, process_file
from rag_qa.core.vector_store import VectorStore


def build_chunks(path, doc_type):
    """按路径形态选择处理方式, 返回 (子块, 统计)."""
    if not path:
        chunks, stats = process_all_data()
        return chunks, stats

    path = os.path.abspath(path)
    if os.path.isdir(path):
        chunks = process_documents(path, doc_type=doc_type)
    else:
        chunks = process_file(path, doc_type=doc_type)
    stats = {doc_type: len(chunks)}
    return chunks, stats


def summarize(chunks, stats):
    mandatory = sum(1 for c in chunks if c.metadata.get('is_mandatory'))
    superseded = sum(1 for c in chunks if c.metadata.get('std_status') == 'superseded')
    tables = sum(1 for c in chunks if c.metadata.get('content_type') == 'table_row')
    clauses = {c.metadata.get('parent_id') for c in chunks if c.metadata.get('clause_no')}
    logger.info(f'子块 {len(chunks)} | 条文 {len(clauses)} | 表格行 {tables} | 强条 {mandatory} | 作废版本 {superseded}')
    logger.info(f'按资料类型: {stats}')
    return {
        'chunks': len(chunks), 'clauses': len(clauses), 'tables': tables,
        'mandatory': mandatory, 'superseded': superseded, 'by_doc_type': stats,
    }


def main():
    parser = argparse.ArgumentParser(description='PowerRAG 资料入库')
    parser.add_argument('--path', default=None, help='文件或目录; 缺省处理 power_data 全部资料')
    parser.add_argument('--doc-type', default='spec', choices=conf.DOC_TYPES, help='资料类型')
    parser.add_argument('--rebuild', action='store_true', help='删除并重建集合(换库版本时用)')
    parser.add_argument('--batch-size', type=int, default=None, help='向量化批大小')
    parser.add_argument('--dry-run', action='store_true', help='只解析分块, 不写向量库')
    args = parser.parse_args()

    start = time.time()
    logger.info(f'开始入库: path={args.path or conf.POWER_DATA_DIR}, doc_type={args.doc_type}, '
                f'rebuild={args.rebuild}, library_version={conf.LIBRARY_VERSION}')

    chunks, stats = build_chunks(args.path, args.doc_type)
    if not chunks:
        logger.error('没有可入库的子块, 请检查语料目录与文件格式')
        return 2
    summary = summarize(chunks, stats)

    if args.dry_run:
        logger.info(f'干跑结束, 未写入. 耗时 {time.time() - start:.1f}s')
        return 0

    store = VectorStore(recreate=args.rebuild)
    written = store.add_documents(chunks, batch_size=args.batch_size)
    logger.info(f'入库完成: 写入 {written} 条, 集合 {store.collection_name} 现有 {store.count()} 条, '
                f'耗时 {time.time() - start:.1f}s')
    summary['written'] = written
    summary['collection'] = store.collection_name
    summary['count'] = store.count()
    print(summary)
    return 0


if __name__ == '__main__':
    sys.exit(main())
