# 该文件用于帮助 rag_qa 这个 Python 包管理内部模块, 方便其它包调用.
# PowerRAG 之后, RAG 主链路只保留 core/rag_system.py 一份实现, new_rag_system.py 仅作兼容别名.

import os
import sys

current_dir = os.path.abspath(__file__)
rag_qa_path = os.path.dirname(current_dir)
if rag_qa_path not in sys.path:
    sys.path.insert(0, rag_qa_path)

# 具体的导包动作
from core.prompts import RAGPrompts          # RAG 系统的提示语
from core.vector_store import VectorStore    # 向量存储与混合检索
from core.rag_system import RAGSystem        # RAG 主链路(分类/策略/检索/生成/引用校验)
