# 该脚本已由 rag_qa/core/rag_system.py 取代, 这里只保留导入别名, 避免旧代码 import 失败.
# 参数说明: RAGSystem(vector_store, llm, history=...) 等用法保持不变, 但内部已改为 PowerRAG 链路.

from rag_qa.core.rag_system import RAGSystem

__all__ = ['RAGSystem']
