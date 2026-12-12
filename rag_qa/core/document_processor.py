# 该脚本用于: 文档装载与条文级分块(PowerRAG 版).
# 改造点(相对 EduRAG):
#   1. 目录语义从"学科(ai/java/...)"改成"资料类型(spec/manual/standard/note)";
#   2. 标准号从文件名或正文首行识别, 补全版本状态/实施日期/强条标记等元数据;
#   3. 切分不再直接按字数切, 而是交给 clause_splitter 做"条文定界 -> 条内切子块 / 表格按行成块";
#   4. 输出统一带来源与时间戳, 支持增量入库与溯源.

import os
import sys
from datetime import datetime

# 直接以脚本运行时, 把项目根目录加入 sys.path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders.markdown import UnstructuredMarkdownLoader

from base.config import Config
from base.logger import logger
from rag_qa.core.clause_splitter import split_document
from rag_qa.core.standards import (extract_mandatory_clauses, get_standard,
                                   normalize_std_no, parse_std_no_from_text)
from rag_qa.edu_document_loaders import OCRPDFLoader, OCRDOCLoader, OCRPPTLoader, OCRIMGLoader

conf = Config()

# todo 1. 按扩展名分派解析器
document_loaders = {
    '.txt': TextLoader,
    '.pdf': OCRPDFLoader,
    '.docx': OCRDOCLoader,
    '.ppt': OCRPPTLoader,
    '.pptx': OCRPPTLoader,
    '.jpg': OCRIMGLoader,
    '.jpeg': OCRIMGLoader,
    '.png': OCRIMGLoader,
    '.md': UnstructuredMarkdownLoader,
}


def _detect_std_no(file_path, text):
    """标准号识别: 优先文件名, 其次正文里显式声明的 "标准编号：X".
    不从正文里随便抓标准号, 否则设计说明里"引用某规范"会被误当成该文档的标准号.
    """
    stem = os.path.splitext(os.path.basename(file_path))[0]
    std_no = parse_std_no_from_text(stem.replace('_', ' '))
    if std_no:
        return std_no
    import re
    m = re.search(r'标准编号\s*[:：]\s*([^\n]{4,40})', (text or '')[:800])
    if m:
        return parse_std_no_from_text(m.group(1))
    return ''


def _detect_doc_title(file_path, std_no):
    """文档标题: 文件名去掉标准号前缀."""
    stem = os.path.splitext(os.path.basename(file_path))[0].replace('_', ' ').strip()
    if std_no:
        for token in (std_no, std_no.replace(' ', '_'), std_no.replace('/', '_')):
            stem = stem.replace(token, ' ')
        # 文件名里常见的 "GB T 51048-2025" 写法也去掉
        import re
        stem = re.sub(r'^(GB|DL|NB|JGJ|CJJ)\s*/?\s*T?\s*\d{3,5}(?:\.\d+)?\s*-\s*\d{4}\s*', '', stem)
    return ' '.join(stem.split()) or os.path.basename(file_path)


def _check_mandatory_clauses(std_no, text, source):
    """入库时从公告页抽强条清单, 与 standards.py 登记表比对, 只提醒不自动改表.

    强条以住建部公告为准: 抽取结果可能因 OCR 缺漏而不完整,
    因此差异一律打日志请人工核对, 不直接写入登记表.
    """
    if not std_no:
        return
    found = extract_mandatory_clauses(text)
    if not found:
        return  # 未识别到公告声明(无强条的标准或公告页缺失), 不打扰
    info = get_standard(std_no)
    registered = set((info or {}).get('mandatory_clauses', []))
    found_set = set(found)
    missing = sorted(found_set - registered)
    extra = sorted(registered - found_set)
    if missing:
        logger.warning(
            f'{source}: 公告页提取到强条 {sorted(found_set)}, '
            f'登记表缺少 {missing}, 请核对公告原文后补入 standards.py 的 mandatory_clauses')
    elif extra:
        logger.info(
            f'{source}: 登记表强条比公告提取多 {extra}'
            f'(OCR 可能未读全公告页), 请以公告原文人工核对')
    else:
        logger.info(f'{source}: 强条清单与公告一致({len(found_set)} 条)')


def _load_file(file_path):
    """按扩展名装载单个文件, 返回纯文本(多页则拼接)."""
    ext = os.path.splitext(file_path)[1].lower()
    loader_class = document_loaders.get(ext)
    if loader_class is None:
        raise ValueError(f'不支持的文件类型: {ext}')
    if ext == '.txt':
        loader = loader_class(file_path, encoding='utf-8')
    else:
        loader = loader_class(file_path)
    docs = loader.load()
    return '\n'.join(d.page_content for d in docs if d.page_content)


def load_documents_from_directory(directory_path, doc_type='spec'):
    """
    递归加载目录下所有支持类型文件, 并补全文档级元数据.
    :param directory_path: 目录绝对/相对路径
    :param doc_type: 资料类型(spec/manual/standard/note)
    :return: list[dict], 每项含 text 与元数据
    """
    documents = []
    if not os.path.isdir(directory_path):
        logger.warning(f'目录不存在: {directory_path}')
        return documents

    for root, _, files in os.walk(directory_path):
        for file in files:
            file_path = os.path.join(root, file)
            ext = os.path.splitext(file)[1].lower()
            if ext not in document_loaders:
                logger.warning(f'跳过不支持的文件类型: {file_path}')
                continue
            try:
                text = _load_file(file_path)
                if not text.strip():
                    logger.warning(f'文件解析为空, 跳过: {file_path}')
                    continue
                std_no = normalize_std_no(_detect_std_no(file_path, text))
                _check_mandatory_clauses(std_no, text, os.path.basename(file_path))
                documents.append({
                    'text': text,
                    'meta': {
                        'std_no': std_no,
                        'doc_type': doc_type,
                        'doc_title': _detect_doc_title(file_path, std_no),
                        # source 保留给人看的出处, 回答里会输出
                        'source': os.path.basename(file_path),
                        'file_path': file_path,
                        'timestamp': datetime.now().isoformat(timespec='seconds'),
                    },
                })
                logger.info(f'解析成功: {file_path} ({len(text)} 字)')
            except Exception as e:
                logger.error(f'解析失败: {file_path} -> {e}')
    return documents


def process_documents(directory_path, doc_type='spec', child_chunk_size=None):
    """
    加载目录并切成条文级子块.
    :param directory_path: 资料目录
    :param doc_type: 资料类型
    :param child_chunk_size: 子块长度上限(默认取配置)
    :return: list[Document] 子块列表
    """
    documents = load_documents_from_directory(directory_path, doc_type)
    logger.info(f'目录 {directory_path} 加载文档数: {len(documents)}')

    child_chunks = []
    for item in documents:
        chunks = split_document(item['text'], item['meta'], child_chunk_size=child_chunk_size)
        logger.info(f"文档 {item['meta']['source']} -> {len(chunks)} 个子块, "
                    f"标准号={item['meta']['std_no'] or '未识别'}")
        child_chunks.extend(chunks)

    logger.info(f'切分完成, 子块总数: {len(child_chunks)}')
    return child_chunks


def process_file(file_path, doc_type='spec', child_chunk_size=None):
    """处理单个文件(入库接口按文件增量更新时用)."""
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f'文件不存在: {file_path}')
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in document_loaders:
        raise ValueError(f'不支持的文件类型: {ext}')
    text = _load_file(file_path)
    std_no = normalize_std_no(_detect_std_no(file_path, text))
    _check_mandatory_clauses(std_no, text, os.path.basename(file_path))
    meta = {
        'std_no': std_no,
        'doc_type': doc_type,
        'doc_title': _detect_doc_title(file_path, std_no),
        'source': os.path.basename(file_path),
        'file_path': file_path,
        'timestamp': datetime.now().isoformat(timespec='seconds'),
    }
    return split_document(text, meta, child_chunk_size=child_chunk_size)


def process_all_data(data_root=None):
    """
    处理 power_data 下所有资料类型目录.
    :return: (子块列表, 统计字典)
    """
    data_root = data_root or conf.POWER_DATA_DIR
    all_chunks, stats = [], {}
    for doc_type in conf.DOC_TYPES:
        dir_path = os.path.join(data_root, doc_type)
        if not os.path.isdir(dir_path):
            continue
        chunks = process_documents(dir_path, doc_type)
        all_chunks.extend(chunks)
        stats[doc_type] = len(chunks)
    return all_chunks, stats


if __name__ == '__main__':
    # chunks, stats = process_all_data()
    # print('各资料类型子块数:', stats)
    # print('子块总数:', len(chunks))
    # if chunks:
    #     print('示例元数据:', chunks[0].metadata)
    #     print('示例内容:', chunks[0].page_content[:200])
    chunks = process_file('../data/power_data/spec/GB T 51048-2025 电化学储能电站设计标准.pdf')
    print(chunks[0].metadata)
