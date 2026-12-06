# 该脚本用于: PowerRAG 的配置管理.
# 改造点: 在 EduRAG 原有配置上增加 库版本、融合权重、FAQ 阈值、拒答阈值、分类器阈值、缓存 TTL 等可调项,
#         并要求所有阈值/权重/路径都从配置文件读取, 不允许散落在代码里.

import configparser
import json
import os


# todo 1. 路径计算
current_file_path = os.path.abspath(__file__)
current_dir_path = os.path.dirname(current_file_path)
project_root = os.path.dirname(current_dir_path)
config_file_path = os.path.join(project_root, 'config.ini')


# todo 2. 配置解析类
class Config:
    def __init__(self, config_file=config_file_path):
        # 1. 创建解析器, 启用扩展插值(支持 ${section:key})
        self.config = configparser.ConfigParser(interpolation=configparser.ExtendedInterpolation())
        self.PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
        self.LOG_DIR = os.path.join(self.PROJECT_ROOT, 'logs')
        self.DATA_DIR = os.path.join(self.PROJECT_ROOT, 'rag_qa', 'data')
        self.MODELS_DIR = os.path.join(self.PROJECT_ROOT, 'rag_qa', 'models')
        self.DOCUMENT_LOADERS_DIR = os.path.join(self.PROJECT_ROOT, 'rag_qa', 'edu_document_loaders')
        # 电力语料根目录: 下面按 spec / manual / standard / note 分目录
        self.POWER_DATA_DIR = os.path.join(self.DATA_DIR, 'power_data')

        if config_file is None:
            config_file = config_file_path
        # 2. 读取配置文件
        self.config.read(config_file, encoding='utf-8')

        # 3. 应用配置
        self.APP_NAME = self.config.get('app', 'name', fallback='PowerRAG')
        # 库版本: 进入缓存键与检索过滤, 换版必须改
        self.LIBRARY_VERSION = self.config.get('app', 'library_version', fallback='2026.11')
        # 资料类型(替代原来的"学科"概念)
        self.DOC_TYPES = json.loads(
            self.config.get('app', 'valid_doc_types', fallback='["spec", "manual", "standard", "note"]')
        )
        self.DOC_TYPE_NAMES = json.loads(
            self.config.get('app', 'doc_type_names',
                            fallback='{"spec": "规范", "manual": "设备手册", "standard": "院标", "note": "设计说明"}')
        )
        self.BOUNDARY_NOTE = self.config.get(
            'app', 'boundary_note',
            fallback='系统只提供条文依据, 不给出结论性参数, 取值由设计人核定')
        self.CUSTOMER_SERVICE_PHONE = self.config.get('app', 'customer_service_phone', fallback='028-86000000')

        # 4. MySQL 配置
        self.MYSQL_HOST = os.getenv('MYSQL_HOST', self.config.get('mysql', 'host', fallback='localhost'))
        self.MYSQL_USER = os.getenv('MYSQL_USER', self.config.get('mysql', 'user', fallback='root'))
        self.MYSQL_PASSWORD = os.getenv('MYSQL_PASSWORD', self.config.get('mysql', 'password', fallback=''))
        self.MYSQL_DATABASE = os.getenv('MYSQL_DATABASE', self.config.get('mysql', 'database', fallback='powerrag'))

        # 5. Redis 配置
        self.REDIS_HOST = os.getenv('REDIS_HOST', self.config.get('redis', 'host', fallback='localhost'))
        self.REDIS_PORT = int(os.getenv('REDIS_PORT', self.config.get('redis', 'port', fallback=6379)))
        self.REDIS_PASSWORD = os.getenv('REDIS_PASSWORD', self.config.get('redis', 'password', fallback=''))
        self.REDIS_DB = int(os.getenv('REDIS_DB', self.config.get('redis', 'db', fallback=0)))
        self.CACHE_PREFIX = self.config.get('redis', 'key_prefix', fallback='powerrag')
        self.CACHE_TTL = self.config.getint('redis', 'ttl', fallback=86400)

        # 6. Milvus 配置
        self.MILVUS_HOST = os.getenv('MILVUS_HOST', self.config.get('milvus', 'host', fallback='localhost'))
        self.MILVUS_PORT = os.getenv('MILVUS_PORT', self.config.get('milvus', 'port', fallback='19530'))
        self.MILVUS_DATABASE_NAME = os.getenv(
            'MILVUS_DATABASE_NAME', self.config.get('milvus', 'database_name', fallback='powerrag'))
        self.MILVUS_COLLECTION_NAME = os.getenv(
            'MILVUS_COLLECTION_NAME', self.config.get('milvus', 'collection_name', fallback='powerrag_spec_v1'))

        # 7. LLM 配置
        # 优先级: POWERRAG_DASHSCOPE_API_KEY(部署覆盖) > config.ini > DASHSCOPE_API_KEY(兼容旧用法).
        # 本机/容器常残留一个旧 Key, 直接读环境变量会把它当成新 Key, 导致 401.
        self.LLM_MODEL = self.config.get('llm', 'model', fallback='qwen4-max')
        config_key = self.config.get('llm', 'dashscope_api_key', fallback='').strip()
        if config_key.startswith('sk-your'):
            config_key = ''
        self.DASHSCOPE_API_KEY = (
            os.getenv('POWERRAG_DASHSCOPE_API_KEY')
            or config_key
            or os.getenv('DASHSCOPE_API_KEY', '记得改成你的密钥'))
        self.DASHSCOPE_BASE_URL = self.config.get(
            'llm', 'dashscope_base_url', fallback='https://dashscope.aliyuncs.com/compatible-mode/v1')
        # qwen4-max 等混合思考模型默认先思考; 法规问答关闭可明显降延迟
        self.LLM_ENABLE_THINKING = self.config.getboolean('llm', 'enable_thinking', fallback=False)
        self.LLM_MAX_TOKENS = self.config.getint('llm', 'max_tokens', fallback=1024)
        # RAGAS 裁判模型调用次数远多于生成, 默认用更便宜/更快的模型
        self.RAGAS_JUDGE_MODEL = os.getenv(
            'RAGAS_JUDGE_MODEL',
            self.config.get('llm', 'ragas_judge_model', fallback=self.LLM_MODEL))

        # 8. 检索参数
        self.RETRIEVAL_K = self.config.getint('retrieval', 'retrieval_k', fallback=8)
        self.CANDIDATE_M = self.config.getint('retrieval', 'candidate_m', fallback=4)
        self.PARENT_CHUNK_SIZE = self.config.getint('retrieval', 'parent_chunk_size', fallback=1200)
        self.CHILD_CHUNK_SIZE = self.config.getint('retrieval', 'child_chunk_size', fallback=300)
        self.CHUNK_OVERLAP = self.config.getint('retrieval', 'chunk_overlap', fallback=50)
        self.DENSE_WEIGHT = self.config.getfloat('retrieval', 'dense_weight', fallback=0.6)
        self.SPARSE_WEIGHT = self.config.getfloat('retrieval', 'sparse_weight', fallback=0.4)
        self.FILTER_CURRENT_ONLY = self.config.getboolean('retrieval', 'filter_current_only', fallback=True)

        # 9. 精排与拒答
        self.RERANK_SKIP_LT = self.config.getint('rerank', 'skip_when_lt', fallback=2)
        self.RERANK_REJECT_THRESHOLD = self.config.getfloat('rerank', 'reject_threshold', fallback=0.35)

        # 10. FAQ(BM25L) 参数
        self.FAQ_THRESHOLD = self.config.getfloat('faq', 'threshold', fallback=0.72)
        self.FAQ_NORMALIZE = self.config.get('faq', 'normalize', fallback='sigmoid').strip().lower()
        self.BM25_K1 = self.config.getfloat('faq', 'k1', fallback=1.2)
        self.BM25_B = self.config.getfloat('faq', 'b', fallback=0.75)
        self.BM25_DELTA = self.config.getfloat('faq', 'delta', fallback=0.5)
        self.FAQ_SCALE_FLOOR = self.config.getfloat('faq', 'scale_floor', fallback=0.5)

        # 11. 意图分类器
        self.CLASSIFIER_MODEL_DIR = os.path.join(
            self.MODELS_DIR, self.config.get('classifier', 'model_name',
                                             fallback='bert_query_classifier_power'))
        self.CLASSIFIER_MIN_CONFIDENCE = self.config.getfloat('classifier', 'min_confidence', fallback=0.65)

        # 12. 入库
        self.INGEST_BATCH_SIZE = self.config.getint('ingest', 'batch_size', fallback=16)

        # 13. 日志
        self.LOG_FILE = os.path.join(self.LOG_DIR, 'powerrag.log')

        # ---- 兼容旧代码的属性别名(EduRAG 时代的调用方仍可跑) ----
        self.VALID_SOURCES = self.DOC_TYPES
        self.EDU_DOCUMENT_LOADERS_DIR = self.DOCUMENT_LOADERS_DIR


config = Config()


if __name__ == '__main__':
    print(f'app={config.APP_NAME}, version={config.LIBRARY_VERSION}')
    print(f'doc_types={config.DOC_TYPES} -> {config.DOC_TYPE_NAMES}')
    print(f'mysql={config.MYSQL_HOST}/{config.MYSQL_DATABASE}, redis={config.REDIS_HOST}:{config.REDIS_PORT}')
    print(f'milvus={config.MILVUS_HOST}:{config.MILVUS_PORT}/{config.MILVUS_COLLECTION_NAME}')
    print(f'weights: dense={config.DENSE_WEIGHT}, sparse={config.SPARSE_WEIGHT}')
    print(f'faq: threshold={config.FAQ_THRESHOLD}, normalize={config.FAQ_NORMALIZE}, k1/b/delta='
          f'{config.BM25_K1}/{config.BM25_B}/{config.BM25_DELTA}')
    print(f'reject={config.RERANK_REJECT_THRESHOLD}, classifier_min_conf={config.CLASSIFIER_MIN_CONFIDENCE}')
