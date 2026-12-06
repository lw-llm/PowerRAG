# 该脚本用于: 日志设置.
# 改造点: 每条日志带请求追踪标识(trace_id), 便于把 "缓存 -> FAQ -> 分类 -> 检索 -> 精排 -> 生成" 六段串起来看耗时.

import contextvars
import logging
import os
import uuid

from base.config import config as conf


# todo 1. 请求追踪标识: 用 contextvar 保存, 协程/线程内自动透传
_trace_id_var = contextvars.ContextVar('trace_id', default='-')


def new_trace_id():
    """生成并绑定一个新的请求追踪标识, 返回该标识."""
    trace_id = uuid.uuid4().hex[:12]
    _trace_id_var.set(trace_id)
    return trace_id


def set_trace_id(trace_id):
    """绑定外部传入的追踪标识(例如网关下发的 request-id)."""
    _trace_id_var.set(trace_id or '-')


def get_trace_id():
    return _trace_id_var.get()


class TraceIdFilter(logging.Filter):
    """把 contextvar 里的 trace_id 注入日志记录, 格式串里可直接用 %(trace_id)s."""

    def filter(self, record):
        record.trace_id = _trace_id_var.get()
        return True


# todo 2. 日志配置函数
def setup_logger(log_file=None):
    """
    创建并返回日志记录器: 同时输出控制台与文件.
    :param log_file: 日志文件路径, 默认取配置里的 logs/powerrag.log
    :return: 日志记录器
    """
    log_file = log_file or conf.LOG_FILE
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logger = logging.getLogger('PowerRAG')
    logger.setLevel(logging.INFO)
    # 避免重复添加 handler(模块被多次导入时)
    if not logger.handlers:
        formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-7s | %(trace_id)s | %(module)s | %(message)s')

        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.addFilter(TraceIdFilter())
        console_handler.setFormatter(formatter)

        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_handler.addFilter(TraceIdFilter())
        file_handler.setFormatter(formatter)

        logger.addHandler(console_handler)
        logger.addHandler(file_handler)
    return logger


# todo 3. 项目启动时初始化, 其它模块直接 from base.logger import logger 使用
logger = setup_logger()
