# base 包: 配置与日志的稳定导出入口.
# 改造点: 原来用 `from logger import logger` 的写法依赖 sys.path 注入,
#         在包内被 `from base import Config, logger` 引用时拿到的是"模块"而不是日志对象,
#         导致 MySQL/Redis 初始化时报 `module 'base.logger' has no attribute 'info'`.
#         这里统一改成绝对导入, 对外只暴露 Config / config / logger.

from base.config import Config, config
from base.logger import logger

__all__ = ['Config', 'config', 'logger']
