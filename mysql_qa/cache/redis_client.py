# 该脚本用于: Redis 缓存(PowerRAG 版).
# 改造点:
#   1. 缓存键由 "查询哈希 + 库版本 + 资料类型" 共同构成: 换版后旧答案自动失效, 不会继续返回旧条文;
#   2. 存的是结构化结果(答案/引用/策略/置信度), 不是裸字符串, 便于前端展示依据;
#   3. 增加限流计数, 供接口层做简单的调用保护.

import hashlib
import json
import os
import sys

import redis

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from base import Config, logger


class RedisClient:
    def __init__(self):
        self.logger = logger
        self.config = Config()
        self.prefix = self.config.CACHE_PREFIX
        self.version = self.config.LIBRARY_VERSION
        self.ttl = self.config.CACHE_TTL
        self.client = redis.StrictRedis(
            host=self.config.REDIS_HOST,
            port=self.config.REDIS_PORT,
            password=self.config.REDIS_PASSWORD,
            db=self.config.REDIS_DB,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        # 真正建立连接时才报错, 交给上层决定是否降级
        self.client.ping()
        self.logger.info('Redis 连接成功')

    # todo 1. 键设计
    @staticmethod
    def _hash(text):
        return hashlib.sha256(str(text).strip().lower().encode('utf-8')).hexdigest()[:24]

    def cache_key(self, kind, query, doc_type=''):
        """缓存键: powerrag:{kind}:{库版本}:{资料类型}:{查询哈希}."""
        return f'{self.prefix}:{kind}:{self.version}:{doc_type or "all"}:{self._hash(query)}'

    # todo 2. 通用读写
    def set_data(self, key, value, ttl=None):
        try:
            self.client.set(key, json.dumps(value, ensure_ascii=False), ex=ttl or self.ttl)
            return True
        except redis.RedisError as e:
            self.logger.error(f'Redis 写入失败: {e}')
            return False

    def get_data(self, key):
        try:
            data = self.client.get(key)
            return json.loads(data) if data else None
        except redis.RedisError as e:
            self.logger.error(f'Redis 读取失败: {e}')
            return None

    # todo 3. 问答结果缓存
    def get_answer(self, query, doc_type=''):
        """返回结构化的问答结果(含 citations/strategy/confidence), 未命中返回 None."""
        payload = self.get_data(self.cache_key('answer', query, doc_type))
        if payload:
            self.logger.info(f'缓存命中: {query[:30]}')
        return payload

    def set_answer(self, query, payload, doc_type='', ttl=None):
        return self.set_data(self.cache_key('answer', query, doc_type), payload, ttl=ttl)

    def invalidate_answer(self, query, doc_type=''):
        try:
            self.client.delete(self.cache_key('answer', query, doc_type))
        except redis.RedisError as e:
            self.logger.error(f'Redis 删除失败: {e}')

    # todo 4. 限流计数
    def incr_rate(self, identity, window=60, limit=30):
        """
        简单固定窗口限流: 返回 (是否放行, 当前计数).
        :param identity: 限流维度, 例如客户端 IP
        :param window: 窗口秒数
        :param limit: 窗口内允许次数
        """
        key = f'{self.prefix}:rate:{identity}:{window}'
        try:
            count = self.client.incr(key)
            if count == 1:
                self.client.expire(key, window)
            return count <= limit, count
        except redis.RedisError as e:
            self.logger.error(f'Redis 限流失败: {e}')
            return True, 0

    def ping(self):
        try:
            return bool(self.client.ping())
        except redis.RedisError:
            return False


if __name__ == '__main__':
    client = RedisClient()
    client.set_answer('测试问题', {'answer': '测试答案'}, doc_type='spec', ttl=60)
    print(client.get_answer('测试问题', doc_type='spec'))
