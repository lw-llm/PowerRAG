# 该脚本用于: MySQL 数据访问层(PowerRAG 版).
# 表设计:
#   power_faq           FAQ 库(替代原来的 jpkb 表): 问题/答案/资料类型/标准号/条文号/版本
#   power_conversation  会话历史(带引用与策略, 供多轮指代与复盘)
#   power_pending_clause 条文补录待办: 低置信拒答的问题落这里, 知识库随使用增长
#   power_feedback      点踩与留言: 评测集候选来源
# 说明: 首次运行会自动建库建表; MySQL 不可用时由上层降级(FAQ 回退 CSV), 不阻塞问答.

import os
import sys
import threading
from functools import wraps

import pandas as pd
import pymysql

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from base import Config, logger


def _with_reconnect(method):
    """串行化连接访问; 连接被 MySQL 空闲超时断开时自动重连."""
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            self._ensure_connection()
            return method(self, *args, **kwargs)
    return wrapper


class MySQLClient:
    def __init__(self):
        self.logger = logger
        self.config = Config()
        self._lock = threading.RLock()
        self.connection = self._connect()
        self.cursor = self.connection.cursor()

    def _connect(self):
        """连接数据库; 库不存在时先建库再连."""
        common = dict(
            host=self.config.MYSQL_HOST,
            user=self.config.MYSQL_USER,
            password=self.config.MYSQL_PASSWORD,
            charset='utf8mb4',
            autocommit=False,
            # 本机 MySQL 默认 wait_timeout 只有 120s, 应用空闲两分钟就会断线
            init_command='SET SESSION wait_timeout=28800, interactive_timeout=28800',
        )
        try:
            conn = pymysql.connect(database=self.config.MYSQL_DATABASE, **common)
            self.logger.info(f'MySQL 连接成功: {self.config.MYSQL_DATABASE}')
            return conn
        except pymysql.err.OperationalError as e:
            if e.args[0] != 1049:  # 1049 = Unknown database
                self.logger.error(f'MySQL 连接失败: {e}')
                raise
            self.logger.warning(f'数据库 {self.config.MYSQL_DATABASE} 不存在, 自动创建')
            conn = pymysql.connect(**common)
            with conn.cursor() as cur:
                cur.execute(
                    f'CREATE DATABASE IF NOT EXISTS `{self.config.MYSQL_DATABASE}` '
                    f'DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci')
            conn.commit()
            conn.close()
            return pymysql.connect(database=self.config.MYSQL_DATABASE, **common)

    def _ensure_connection(self):
        """连接失效时重建; 正常时只做一次轻量 ping."""
        try:
            self.connection.ping(reconnect=True)
        except Exception as e:
            self.logger.warning(f'MySQL 连接失效, 正在重连: {e}')
            self.connection = self._connect()
        self.cursor = self.connection.cursor()

    # todo 1. 建表
    @_with_reconnect
    def ensure_tables(self):
        statements = [
            """
            CREATE TABLE IF NOT EXISTS power_faq (
                id INT AUTO_INCREMENT PRIMARY KEY,
                doc_type VARCHAR(32) DEFAULT 'spec',
                question VARCHAR(1000) NOT NULL,
                answer TEXT NOT NULL,
                std_no VARCHAR(64) DEFAULT '',
                clause_no VARCHAR(32) DEFAULT '',
                version VARCHAR(32) DEFAULT '',
                updated_at DATETIME NOT NULL,
                INDEX idx_question (question(100))
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """,
            """
            CREATE TABLE IF NOT EXISTS power_conversation (
                id INT AUTO_INCREMENT PRIMARY KEY,
                session_id VARCHAR(64) NOT NULL,
                question TEXT NOT NULL,
                answer MEDIUMTEXT,
                citations TEXT,
                strategy VARCHAR(32) DEFAULT '',
                confidence FLOAT DEFAULT NULL,
                created_at DATETIME NOT NULL,
                INDEX idx_session (session_id, id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """,
            """
            CREATE TABLE IF NOT EXISTS power_pending_clause (
                id INT AUTO_INCREMENT PRIMARY KEY,
                question TEXT NOT NULL,
                reason VARCHAR(200) DEFAULT '',
                status VARCHAR(16) DEFAULT 'pending',
                created_at DATETIME NOT NULL,
                INDEX idx_status (status)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """,
            """
            CREATE TABLE IF NOT EXISTS power_feedback (
                id INT AUTO_INCREMENT PRIMARY KEY,
                session_id VARCHAR(64) DEFAULT '',
                question TEXT,
                answer MEDIUMTEXT,
                reason VARCHAR(500) DEFAULT '',
                created_at DATETIME NOT NULL
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """,
        ]
        with self.connection.cursor() as cur:
            for sql in statements:
                cur.execute(sql)
        self.connection.commit()
        self.logger.info('PowerRAG 数据表初始化完成')

    # todo 2. FAQ
    @_with_reconnect
    def fetch_faq_rows(self, doc_type=None):
        """取 FAQ 全量(可按资料类型过滤), 供 BM25L 建索引."""
        sql = ('SELECT question, answer, doc_type, std_no, clause_no, version FROM power_faq')
        params = []
        if doc_type:
            sql += ' WHERE doc_type = %s'
            params.append(doc_type)
        self.cursor.execute(sql, params)
        rows = self.cursor.fetchall()
        return [
            {'question': r[0], 'answer': r[1], 'doc_type': r[2] or 'spec',
             'std_no': r[3] or '', 'clause_no': r[4] or '', 'version': r[5] or ''}
            for r in rows
        ]

    @_with_reconnect
    def fetch_answer(self, question):
        """按问题精确取答案(兼容旧调用)."""
        self.cursor.execute('SELECT answer FROM power_faq WHERE question=%s LIMIT 1', (question,))
        row = self.cursor.fetchone()
        return row[0] if row else None

    @_with_reconnect
    def insert_faq(self, question, answer, doc_type='spec', std_no='', clause_no='', version=''):
        self.cursor.execute(
            """INSERT INTO power_faq (doc_type, question, answer, std_no, clause_no, version, updated_at)
               VALUES (%s,%s,%s,%s,%s,%s,NOW())""",
            (doc_type, question[:1000], answer, std_no, clause_no, version))
        self.connection.commit()

    @_with_reconnect
    def import_faq_csv(self, csv_path, replace=False):
        """从 CSV 导入 FAQ, 列名: 资料类型,问题,答案,标准号,条文号,版本."""
        df = pd.read_csv(csv_path)
        column_map = {
            '资料类型': 'doc_type', '问题': 'question', '答案': 'answer',
            '标准号': 'std_no', '条文号': 'clause_no', '版本': 'version',
        }
        df = df.rename(columns=column_map)
        if replace:
            self.cursor.execute('TRUNCATE TABLE power_faq')
        count = 0
        for _, row in df.iterrows():
            self.cursor.execute(
                """INSERT INTO power_faq (doc_type, question, answer, std_no, clause_no, version, updated_at)
                   VALUES (%s,%s,%s,%s,%s,%s,NOW())""",
                (str(row.get('doc_type', 'spec') or 'spec'),
                 str(row['question'])[:1000], str(row['answer']),
                 str(row.get('std_no', '') or ''), str(row.get('clause_no', '') or ''),
                 str(row.get('version', '') or '')))
            count += 1
        self.connection.commit()
        self.logger.info(f'FAQ 导入完成: {count} 条')
        return count

    @_with_reconnect
    def list_faq(self, limit=50, offset=0):
        self.cursor.execute(
            """SELECT id, doc_type, question, answer, std_no, clause_no, version
               FROM power_faq ORDER BY id DESC LIMIT %s OFFSET %s""", (limit, offset))
        return [
            {'id': r[0], 'doc_type': r[1], 'question': r[2], 'answer': r[3],
             'std_no': r[4], 'clause_no': r[5], 'version': r[6]}
            for r in self.cursor.fetchall()
        ]

    # todo 3. 会话历史
    @_with_reconnect
    def fetch_recent_history(self, session_id, limit=5):
        self.cursor.execute(
            """SELECT question, answer, citations FROM power_conversation
               WHERE session_id=%s ORDER BY id DESC LIMIT %s""", (session_id, limit))
        rows = self.cursor.fetchall()
        return [
            {'question': r[0], 'answer': r[1], 'citations': r[2] or ''}
            for r in reversed(rows)
        ]

    @_with_reconnect
    def append_conversation(self, session_id, question, answer, citations='',
                            strategy='', confidence=None):
        self.cursor.execute(
            """INSERT INTO power_conversation
               (session_id, question, answer, citations, strategy, confidence, created_at)
               VALUES (%s,%s,%s,%s,%s,%s,NOW())""",
            (session_id, question, answer, citations, strategy, confidence))
        self.connection.commit()
        # 每个会话只保留最近 20 轮, 防止表无限增长
        self.cursor.execute(
            """DELETE FROM power_conversation WHERE session_id=%s AND id NOT IN (
                   SELECT id FROM (
                       SELECT id FROM power_conversation WHERE session_id=%s
                       ORDER BY id DESC LIMIT 20
                   ) AS keep_rows
               )""", (session_id, session_id))
        self.connection.commit()

    @_with_reconnect
    def clear_history(self, session_id):
        self.cursor.execute('DELETE FROM power_conversation WHERE session_id=%s', (session_id,))
        self.connection.commit()
        return True

    # todo 4. 补录待办与反馈
    @_with_reconnect
    def add_pending_clause(self, question, reason=''):
        question = (question or '').strip()
        if not question:
            return False
        # 同一个问题只保留一条待处理记录, 避免评测/重试把补录表刷爆
        self.cursor.execute(
            """SELECT id FROM power_pending_clause
               WHERE question=%s AND status='pending' LIMIT 1""", (question,))
        if self.cursor.fetchone():
            return False
        self.cursor.execute(
            'INSERT INTO power_pending_clause (question, reason, created_at) VALUES (%s,%s,NOW())',
            (question, reason[:200]))
        self.connection.commit()
        return True

    @_with_reconnect
    def list_pending_clause(self, limit=50):
        self.cursor.execute(
            """SELECT id, question, reason, status, created_at FROM power_pending_clause
               ORDER BY id DESC LIMIT %s""", (limit,))
        return [
            {'id': r[0], 'question': r[1], 'reason': r[2], 'status': r[3],
             'created_at': r[4].isoformat(sep=' ') if r[4] else ''}
            for r in self.cursor.fetchall()
        ]

    @_with_reconnect
    def add_feedback(self, session_id, question, answer, reason=''):
        self.cursor.execute(
            """INSERT INTO power_feedback (session_id, question, answer, reason, created_at)
               VALUES (%s,%s,%s,%s,NOW())""",
            (session_id, question, answer, reason[:500]))
        self.connection.commit()

    # todo 5. 连接管理
    def ping(self):
        try:
            self.connection.ping(reconnect=True)
            return True
        except Exception as e:
            self.logger.error(f'MySQL ping 失败: {e}')
            return False

    def close(self):
        try:
            self.connection.close()
            self.logger.info('MySQL 连接已关闭')
        except Exception as e:
            self.logger.error(f'MySQL 关闭异常: {e}')


if __name__ == '__main__':
    client = MySQLClient()
    client.ensure_tables()
    print('faq rows:', len(client.fetch_faq_rows()))
    client.close()
