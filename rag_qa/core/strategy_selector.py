# 该脚本用于: 检索策略选择(PowerRAG 版).
# 四种策略: 直接检索 / 假设问题检索(HyDE) / 子查询检索 / 回溯问题检索.
# 两道保险(相对通用实现的关键改进):
#   1. 枚举白名单: 模型只允许返回四个策略名之一, 返回其它内容一律降级为"直接检索";
#   2. 规则直锁: 问题里出现标准号或条文号时, 强制直接检索并关掉 HyDE
#      —— HyDE 会先生成一段假设文本, 遇到"第 3.1.4 条"这种精确锚点反而会把检索带偏.

import os
import re
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from langchain_core.prompts import PromptTemplate
from openai import OpenAI

from base.config import config
from base.logger import logger
from rag_qa.core.standards import CLAUSE_LOCK_PATTERN

STRATEGY_DIRECT = '直接检索'
STRATEGY_HYDE = '假设问题检索'
STRATEGY_SUBQUERY = '子查询检索'
STRATEGY_BACKTRACK = '回溯问题检索'
STRATEGY_WHITELIST = {STRATEGY_DIRECT, STRATEGY_HYDE, STRATEGY_SUBQUERY, STRATEGY_BACKTRACK}

# 模型输出可能带前缀/别名, 统一映射回白名单
ALIASES = {
    '直接': STRATEGY_DIRECT, '直接检索': STRATEGY_DIRECT, 'direct': STRATEGY_DIRECT,
    '假设问题检索': STRATEGY_HYDE, '假设答案检索': STRATEGY_HYDE, 'hyde': STRATEGY_HYDE,
    '子查询': STRATEGY_SUBQUERY, '子查询检索': STRATEGY_SUBQUERY, 'subquery': STRATEGY_SUBQUERY,
    '回溯': STRATEGY_BACKTRACK, '回溯问题检索': STRATEGY_BACKTRACK, 'backtracking': STRATEGY_BACKTRACK,
}


def normalize_strategy(text):
    """把模型自由文本收敛到白名单; 无法识别返回 None."""
    if not text:
        return None
    cleaned = str(text).strip().strip('"\'`。.：: ').lower()
    # 先精确匹配, 再按包含关系匹配
    for name in STRATEGY_WHITELIST:
        if cleaned == name.lower():
            return name
    for alias, name in ALIASES.items():
        if alias.lower() in cleaned:
            return name
    return None


class StrategySelector:
    def __init__(self):
        self.client = OpenAI(
            api_key=config.DASHSCOPE_API_KEY,
            base_url=config.DASHSCOPE_BASE_URL,
        )
        self.strategy_prompt_template = self._get_strategy_prompt()

    def call_dashscope(self, prompt):
        """调用大模型, 只用来做策略判断, 失败降级为直接检索."""
        try:
            completion = self.client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {'role': 'system',
                     'content': '你是电力设计院的检索策略路由器, 只输出一个策略名称, 不输出分析过程。'},
                    {'role': 'user', 'content': prompt},
                ],
                temperature=0.1,
                max_tokens=32,
                extra_body={'enable_thinking': config.LLM_ENABLE_THINKING},
                timeout=15,
            )
            return completion.choices[0].message.content if completion else STRATEGY_DIRECT
        except Exception as e:
            logger.error(f'调用策略选择模型失败: {e}')
            return STRATEGY_DIRECT

    def _get_strategy_prompt(self):
        return PromptTemplate(
            template="""
                    你是电力设计院知识库的检索策略路由器。请为下面的问题从四种策略中选择一个，只输出策略名称，不要解释。

                    1. 直接检索：意图明确，能定位到具体条文或参数。
                       例：GB 50054-2011 第3.1.4条怎么规定的 / 25平方铜芯电缆载流量是多少
                    2. 假设问题检索（HyDE）：问题抽象、口语化，直接检索命中率低。
                       例：储能电站的消防设计要注意些什么
                    3. 子查询检索：一个问题包含多个对象或需要对比。
                       例：35kV和110kV变电站主变保护配置有什么差别
                    4. 回溯问题检索：描述冗长、夹杂大量背景，核心诉求被淹没。
                       例：我们有100台逆变器，场地在山上，接入方案怎么定

                    问题：{query}
                    策略名称：
                    """,
            input_variables=['query'],
        )

    def select(self, query):
        """
        选择检索策略.
        :return: dict(strategy, locked, reason)
        """
        # 保险二: 标准号/条文号出现时规则直锁, 不调用模型, 也不允许 HyDE
        if CLAUSE_LOCK_PATTERN.search(query or ''):
            logger.info('命中标准号/条文号, 规则直锁为直接检索')
            return {'strategy': STRATEGY_DIRECT, 'locked': True, 'reason': 'clause_number_lock'}

        raw = self.call_dashscope(self.strategy_prompt_template.format(query=query).strip())
        strategy = normalize_strategy(raw)
        if strategy is None:
            # 保险一: 不在白名单的内容一律降级
            logger.warning(f'策略输出不在白名单("{str(raw)[:30]}"), 降级为直接检索')
            strategy = STRATEGY_DIRECT
        logger.info(f"查询 '{query[:40]}' 选择策略: {strategy}")
        return {'strategy': strategy, 'locked': False, 'reason': 'model'}

    def select_strategy(self, query):
        """兼容旧接口: 只返回策略名."""
        return self.select(query)['strategy']


if __name__ == '__main__':
    selector = StrategySelector()
    for q in ['GB 50054-2011 第3.1.4条怎么规定的', '储能电站的消防设计要注意些什么',
              '35kV和110kV变电站主变保护配置有什么差别']:
        print(q, '->', selector.select(q))
