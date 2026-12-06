# 该脚本用于: 通过RAGAS框架 对RAG系统做评分, 主要考察: 检索部分 和 生成部分.
# 一共有4个指标, 分别是:
#   生成部分: 忠实度(忠诚度), 答案相关性.
#   检索部分: 上下文召回率(召回), 上下文精确率(准确).

# todo 1.导包
from ragas import evaluate          # 导入ragas库的evaluate函数，用于执行RAG评估
from ragas.metrics import (         # 导入ragas的评估指标，包括忠实度、答案相关性、上下文相关性和上下文召回率
    faithfulness,           # 忠实度
    answer_relevancy,       # 答案相关性
    context_precision,      # 上下文精确度
    context_recall          # 上下文召回率
)
from datasets import Dataset        # 导入datasets库的Dataset类，用于构建RAGAS所需的数据格式
import json                 # 导入json库，用于加载JSON格式的评估数据集

# 导入OpenAI相关模型(兼容ragas接口) -> 需要你要翻墙, 且注册ChatGPT的API Key -> 课件中用的是这个版本.
# 导入langchain_openai的聊天模型 和 嵌入模型，用于评估时的语义计算和推理
# from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# 随堂我用本地的ollama模型.
from langchain_ollama import ChatOllama, OllamaEmbeddings

# ============================================================
# 兼容修复: ragas 每次调用会向底层模型传 temperature 等采样参数,
# langchain-ollama 1.0.1 的 _chat_params 会把它们原样放到参数顶层,
# 而 ollama SDK 0.6+ 只接受把这些参数放进 options 字典
# -> 报错 "AsyncClient.chat()/generate() got an unexpected keyword argument 'temperature'"
# 这里子类化 ChatOllama: 把调用级生成参数合并进 options, 未知参数(如 ragas 的 n)丢弃。
# ============================================================
_OLLAMA_GEN_PARAMS = {
    "temperature", "top_k", "top_p", "num_predict", "seed", "stop",
    "repeat_penalty", "repeat_last_n", "num_ctx", "num_gpu", "num_thread",
    "mirostat", "mirostat_eta", "mirostat_tau", "tfs_z",
    "presence_penalty", "frequency_penalty", "min_p",
}

class OllamaCompatChat(ChatOllama):
    """兼容层: 让 ragas 每次调用传入的采样参数走 options 字典(ollama SDK 0.6+ 的要求)。"""

    def _chat_params(self, messages, stop=None, **kwargs):
        gen_options = dict(kwargs.pop("options", None) or {})
        for key in list(kwargs):
            if key in _OLLAMA_GEN_PARAMS:
                if kwargs[key] is not None:
                    gen_options[key] = kwargs.pop(key)
            elif key not in ("stream", "model", "reasoning", "format", "keep_alive", "tools", "strict"):
                kwargs.pop(key)  # 未知参数(如 ragas 的 n)ollama 不支持, 直接丢弃
        if gen_options:
            kwargs["options"] = gen_options
        return super()._chat_params(messages, stop=stop, **kwargs)
# todo 2.加载评估数据集 -> 读取文件：问题 答案 上下文 真实答案
with open("rag_evaluate_data.json", "r", encoding="utf-8") as f:
    data = json.load(f)
print(len(data))
# todo 3. 转换数据格式 -> 将原始数据转换为ragas所需的数据格式
#1. 构建符合RAGAS数据格式的字典,key:固定的字段名，value:对应的数据列表
eval_data={
    'question':[item['question'] for item in data],
    'answer':[item['answer'] for item in data],
    'contexts':[item['context'] for item in data],
    'ground_truth':[item['ground_truth'] for item in data]
}
dataset = Dataset.from_dict(eval_data)
print(dataset)
# todo 4.配置评估模型 -> 选择用于评估的LLM(大语言模型) 和 嵌入模型(用于计算相似度)
# 版本1: 使用OpenAI模型 -> 需要API Key密钥, 适用于需要高精度评估的场景, 可能需要科学上网.
# 初始化ChatOpenAI模型，指定使用gpt-4模型，并设置OpenAI API密钥
# llm = ChatOpenAI(model="gpt-4", openai_api_key="your_openai_api_key")
# 初始化OpenAI嵌入模型，用于计算语义相似度，设置API密钥
# embeddings = OpenAIEmbeddings(openai_api_key="your_openai_api_key")

# 版本2: 使用Ollama本地模型 -> 无需API Key密钥, 适合离线评估, 模型需要提前通过Ollama下载.
# 1. 初始化Ollma聊天模型，嵌入模型
llm=OllamaCompatChat(model="deepseek-r1:1.5b",base_url="http://localhost:11434")
embeddings = OllamaEmbeddings(model="deepseek-r1:1.5b",base_url="http://localhost:11434")
# todo 5.执行评估 -> 使用evaluate函数执行评估，并指定评估指标和数据集
result=evaluate(
    dataset=dataset,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall
    ],
    llm=llm,
    embeddings=embeddings
)

# todo 6. 打印评估结果 -> 输出评估结果, 包括各项指标得分和评价.
print(f'RAGAS评估结果: {result}')



