# 该脚本用于: 查询意图分类(PowerRAG 版).
# 标签从"通用知识 / 专业咨询"改为"通用电气概念 / 项目专属问题":
#   通用电气概念 -> 直接由模型回答, 不检索(例如"什么是集肤效应");
#   项目专属问题 -> 进条文检索(例如"35kV侧要不要设母线PT");
#   边界问题     -> 回退澄清, 不硬分类(分类器的职责是决定走哪条路, 不是替用户补全问题).
# 实现上保留 bert-base-chinese 二分类的微调能力; 没有训练好电力域模型时用规则兜底,
# 规则的原则是"宁可多检索, 不可乱回答": 只有明确的概念性问题才走直答.

import json
import os
import re
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from base.config import config as conf
from base.logger import logger
from rag_qa.core.standards import CLAUSE_LOCK_PATTERN

LABEL_GENERAL = '通用电气概念'
LABEL_PROJECT = '项目专属问题'
LABEL_AMBIGUOUS = '边界问题'

# 明确的概念性问法
CONCEPT_PATTERNS = re.compile(
    r'什么是|是什么|解释|原理|为什么|有何区别|区别是什么|概念|定义|如何计算|怎么计算|怎么算|如何理解')
# 项目/资料专属问法
PROJECT_PATTERNS = re.compile(
    r'本工程|本站|本项目|我院|院标|设计说明|方案|图纸|样本|说明书|选型|整定|取值|'
    r'要不要|需不需要|留多少|多少合适|怎么设置|怎么配置|是否应|是否需|能否|可不可以')


class QueryClassifier:
    def __init__(self, model_path=None, use_model=True):
        """
        :param model_path: 微调模型目录, 默认 conf.CLASSIFIER_MODEL_DIR
        :param use_model: 是否尝试加载模型(健康检查/离线单测可关掉)
        """
        self.model_path = model_path or conf.CLASSIFIER_MODEL_DIR
        self.model = None
        self.tokenizer = None
        self.device = None
        self.mode = 'rule'
        if use_model:
            self._try_load_model()

    # todo 1. 模型加载与规则兜底
    def _try_load_model(self):
        if not os.path.isdir(self.model_path):
            logger.warning(
                f'未找到电力域分类模型 {self.model_path}, 使用规则兜底; '
                f'训练后(scripts/train_classifier.py)会自动切换为微调模型')
            return
        try:
            import torch
            from transformers import BertForSequenceClassification, BertTokenizer

            bert_path = os.path.join(_PROJECT_ROOT, 'rag_qa', 'models', 'bert-base-chinese')
            self.tokenizer = BertTokenizer.from_pretrained(bert_path)
            self.model = BertForSequenceClassification.from_pretrained(self.model_path)
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.model.to(self.device)
            self.model.eval()
            self.mode = 'model'
            logger.info(f'已加载电力域意图分类模型: {self.model_path} ({self.device})')
        except Exception as e:
            logger.error(f'加载分类模型失败, 回退规则: {e}')
            self.model = None

    def _rule_predict(self, query):
        """规则判断: 返回 (标签, 置信度)."""
        text = (query or '').strip()
        if not text:
            return LABEL_AMBIGUOUS, 0.0
        # 标准号/条文号出现 -> 一定是项目专属(要查条文)
        if CLAUSE_LOCK_PATTERN.search(text):
            return LABEL_PROJECT, 0.98
        if PROJECT_PATTERNS.search(text):
            return LABEL_PROJECT, 0.9
        if CONCEPT_PATTERNS.search(text):
            return LABEL_GENERAL, 0.85
        # 其余默认走检索: 检索不到会明确拒答, 比直答编造安全
        return LABEL_PROJECT, 0.6

    # todo 2. 预测
    def predict(self, query):
        """
        :return: dict(label, confidence, mode)
        """
        rule_label, rule_conf = self._rule_predict(query)
        # 条文号直锁优先级最高, 模型/规则都不能把它带偏
        if CLAUSE_LOCK_PATTERN.search(query or ''):
            return {'label': LABEL_PROJECT, 'confidence': 0.99, 'mode': 'rule'}

        if self.mode == 'model' and self.model is not None:
            label, confidence = self._model_predict(query)
            if confidence < conf.CLASSIFIER_MIN_CONFIDENCE:
                # 边界样本: 回退澄清, 不硬分类
                return {'label': LABEL_AMBIGUOUS, 'confidence': confidence, 'mode': 'model'}
            return {'label': label, 'confidence': confidence, 'mode': 'model'}

        return {'label': rule_label, 'confidence': rule_conf, 'mode': 'rule'}

    def _model_predict(self, query):
        import torch

        encoding = self.tokenizer(
            query, truncation=True, padding=True, max_length=128, return_tensors='pt')
        encoding = {k: v.to(self.device) for k, v in encoding.items()}
        with torch.no_grad():
            logits = self.model(**encoding).logits
            probs = torch.softmax(logits, dim=-1)[0]
        index = int(torch.argmax(probs).item())
        confidence = float(probs[index].item())
        # 训练时的标签顺序: 0=通用电气概念, 1=项目专属问题
        return (LABEL_GENERAL if index == 0 else LABEL_PROJECT), confidence

    def predict_category(self, query):
        """兼容旧接口: 只返回标签字符串."""
        return self.predict(query)['label']

    # todo 3. 训练(电力域样本)
    def train_model(self, data_file=None, epochs=3, batch_size=8, max_length=128):
        """
        用 JSONL 样本微调 bert-base-chinese:
          {"query": "什么是集肤效应", "label": "通用电气概念"}
        :return: 验证集准确率
        """
        import numpy as np
        import torch
        from sklearn.model_selection import train_test_split
        from transformers import (BertForSequenceClassification, BertTokenizer, Trainer,
                                  TrainingArguments)

        data_file = data_file or os.path.join(
            _PROJECT_ROOT, 'rag_qa', 'classify_data', 'power_cls_train.json')
        if not os.path.exists(data_file):
            raise FileNotFoundError(f'训练数据不存在: {data_file}')

        rows = []
        with open(data_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        texts = [r['query'] for r in rows]
        label_map = {LABEL_GENERAL: 0, LABEL_PROJECT: 1}
        labels = [label_map[r['label']] for r in rows]

        bert_path = os.path.join(_PROJECT_ROOT, 'rag_qa', 'models', 'bert-base-chinese')
        tokenizer = BertTokenizer.from_pretrained(bert_path)
        model = BertForSequenceClassification.from_pretrained(bert_path, num_labels=2)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)

        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels)

        def encode(batch_texts, batch_labels):
            enc = tokenizer(batch_texts, truncation=True, padding=True,
                            max_length=max_length, return_tensors='pt')
            return enc, batch_labels

        train_encodings, train_labels = encode(train_texts, train_labels)
        val_encodings, val_labels = encode(val_texts, val_labels)

        class QADataset(torch.utils.data.Dataset):
            def __init__(self, encodings, targets):
                self.encodings = encodings
                self.targets = targets

            def __getitem__(self, idx):
                item = {k: v[idx] for k, v in self.encodings.items()}
                item['labels'] = torch.tensor(self.targets[idx])
                return item

            def __len__(self):
                return len(self.targets)

        def compute_metrics(eval_pred):
            logits, true = eval_pred
            pred = np.argmax(logits, axis=-1)
            return {'accuracy': float((pred == true).mean())}

        args = TrainingArguments(
            output_dir=os.path.join(_PROJECT_ROOT, 'rag_qa', 'models', '_cls_train_output'),
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            warmup_steps=20,
            weight_decay=0.01,
            logging_dir=os.path.join(_PROJECT_ROOT, 'logs', 'cls_train'),
            logging_steps=10,
            evaluation_strategy='epoch',
            save_strategy='epoch',
            load_best_model_at_end=True,
            save_total_limit=1,
            metric_for_best_model='eval_loss',
            fp16=(device.type == 'cuda'),
            report_to='none',
        )
        trainer = Trainer(
            model=model, args=args,
            train_dataset=QADataset(train_encodings, train_labels),
            eval_dataset=QADataset(val_encodings, val_labels),
            compute_metrics=compute_metrics,
        )
        logger.info('开始训练电力域意图分类模型...')
        trainer.train()
        metrics = trainer.evaluate()
        os.makedirs(self.model_path, exist_ok=True)
        model.save_pretrained(self.model_path)
        tokenizer.save_pretrained(self.model_path)
        logger.info(f'模型已保存到 {self.model_path}, 验证集准确率={metrics.get("eval_accuracy")}')
        return metrics.get('eval_accuracy')


if __name__ == '__main__':
    classifier = QueryClassifier(use_model=False)
    for query in ['什么是集肤效应', '短路电流怎么计算', '35kV侧要不要设母线PT',
                  'GB 50054-2011 第3.1.4条怎么规定的', '这个方案行不行', '储能电站的消防设计要注意什么']:
        print(query, '->', classifier.predict(query))
