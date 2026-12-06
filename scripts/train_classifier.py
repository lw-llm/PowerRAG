# 该脚本用于: 微调电力域意图分类模型(bert-base-chinese 二分类).
# 用法:
#   python scripts/train_classifier.py                # 用已有样本训练
#   python scripts/train_classifier.py --build-data   # 先生成冷启动样本再训练
#   python scripts/train_classifier.py --epochs 5
# 训练完成后模型保存到 rag_qa/models/bert_query_classifier_power,
# 下次启动 QueryClassifier 会自动加载; 没有模型时用规则兜底, 不影响系统可用.

import argparse
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from base.config import config as conf
from rag_qa.core.query_classifier import QueryClassifier


def main():
    parser = argparse.ArgumentParser(description='训练电力域意图分类模型')
    parser.add_argument('--data', default=os.path.join(
        _PROJECT_ROOT, 'rag_qa', 'classify_data', 'power_cls_train.json'))
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--build-data', action='store_true', help='先运行样本生成脚本')
    args = parser.parse_args()

    if args.build_data:
        from scripts.build_classifier_data import build
        build()

    classifier = QueryClassifier(use_model=False)
    acc = classifier.train_model(args.data, epochs=args.epochs, batch_size=args.batch_size)
    print(f'训练完成, 验证集准确率={acc}, 模型目录={conf.CLASSIFIER_MODEL_DIR}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
