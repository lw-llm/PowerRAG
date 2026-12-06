# 该脚本用于: 命令行问答(联调/评测/演示共用).
# 用法:
#   python scripts/ask.py "25平方铜芯电缆空气中载流量是多少"
#   python scripts/ask.py "GB 50054-2011 第3.1.4条怎么规定的" --json
#   python scripts/ask.py "..." --doc-type spec --no-cache

import argparse
import json
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from power_qa import PowerQASystem


def main():
    parser = argparse.ArgumentParser(description='PowerRAG 命令行问答')
    parser.add_argument('query', help='问题')
    parser.add_argument('--doc-type', default=None, help='限定资料类型(spec/manual/standard/note)')
    parser.add_argument('--session-id', default=None, help='会话 ID(多轮时用)')
    parser.add_argument('--json', action='store_true', help='只输出最终 JSON')
    parser.add_argument('--no-cache', action='store_true', help='跳过 Redis 缓存')
    parser.add_argument('--no-stream', action='store_true', help='不逐 token 打印')
    args = parser.parse_args()

    qa = PowerQASystem(auto_init=True)
    result = None
    for event in qa.stream(args.query, doc_type=args.doc_type, session_id=args.session_id,
                           use_cache=not args.no_cache):
        if event['type'] == 'token' and not args.no_stream and not args.json:
            print(event['content'], end='', flush=True)
        elif event['type'] == 'end':
            result = event

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print('\n')
        print(f"意图: {result.get('intent')} | 策略: {result.get('strategy')} | "
              f"置信度: {result.get('confidence')} | 引用校验: {result.get('citation_ok')}")
        print(f"依据来源: {[s.get('citation') for s in result.get('sources', [])]}")
        if result.get('need_pending'):
            print('已写入条文补录待办')
    return 0


if __name__ == '__main__':
    sys.exit(main())
