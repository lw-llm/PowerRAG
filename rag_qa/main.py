# 该脚本用于: PowerRAG 统一命令行入口(替代 EduRAG 时代的单文件 main.py).
# 子命令:
#   ask    单次问答(默认流式打印)
#   ingest 资料入库(可 --rebuild)
#   serve  启动 FastAPI 服务(等价于 python app.py)
#   health 依赖与集合自检
# 例:
#   python rag_qa/main.py ask "GB 50054-2011 第3.1.4条怎么规定的"
#   python rag_qa/main.py ingest --rebuild
#   python rag_qa/main.py serve --port 8000

import argparse
import json
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from base.config import config as conf


def cmd_ask(args):
    from power_qa import PowerQASystem

    qa = PowerQASystem(auto_init=True)
    result = {}
    for event in qa.stream(args.query, doc_type=args.doc_type, use_cache=not args.no_cache):
        if event['type'] == 'token' and not args.json:
            print(event['content'], end='', flush=True)
        elif event['type'] == 'end':
            result = event
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print()
        print(f"策略={result.get('strategy')} 置信度={result.get('confidence')} "
              f"引用校验={result.get('citation_ok')}")
        print('来源:', [s.get('citation') for s in result.get('sources', [])])
    return 0


def cmd_ingest(args):
    from scripts.ingest import build_chunks, summarize
    from rag_qa.core.vector_store import VectorStore

    chunks, stats = build_chunks(args.path, args.doc_type)
    if not chunks:
        print('没有可入库的子块')
        return 2
    if args.dry_run:
        summarize(chunks, stats)
        return 0
    store = VectorStore(recreate=args.rebuild)
    written = store.add_documents(chunks)
    summary = summarize(chunks, stats)
    summary.update(written=written, collection=store.collection_name, count=store.count())
    print(summary)
    return 0


def cmd_serve(args):
    import uvicorn

    os.environ.setdefault('POWERAG_EAGER_INIT', '1' if args.eager else '0')
    uvicorn.run('app:app', host=args.host, port=args.port, reload=False)
    return 0


def cmd_health(args):
    from power_qa import PowerQASystem

    qa = PowerQASystem(auto_init=False)
    print(json.dumps(qa.health(), ensure_ascii=False, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=f'{conf.APP_NAME} 命令行入口')
    sub = parser.add_subparsers(dest='command', required=True)

    p_ask = sub.add_parser('ask', help='单次问答')
    p_ask.add_argument('query')
    p_ask.add_argument('--doc-type', default=None, choices=conf.DOC_TYPES)
    p_ask.add_argument('--json', action='store_true')
    p_ask.add_argument('--no-cache', action='store_true')
    p_ask.set_defaults(func=cmd_ask)

    p_ing = sub.add_parser('ingest', help='资料入库')
    p_ing.add_argument('--path', default=None)
    p_ing.add_argument('--doc-type', default='spec', choices=conf.DOC_TYPES)
    p_ing.add_argument('--rebuild', action='store_true')
    p_ing.add_argument('--dry-run', action='store_true')
    p_ing.set_defaults(func=cmd_ingest)

    p_srv = sub.add_parser('serve', help='启动 API 服务')
    p_srv.add_argument('--host', default='0.0.0.0')
    p_srv.add_argument('--port', type=int, default=8000)
    p_srv.add_argument('--eager', action='store_true', help='启动时预加载模型')
    p_srv.set_defaults(func=cmd_serve)

    p_health = sub.add_parser('health', help='依赖自检')
    p_health.set_defaults(func=cmd_health)

    args = parser.parse_args()
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
