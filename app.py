# 该脚本用于: PowerRAG 的 FastAPI 服务层.
# 接口设计(方案表6-1):
#   POST /api/v1/chat      问答主入口, 支持 SSE 流式
#   POST /api/v1/ingest    资料入库/更新(按文件或目录)
#   GET  /api/v1/faq       FAQ 列表与维护
#   POST /api/v1/feedback  点踩并留言(写入补录待办与评测集候选)
#   GET  /health           探活与依赖自检
# 兼容接口: /api/query、/api/stream(WebSocket)、/api/sources、/api/history 等, 保证原有前端可直接用.
# 工程要点:
#   1. 本地模型是 CPU 推理, 同步阻塞的编码/精排/生成必须放线程池, 否则会卡住事件循环;
#   2. 系统懒加载: 首个请求才加载模型, /health 只探测依赖, 不触发模型加载;
#   3. 异常一律降级: 绝不把堆栈抛给前端.

import asyncio
import json
import os
import sys
import threading
import time
import uuid
from typing import Optional

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from fastapi import FastAPI, HTTPException, Query, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.websockets import WebSocketDisconnect

from base.config import config
from base.logger import logger
from power_qa import PowerQASystem
from rag_qa.core.standards import STANDARDS

app = FastAPI(
    title='PowerRAG 电力规范智能问答 API',
    description='FAQ 精确匹配 + 条文知识库检索增强, 支持强制引用、版本过滤与低置信拒答',
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

STATIC_DIR = os.path.join(_PROJECT_ROOT, 'static')
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount('/static', StaticFiles(directory=STATIC_DIR), name='static')

# 全局系统实例: 懒加载, 首个请求才加载模型
qa_system = PowerQASystem(auto_init=False)


# todo 1. 请求模型
class ChatRequest(BaseModel):
    query: str
    doc_type: Optional[str] = None
    source_filter: Optional[str] = None
    session_id: Optional[str] = None
    stream: bool = True


class IngestRequest(BaseModel):
    path: Optional[str] = None
    doc_type: str = 'spec'
    rebuild: bool = False


class FeedbackRequest(BaseModel):
    session_id: Optional[str] = None
    question: str
    answer: str = ''
    reason: str = ''


class LegacyQueryRequest(BaseModel):
    query: str
    source_filter: Optional[str] = None
    session_id: Optional[str] = None


def _session(session_id):
    return session_id or str(uuid.uuid4())


def _doc_type(request):
    return request.doc_type or request.source_filter


# todo 2. 根路径与静态资源
@app.get('/')
async def index():
    return FileResponse(os.path.join(STATIC_DIR, 'index.html'))


# todo 3. 问答主入口(SSE 流式 / 非流式)
@app.post('/api/v1/chat')
async def chat(request: ChatRequest):
    session_id = _session(request.session_id)
    doc_type = _doc_type(request)

    if not request.stream:
        result = await asyncio.to_thread(
            qa_system.answer, request.query, doc_type, session_id)
        result['session_id'] = session_id
        return result

    async def event_stream():
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def produce():
            try:
                for event in qa_system.stream(request.query, doc_type=doc_type, session_id=session_id):
                    loop.call_soon_threadsafe(queue.put_nowait, event)
            except Exception as e:
                logger.error(f'SSE 生成失败: {e}')
                loop.call_soon_threadsafe(queue.put_nowait, {
                    'type': 'end', 'answer': f'服务异常: {e}', 'citations': [], 'sources': [],
                    'confidence': 0.0, 'intent': '', 'strategy': '', 'need_pending': False,
                    'citation_ok': False, 'appended': '', 'elapsed': 0.0,
                })
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=produce, daemon=True).start()
        # 首个事件带会话号, 前端不必再单独建会话
        yield f"data: {json.dumps({'type': 'start', 'session_id': session_id}, ensure_ascii=False)}\n\n"
        while True:
            event = await queue.get()
            if event is None:
                break
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type='text/event-stream',
        headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
    )


# todo 4. 入库: 重操作, 放到线程池; 生产环境应改为独立任务队列
@app.post('/api/v1/ingest')
async def ingest(request: IngestRequest):
    try:
        result = await asyncio.to_thread(
            qa_system.ingest, request.path, request.doc_type, request.rebuild)
        return {'ok': True, **result}
    except Exception as e:
        logger.error(f'入库失败: {e}')
        raise HTTPException(status_code=500, detail=f'入库失败: {e}')


# todo 5. FAQ / 反馈 / 待办 / 规范清单
@app.get('/api/v1/faq')
async def faq(limit: int = Query(50, ge=1, le=200)):
    return {'items': await asyncio.to_thread(qa_system.list_faq, limit)}


@app.post('/api/v1/feedback')
async def feedback(request: FeedbackRequest):
    ok = await asyncio.to_thread(
        qa_system.feedback, request.session_id, request.question, request.answer, request.reason)
    if not ok:
        raise HTTPException(status_code=503, detail='反馈写入失败(MySQL 不可用)')
    return {'ok': True}


@app.get('/api/v1/pending')
async def pending(limit: int = Query(50, ge=1, le=200)):
    return {'items': await asyncio.to_thread(qa_system.list_pending, limit)}


@app.get('/api/v1/standards')
async def standards():
    return {'library_version': config.LIBRARY_VERSION, 'standards': STANDARDS}


# todo 6. 健康自检
@app.get('/health')
async def health():
    return qa_system.health()


# todo 7. 兼容旧前端的接口
@app.post('/api/create_session')
async def create_session():
    return {'session_id': str(uuid.uuid4())}


@app.get('/api/history/{session_id}')
async def get_history(session_id: str):
    try:
        return {'session_id': session_id, 'history': await asyncio.to_thread(qa_system.get_history, session_id)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'获取历史记录失败: {e}')


@app.delete('/api/history/{session_id}')
async def clear_history(session_id: str):
    ok = await asyncio.to_thread(qa_system.clear_history, session_id)
    if ok:
        return {'status': 'success', 'message': '历史记录已清除'}
    raise HTTPException(status_code=503, detail='清除失败(MySQL 不可用)')


@app.get('/api/sources')
async def sources():
    """资料类型清单: key 用于过滤, name 用于展示."""
    return {
        'sources': [{'key': key, 'name': config.DOC_TYPE_NAMES.get(key, key)} for key in config.DOC_TYPES],
    }


@app.post('/api/query')
async def legacy_query(request: LegacyQueryRequest):
    """
    旧版非流式接口: 只做一次 FAQ 快速判断, 命中就直接返回;
    未命中返回 is_streaming=True, 让前端走 WebSocket 流式(避免同一问题算两遍).
    """
    start = time.time()
    doc_type = request.source_filter
    if qa_system.bm25_search is not None:
        hit = await asyncio.to_thread(qa_system.bm25_search.search_faq, request.query, None, doc_type)
        if hit:
            return {
                'answer': hit['answer'], 'is_streaming': False,
                'session_id': _session(request.session_id),
                'processing_time': time.time() - start,
                'confidence': hit['confidence'], 'strategy': 'FAQ 精确匹配',
            }
    return {
        'answer': '请使用 WebSocket 接口获取流式响应', 'is_streaming': True,
        'session_id': _session(request.session_id),
        'processing_time': time.time() - start,
    }


@app.websocket('/api/stream')
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            payload = json.loads(data)
            query = payload.get('query', '')
            doc_type = payload.get('doc_type') or payload.get('source_filter')
            session_id = _session(payload.get('session_id'))
            start = time.time()

            await websocket.send_json({'type': 'start', 'session_id': session_id})
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue()

            def produce():
                try:
                    for event in qa_system.stream(query, doc_type=doc_type, session_id=session_id):
                        loop.call_soon_threadsafe(queue.put_nowait, event)
                except Exception as e:
                    logger.error(f'WebSocket 生成失败: {e}')
                    loop.call_soon_threadsafe(queue.put_nowait, {
                        'type': 'end', 'answer': f'服务异常: {e}', 'citations': [], 'sources': [],
                        'confidence': 0.0, 'intent': '', 'strategy': '', 'need_pending': False,
                        'citation_ok': False, 'appended': '', 'elapsed': 0.0,
                    })
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            threading.Thread(target=produce, daemon=True).start()
            while True:
                event = await queue.get()
                if event is None:
                    break
                if event['type'] == 'token':
                    await websocket.send_json({'type': 'token', 'token': event['content'],
                                               'session_id': session_id})
                elif event['type'] == 'end':
                    await websocket.send_json({
                        'type': 'end', 'session_id': session_id, 'is_complete': True,
                        'answer': event.get('answer', ''),
                        'citations': event.get('citations', []),
                        'sources': event.get('sources', []),
                        'confidence': event.get('confidence', 0),
                        'strategy': event.get('strategy', ''),
                        'citation_ok': event.get('citation_ok', False),
                        'processing_time': round(time.time() - start, 3),
                    })
                else:
                    await websocket.send_json({**event, 'session_id': session_id})
    except WebSocketDisconnect as e:
        logger.info(f'WebSocket 断开: code={e.code}')
    except Exception as e:
        logger.error(f'WebSocket 错误: {e}')
        try:
            await websocket.send_json({'type': 'error', 'error': str(e)})
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


if __name__ == '__main__':
    import uvicorn

    host = os.getenv('HOST', '0.0.0.0')
    port = int(os.getenv('PORT', 8080))
    # 需要预热模型时设 POWERAG_EAGER_INIT=1; 默认懒加载, 保证服务先起来
    if os.getenv('POWERAG_EAGER_INIT', '0') == '1':
        qa_system.initialize()
    uvicorn.run(app, host=host, port=port, reload=False)
