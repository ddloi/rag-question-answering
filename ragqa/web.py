"""Single-page demo: the three compared models and, below them, the improved Model 3.

Run with python app.py (or python -m ragqa) and open http://127.0.0.1:8001/.
"""
import os
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .research_web import router

app = FastAPI(title='RAG Lab — Hỏi đáp TriviaQA',
              description='So sánh generator không retrieval, retrieval-only (extractive) và RAG; phần cải tiến RAG ở dưới.')

# Same-origin by default. Set RAG_CORS_ORIGINS="https://a.example,https://b.example" to allow others.
CORS_ORIGINS = [o.strip() for o in os.environ.get('RAG_CORS_ORIGINS', '').split(',') if o.strip()]
if CORS_ORIGINS:
    app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_credentials=False,
                       allow_methods=['*'], allow_headers=['*'])

STATIC_DIR = Path(__file__).resolve().parent / 'static'
app.mount('/static', StaticFiles(directory=str(STATIC_DIR)), name='static')
app.include_router(router)


@app.get('/')
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / 'index.html')


def main() -> None:
    """Localhost only unless RAG_HOST is set (e.g. 0.0.0.0 inside a container)."""
    host = os.environ.get('RAG_HOST', '127.0.0.1')
    port = int(os.environ.get('RAG_PORT', '8001'))
    if not 1 <= port <= 65535:
        raise ValueError(f'RAG_PORT must be between 1 and 65535, got {port}')
    uvicorn.run(app, host=host, port=port, reload=False)


if __name__ == '__main__':
    main()
