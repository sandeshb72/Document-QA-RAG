import os
os.environ['APP_MODE']='demo'
import pytest
from fastapi.testclient import TestClient
from app.rag import DocumentQA,extract
from app.vectors import VectorIndex
from app.main import app

def test_retrieval():
    index=VectorIndex(['FastAPI REST endpoints','Vector embeddings similarity','SQL queries database'])
    assert index.search('vector embeddings',1)[0]['index']==1

def test_document():
    doc=DocumentQA('notes.txt',b'RAG retrieval uses document chunks and embeddings.')
    assert doc.ask('RAG retrieval')['sources'][0]['page']==1
    assert doc.ask('RAG retrieval')['mode']=='demo'

def test_empty_document():
    with pytest.raises(ValueError):extract('empty.txt',b'   ')

def test_api():
    with TestClient(app) as c:
        assert c.get('/').status_code==200
        assert c.get('/api/status').json()['mode']=='demo'
        c.delete('/api/documents')
        assert c.post('/api/documents/ask',json={'question':'RAG'}).status_code==400
        assert c.post('/api/documents/upload',files={'file':('notes.txt',b'RAG retrieval uses embeddings.','text/plain')}).status_code==200
        assert c.post('/api/documents/ask',json={'question':'RAG retrieval'}).json()['sources']
        assert c.delete('/api/documents').json()['cleared']
        assert c.post('/api/documents/upload',files={'file':('bad.exe',b'x')}).status_code==400
        assert c.post('/api/sql/ask',json={'question':'songs'}).status_code==404
