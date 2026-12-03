from threading import Lock
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from .config import ROOT, MODE
from .rag import DocumentQA

state = {'document':None}
lock = Lock()

app = FastAPI(title='Document Q&A using RAG', version='1.0')

class Question(BaseModel):
    question: str = Field(min_length=1,max_length=1000)

@app.get('/')
def home():
    return FileResponse(ROOT/'app'/'index.html')

@app.get('/api/status')
def status():
    return {'mode':MODE,'document':state['document'].filename if state['document'] else None}

@app.post('/api/documents/upload')
def upload(file:UploadFile=File(...)):
    try:
        data=file.file.read(5*1024*1024+1)
        doc=DocumentQA(file.filename or 'document.txt',data)
        with lock:
            state['document']=doc
        return {'filename':doc.filename,'chunks':len(doc.chunks),'mode':MODE,'index_backend':doc.index.backend}
    except (ValueError,UnicodeError) as e:
        raise HTTPException(400,str(e)) from e
    except Exception as e:
        raise HTTPException(422,'Document could not be indexed. Check file and API setup.') from e
    finally:
        file.file.close()

@app.post('/api/documents/ask')
def doc_ask(body:Question):
    with lock:
        doc=state['document']
    if doc is None:
        raise HTTPException(400,'Upload a document first')
    try:
        return doc.ask(body.question)
    except Exception as e:
        raise HTTPException(502,'Document assistant failed. Check API configuration.') from e

@app.delete('/api/documents')
def clear_document():
    with lock:
        state['document']=None
    return {'cleared':True}
