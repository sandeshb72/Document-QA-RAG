import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / '.env')
MODE = os.getenv('APP_MODE', 'demo').lower()
if MODE not in ('demo', 'live'):
    raise RuntimeError('APP_MODE must be demo or live')

def chat_model():
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=os.getenv('CHAT_MODEL', 'gpt-4o-mini'), temperature=0,
                      timeout=40, max_retries=0)

def embedding_model():
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model=os.getenv('EMBEDDING_MODEL', 'text-embedding-3-small'),
                            request_timeout=40, max_retries=0)
