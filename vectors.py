"""Cosine similarity search: semantic embeddings in live mode, lexical demo vectors offline."""
import re
import hashlib
import numpy as np
from .config import MODE, embedding_model


def demo_vector(text):
    vector = np.zeros(512,dtype=np.float32)
    for word in re.findall(r'\b\w+\b',text.lower()):
        i = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4],'little') % len(vector)
        vector[i] += 1
    return vector


def normalize(array):
    x = np.ascontiguousarray(array,dtype=np.float32)
    return np.ascontiguousarray(x / np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12))


class VectorIndex:
    def __init__(self,texts):
        if not texts:
            raise ValueError('No text to index')
        self.texts = texts
        self.embedder = embedding_model() if MODE=='live' else None
        vectors = self.embedder.embed_documents(texts) if self.embedder else [demo_vector(t) for t in texts]
        self.matrix = normalize(vectors)
        try:
            import faiss
        except ImportError:
            if MODE=='live':
                raise RuntimeError('Install requirements-live.txt to use FAISS')
            self.index = None
        else:
            self.index = faiss.IndexFlatIP(self.matrix.shape[1])
            self.index.add(self.matrix)
        self.backend = 'FAISS' if self.index is not None else 'NumPy cosine search'

    def search(self,query,k=3):
        vector = self.embedder.embed_query(query) if self.embedder else demo_vector(query)
        q = normalize([vector])
        k = min(k,len(self.texts))
        if self.index is not None:
            scores,ids = self.index.search(q,k)
            pairs = zip(ids[0],scores[0])
        else:
            scores = (self.matrix @ q[0]); ids = np.argsort(-scores,kind='stable')[:k]
            pairs = ((i,scores[i]) for i in ids)
        return [{'index':int(i),'score':round(float(score),4),'text':self.texts[i]} for i,score in pairs if i>=0]
