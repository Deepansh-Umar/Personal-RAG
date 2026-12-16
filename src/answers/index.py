"""
Embeddings and the vector store.

The store sits behind a small interface (upsert / search / digests / delete), so
the local Chroma folder can later be swapped for a hosted store (pgvector,
Chroma Cloud, Qdrant) without touching retrieval or answering. Each user gets
their own collection: one person's chunks are never searched for another.

Embeddings run locally (bge-small, ~130 MB, CPU is fine), so indexing sends
nothing to any API.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple

from .chunks import Chunk

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
# bge models are trained with this instruction on the query side only
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


# ---------------------------------------------------------------- embeddings
class Embedder(Protocol):
    name: str

    def embed_docs(self, texts: Sequence[str]) -> List[List[float]]: ...
    def embed_query(self, text: str) -> List[float]: ...


class LocalEmbedder:
    """sentence-transformers on this machine. Vectors are L2-normalised, so the
    store's L2 distance ranks exactly like cosine similarity."""

    def __init__(self, model: str = EMBED_MODEL):
        self.name = model
        self._model = None

    @property
    def model(self):
        if self._model is None:
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
            from sentence_transformers import SentenceTransformer
            try:     # use the cached copy without contacting the Hugging Face Hub
                self._model = SentenceTransformer(self.name, device="cpu", local_files_only=True)
            except Exception:   # not cached yet: download it once (~130 MB)
                self._model = SentenceTransformer(self.name, device="cpu")
        return self._model

    def embed_docs(self, texts: Sequence[str]) -> List[List[float]]:
        return self.model.encode(list(texts), batch_size=32, normalize_embeddings=True,
                                 show_progress_bar=False).tolist()

    def embed_query(self, text: str) -> List[float]:
        prefix = QUERY_INSTRUCTION if "bge" in self.name.lower() else ""
        return self.model.encode([prefix + text], normalize_embeddings=True,
                                 show_progress_bar=False)[0].tolist()

    def embed_queries(self, texts: Sequence[str]) -> List[List[float]]:
        """Many queries in one batch (job requirements matched against your evidence)."""
        prefix = QUERY_INSTRUCTION if "bge" in self.name.lower() else ""
        return self.model.encode([prefix + t for t in texts], batch_size=32, normalize_embeddings=True,
                                 show_progress_bar=False).tolist()


# ---------------------------------------------------------------- store
@dataclass
class Hit:
    id: str
    text: str
    source: str
    kind: str
    title: str
    path: str
    url: str
    score: float          # cosine similarity, 1 = identical


class VectorStore(Protocol):
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None: ...
    def search(self, vector: Sequence[float], k: int) -> List[Hit]: ...
    def digests(self) -> Dict[str, str]: ...
    def delete(self, ids: Sequence[str]) -> None: ...
    def count(self) -> int: ...
    def documents(self) -> List[Hit]: ...


def collection_name(user: str) -> str:
    slug = re.sub(r"[^a-z0-9_-]", "-", (user or "default").lower()).strip("-_") or "default"
    return f"portfolio-{slug}"[:60]


class ChromaStore:
    """A Chroma collection in a local folder (data/vectors by default)."""

    def __init__(self, path: Path, user: str = "default", embedding_model: str = EMBED_MODEL):
        import chromadb
        from chromadb.config import Settings
        path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(path), settings=Settings(anonymized_telemetry=False))   # no usage data sent
        self.col = self.client.get_or_create_collection(
            collection_name(user), embedding_function=None,
            metadata={"embedding_model": embedding_model})
        stored_model = (self.col.metadata or {}).get("embedding_model")
        if stored_model and stored_model != embedding_model:
            # vectors from another model are not comparable: start the collection over
            self.client.delete_collection(self.col.name)
            self.col = self.client.create_collection(
                collection_name(user), embedding_function=None,
                metadata={"embedding_model": embedding_model})

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if not chunks:
            return
        self.col.upsert(
            ids=[c.id for c in chunks],
            embeddings=[list(v) for v in vectors],
            documents=[c.text for c in chunks],
            metadatas=[{"source": c.source, "kind": c.kind, "title": c.title, "path": c.path,
                        "url": c.url, "digest": c.digest} for c in chunks],
        )

    def search(self, vector: Sequence[float], k: int) -> List[Hit]:
        n = self.count()
        if not n:
            return []
        r = self.col.query(query_embeddings=[list(vector)], n_results=min(k, n),
                           include=["documents", "metadatas", "distances"])
        hits = []
        docs, metas, dists = (r["documents"] or [[]])[0], (r["metadatas"] or [[]])[0], (r["distances"] or [[]])[0]
        for cid, doc, meta, dist in zip(r["ids"][0], docs, metas, dists):
            m = meta or {}
            hits.append(Hit(id=cid, text=doc or "", source=str(m.get("source", "")), kind=str(m.get("kind", "")),
                            title=str(m.get("title", "")), path=str(m.get("path", "")), url=str(m.get("url", "")),
                            score=round(1 - float(dist) / 2, 4)))   # unit vectors: L2^2 = 2 - 2cos
        return hits

    def digests(self) -> Dict[str, str]:
        got = self.col.get(include=["metadatas"])
        return {cid: str((m or {}).get("digest", "")) for cid, m in zip(got["ids"], got["metadatas"] or [])}

    def delete(self, ids: Sequence[str]) -> None:
        if ids:
            self.col.delete(ids=list(ids))

    def count(self) -> int:
        return self.col.count()

    def matrix(self) -> Tuple[List[Hit], List[List[float]]]:
        """Every chunk with its vector, for comparing many queries at once."""
        got = self.col.get(include=["documents", "metadatas", "embeddings"])
        hits = [Hit(id=cid, text=doc or "", source=str((m or {}).get("source", "")),
                    kind=str((m or {}).get("kind", "")), title=str((m or {}).get("title", "")),
                    path=str((m or {}).get("path", "")), url=str((m or {}).get("url", "")), score=0.0)
                for cid, doc, m in zip(got["ids"], got["documents"] or [], got["metadatas"] or [])]
        vecs = got.get("embeddings")
        return hits, [list(v) for v in vecs] if vecs is not None else []

    def documents(self) -> List[Hit]:
        got = self.col.get(include=["documents", "metadatas"])
        return [Hit(id=cid, text=doc or "", source=str((m or {}).get("source", "")),
                    kind=str((m or {}).get("kind", "")), title=str((m or {}).get("title", "")),
                    path=str((m or {}).get("path", "")), url=str((m or {}).get("url", "")), score=0.0)
                for cid, doc, m in zip(got["ids"], got["documents"] or [], got["metadatas"] or [])]


# ---------------------------------------------------------------- indexing
def build_index(chunks: Sequence[Chunk], store: VectorStore, embedder: Embedder,
                progress: Optional[Callable[[str], None]] = None) -> Dict[str, int]:
    """Bring the store in line with `chunks`. Only new or changed chunks are embedded;
    chunks that no longer exist are removed."""
    seen: Dict[str, Chunk] = {}
    for c in chunks:                    # ids are unique per run; keep the first on a clash
        seen.setdefault(c.id, c)
    old = store.digests()
    todo = [c for c in seen.values() if old.get(c.id) != c.digest]
    gone = [cid for cid in old if cid not in seen]
    batch = 64
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        store.upsert(part, embedder.embed_docs([c.text for c in part]))
        if progress:
            progress(f"embedded {min(i + batch, len(todo))}/{len(todo)} chunks")
    store.delete(gone)
    return {"total": len(seen), "embedded": len(todo), "removed": len(gone),
            "unchanged": len(seen) - len(todo)}


# ---------------------------------------------------------------- keyword search
_STOP = set("""a an the and or of to in on for with by at from as is are was were be been it its this that
these those you your yours i me my we our us they them their he she his her do did does have has had how what
when where which who why can could would should will about into over any some tell describe time project
projects experience worked work used use using""".split())


def tokens(text: str) -> List[str]:
    out = []
    for t in re.findall(r"[a-z0-9][a-z0-9+#.\-]*", text.lower()):
        t = t.strip(".-")
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]                                    # crude plural folding: apis -> api
        if t and t not in _STOP:
            out.append(t)
    return out


def bm25_rank(query: str, docs: Sequence[Hit], k1: float = 1.5, b: float = 0.75) -> List[Hit]:
    """Okapi BM25 over the chunk texts. Exact terms (REST, JWT, Redis) are where
    embeddings are weakest and keyword search is strongest."""
    import math
    q = set(tokens(query))
    if not q or not docs:
        return []
    toks = [tokens(d.text) for d in docs]
    avg = sum(map(len, toks)) / len(toks) or 1.0
    df = {t: sum(1 for d in toks if t in d) for t in q}
    n = len(docs)
    scored = []
    for d, tk in zip(docs, toks):
        s = 0.0
        for t in q:
            f = tk.count(t)
            if f:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(tk) / avg))
        if s > 0:
            scored.append((s, d))
    return [d for s, d in sorted(scored, key=lambda x: -x[0])]


def search(query: str, store: VectorStore, embedder: Embedder, k: int = 6,
           per_source: int = 2, mode: str = "hybrid", pool: int = 30) -> List[Hit]:
    """Top-k chunks.

    hybrid  vector and BM25 rankings merged by reciprocal rank fusion (RRF)
    vector  embeddings only

    At most `per_source` chunks come from one repository, so one long README
    cannot crowd out every other project."""
    vec = store.search(embedder.embed_query(query), pool)
    if mode == "hybrid":
        cos = {h.id: h.score for h in vec}
        kw = bm25_rank(query, store.documents())[:pool]
        fused: Dict[str, float] = {}
        by_id: Dict[str, Hit] = {}
        for ranking in (vec, kw):
            for rank, h in enumerate(ranking):
                fused[h.id] = fused.get(h.id, 0.0) + 1.0 / (60 + rank)
                by_id.setdefault(h.id, h)
        hits = sorted(by_id.values(), key=lambda h: -fused[h.id])
        for h in hits:
            h.score = cos.get(h.id, 0.0)       # show cosine similarity, rank by fusion
    else:
        hits = vec
    out, per = [], {}
    for h in hits:
        if per.get(h.source, 0) >= per_source:
            continue
        per[h.source] = per.get(h.source, 0) + 1
        out.append(h)
        if len(out) == k:
            break
    return out
