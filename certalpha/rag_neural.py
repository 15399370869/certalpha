"""Optional offline document retrieval experiment. No PIT or production fallback."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from ._paths import RUNS_DIR
from .rag_discovery import source_family
from .rag_evidence import build_evidence_packet, get_index
from .rag_fields import parse_fields

MODEL_DIR = Path(RUNS_DIR)/"rag_models_v3"
WEIGHTS = {"encoder":"354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026",
           "reranker":"5daeca2481a76b5976a2bdc32f0a78532b6716da4f8cd3ff59460ef8d2f359b4"}


def cached_matrix(path, profile, texts, embed, width):
    """Cache exact model inputs only. Never use a previous snapshot as a fallback."""
    version = hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest()
    ids = [hashlib.sha256((version+text).encode()).hexdigest() for text in texts]
    path.parent.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(path,timeout=10)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS embeddings (id TEXT PRIMARY KEY, value BLOB, checksum TEXT)")
        vectors, missing = {}, {}
        for key,text in zip(ids,texts,strict=True):
            row = db.execute("SELECT value,checksum FROM embeddings WHERE id=?",(key,)).fetchone()
            if (row and isinstance(row[0],bytes) and len(row[0])==4*width
                    and hashlib.sha256(key.encode()+row[0]).hexdigest()==row[1]):
                vector=np.frombuffer(row[0],dtype="<f4")
                if np.isfinite(vector).all() and abs(np.linalg.norm(vector)-1)<1e-4:
                    vectors[key]=vector
                    continue
            missing[key]=text
        if missing:
            fresh=np.asarray(embed(list(missing.values())),dtype="<f4")
            if (fresh.shape!=(len(missing),width) or not np.isfinite(fresh).all()
                    or not np.allclose(np.linalg.norm(fresh,axis=1),1,atol=1e-4)):
                raise ValueError("模型向量无效")
            for key,vector in zip(missing,fresh,strict=True):
                raw=vector.tobytes()
                db.execute("INSERT OR REPLACE INTO embeddings VALUES (?,?,?)",
                           (key,raw,hashlib.sha256(key.encode()+raw).hexdigest()))
                vectors[key]=vector
        # Only the active permission-filtered snapshot is retained per corpus.
        db.executemany("DELETE FROM embeddings WHERE id=?",[(k,) for k, in db.execute(
            "SELECT id FROM embeddings") if k not in vectors])
    return np.stack([vectors[k] for k in ids]),dict(encoded=len(missing),reused=len(ids)-len(missing))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def rank_pool(pool, logits, k):
    """Limit overconfident semantic matches. Return at most one member per report."""
    if len(pool) != len(logits) or not np.isfinite(logits).all():
        raise ValueError("重排输出无效")
    scores = [dict(item, logit=float(logit)) for item,logit in zip(pool,logits,strict=True)
              if item["lexical_rank"] is not None or logit>0]
    used, ranked = set(), []
    for item in sorted(scores,key=lambda r:-r["logit"]):
        key = source_family(item["doc"])
        if key in used:
            continue
        ranked.append(item)
        used.add(key)
        if len(ranked)==k:
            break
    return ranked


def preserve_baseline(baseline, ranked, k):
    """Protect refusal and the first result for the user's actual k, even with a wider pool."""
    if not baseline:
        return []
    chosen, seen = [], set()
    for doc in [baseline[0], *ranked, *baseline[1:]]:
        group = source_family(doc)
        if group not in seen:
            chosen.append(doc)
            seen.add(group)
        if len(chosen) == k:
            break
    return chosen


class LocalSearch:
    """BGE document sketches + passage cross-encoder. Only discovery metadata leaves this method."""
    def __init__(self, index):
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
        self.index = index
        self.torch = torch
        self.hashes = {}
        for name,cls in (("encoder",AutoModel),("reranker",AutoModelForSequenceClassification)):
            path = MODEL_DIR/name
            files = {f:sha(path/f) for f in ("config.json","tokenizer_config.json","tokenizer.json",
                                              "special_tokens_map.json","model.safetensors")}
            if files["model.safetensors"] != WEIGHTS[name]:
                raise ValueError("未知检索权重")
            self.hashes[name] = files
            tok = AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
            model = cls.from_pretrained(path,local_files_only=True,trust_remote_code=False,
                                        use_safetensors=True).eval()
            setattr(self,name,(tok,model))
        docs = {}
        for c in index.chunks:
            if not index.usage.allows(c.doc,"model_excerpt"):
                raise ValueError("模型无摘录权限")
            docs.setdefault(c.doc,c)
        self.cards = list(docs.values())
        self.check_version()
        scope = hashlib.sha256(str(Path(index.notes_dir).resolve()).encode()).hexdigest()
        cache = Path(RUNS_DIR)/"rag_index_v1"/(scope+".bge.sqlite3")
        texts = [self.snippet(c) for c in self.cards]
        try:
            self.matrix,self.cache_stats = cached_matrix(cache,["cls128-v1",self.hashes["encoder"]],
                texts,self.embed,self.encoder[1].config.hidden_size)
        except (OSError,sqlite3.Error):
            self.matrix,self.cache_stats = self.embed(texts),dict(encoded=len(texts),reused=0)
        self.check_version()

    @staticmethod
    def snippet(c):
        return (c.heading[:120]+" "+c.text[:420]).strip()

    def check_version(self):
        current = get_index(self.index.notes_dir, purpose="model_excerpt")
        if current.corpus_version != self.index.corpus_version:
            raise ValueError("语料或权限已变化，请重新建索引")

    def guarded_documents(self, query, k=4, *, as_of=None):
        """Exploration-only document identifiers, never a source of formal citations."""
        if as_of is not None or parse_fields(query) or not query.strip() or not 1<=k<=8:
            raise ValueError("仅支持当前语料的探索性自然语言查询")
        self.check_version()
        packet = build_evidence_packet(query,self.index,top_k=k,fusion=True,include_weak=True,discovery=True)
        baseline = packet["retrieved_docs"]
        if not baseline:
            return []
        # Route exact, short or unambiguous lookups without paying for cross-encoding.
        if len(query.strip())<=4 or (packet["entries"][0]["retrieval_confidence"]=="strong"
                and query.lower() in packet["entries"][0]["heading"].lower()):
            return baseline
        return preserve_baseline(baseline,[r["doc"] for r in self._rank(query,k)],k)

    def embed(self, texts):
        tok,model = self.encoder
        parts = []
        with self.torch.inference_mode():
            for start in range(0,len(texts),16):
                batch = tok(texts[start:start+16],max_length=128,padding=True,truncation=True,return_tensors="pt")
                vec = model(**batch).last_hidden_state[:,0]
                parts.append(self.torch.nn.functional.normalize(vec,dim=1).numpy())
        return np.vstack(parts)

    def search(self,query,k=4,*,as_of=None):
        if as_of is not None or parse_fields(query) or not query.strip() or not 1<=k<=8:
            raise ValueError("仅支持当前语料的探索性自然语言查询")
        self.check_version()
        return self._rank(query,k)

    def _rank(self,query,k):
        ix = self.index
        entries = build_evidence_packet(query,ix,top_k=8,include_weak=True,fusion=True,discovery=True)["entries"]
        # Keep the existing refusal boundary. No dense-only answer for an unsupported query.
        if not entries:
            return []
        vector = self.embed(["为这个句子生成表示以用于检索相关文章："+query])[0]
        scores = self.matrix @ vector
        positions = {c.doc:i for i,c in enumerate(self.cards)}
        pool = {}
        def add(c,rank):
            pool.setdefault(c.doc,dict(doc=c.doc,chunk_id=c.chunk_id,lexical_rank=rank,
                cosine=float(scores[positions[c.doc]]),document_sha256=c.document_sha256,
                char_start=c.char_start,char_end=c.char_end,formal_claim_support=False))
        for i,e in enumerate(entries,1):
            add(ix.chunks[ix.positions[e["chunk_id"]]],i)
        for pos in np.argsort(-scores,kind="stable")[:6]:
            add(self.cards[pos],None)
        items = list(pool.values())
        tok,model = self.reranker
        texts = [self.snippet(ix.chunks[ix.positions[r["chunk_id"]]]) for r in items]
        batch = tok([query]*len(items),texts,max_length=192,truncation=True,padding=True,return_tensors="pt")
        with self.torch.inference_mode():
            logits = model(**batch).logits.flatten().tolist()
        return rank_pool(items,logits,k)
