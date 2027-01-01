import json
import math
import os
import re
import sqlite3
from collections import Counter

ARXIV_ID_RE = re.compile(r"^(\d{4}\.\d{4,5})(v\d+)?$")
ARXIV_OLD_RE = re.compile(r"^([a-z\-]+(?:\.[A-Z]{2})?/\d{7})(v\d+)?$")
ARXIV_URL_RE = re.compile(
    r"^https?://(?:www\.)?arxiv\.org/(?:abs|pdf|html|e-print)/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/[0-9]{7}(?:v\d+)?)(?:\.pdf)?/?$"
)
WORD_RE = re.compile(r"[a-z0-9]+")


def normalize_ref(ref):
    if not ref or not isinstance(ref, str):
        raise ValueError("provide an exact arXiv id (e.g. 2504.13958) or an arXiv URL")
    s = ref.strip()
    if s.lower().startswith("arxiv:"):
        s = s[6:].strip()
    m = ARXIV_URL_RE.match(s)
    if m:
        raw_id = m.group(1)
        return re.sub(r"v\d+$", "", raw_id)
    m = ARXIV_ID_RE.match(s) or ARXIV_OLD_RE.match(s)
    if m:
        return m.group(1)
    raise ValueError(
        f"invalid paper_ref '{ref}': pass an exact arXiv id (like 2504.13958) or arxiv.org URL, not a title or free text"
    )


def tokenize_bm25(text):
    return WORD_RE.findall((text or "").lower())


class PaperStore:
    def __init__(self, store_dir="data/papers", allow_network=False):
        self.store_dir = store_dir
        self.db_path = os.path.join(store_dir, "store.sqlite")
        self.files_dir = os.path.join(store_dir, "files")
        self.allow_network = allow_network
        self._cache_lines = {}
        self._cache_meta = {}

    def _connect(self):
        if not os.path.exists(self.db_path):
            raise FileNotFoundError(f"paper store not found at {self.db_path}")
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _load_meta_and_lines(self, paper_id):
        pid = normalize_ref(paper_id)
        if pid in self._cache_lines and pid in self._cache_meta:
            return self._cache_meta[pid], self._cache_lines[pid]

        safe_id = pid.replace("/", "_")
        pdir = os.path.join(self.files_dir, safe_id)
        md_path = os.path.join(pdir, "paper.md")
        meta_path = os.path.join(pdir, "meta.json")

        if not (os.path.exists(md_path) and os.path.exists(meta_path)):
            if not self.allow_network:
                raise FileNotFoundError(f"paper {pid} is not in the local store and network is disabled")
            raise FileNotFoundError(f"paper {pid} not cached; run fetch_and_parse.py to add it")

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        with open(md_path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()

        self._cache_meta[pid] = meta
        self._cache_lines[pid] = lines
        return meta, lines

    def list_library(self, filter_text="", limit=30):
        conn = self._connect()
        try:
            q = (filter_text or "").strip().lower()
            rows = conn.execute(
                "SELECT id, title, venue, yymm, license, word_count FROM papers WHERE status = 'ok'"
            ).fetchall()
            out = []
            for r in rows:
                if q and q not in (r["title"] or "").lower() and q not in (r["venue"] or "").lower() and q not in r["id"].lower():
                    continue
                out.append({
                    "id": r["id"],
                    "title": r["title"],
                    "venue": r["venue"],
                    "yymm": r["yymm"],
                    "license": r["license"],
                    "word_count": r["word_count"],
                })
                if len(out) >= limit:
                    break
            return {"count": len(out), "papers": out}
        finally:
            conn.close()

    def open_paper(self, paper_ref, hide_abstract=False):
        pid = normalize_ref(paper_ref)
        meta, _ = self._load_meta_and_lines(pid)
        return {
            "paper_id": pid,
            "title": meta.get("title", ""),
            "authors": meta.get("authors", ""),
            "yymm": meta.get("yymm", ""),
            "venue": meta.get("venue", ""),
            "license": meta.get("license", ""),
            "abstract": "[abstract hidden for this task; read the body sections]" if hide_abstract else meta.get("abstract", ""),
            "line_count": meta.get("line_count", 0),
            "table_count": meta.get("table_count", 0),
            "outline": meta.get("outline", []),
        }

    def read_lines(self, paper_id, start, end, max_tokens=2000):
        meta, lines = self._load_meta_and_lines(paper_id)
        total = len(lines)
        s = int(start)
        e = int(end)
        if s < 1 or s > total:
            raise ValueError(f"start {s} is out of range (paper has {total} lines)")
        e = min(total, max(s, e))

        chosen = []
        tok_est = 0
        last_line = s - 1
        for i in range(s, e + 1):
            line_str = f"L{i}: {lines[i - 1]}"
            t = max(1, int(len(line_str.split()) * 1.35))
            if chosen and tok_est + t > max_tokens:
                break
            chosen.append(line_str)
            tok_est += t
            last_line = i

        has_more = last_line < e
        return {
            "paper_id": meta["id"],
            "start": s,
            "end": last_line,
            "total_lines": total,
            "has_more": has_more,
            "next_start": last_line + 1 if has_more else None,
            "content": "\n".join(chosen),
        }

    def _section_for_line(self, outline, line_no):
        sec = ""
        for item in outline:
            if item["start_line"] <= line_no <= item["end_line"]:
                sec = item["title"]
        return sec

    def grep_paper(self, paper_id, pattern, max_hits=20):
        meta, lines = self._load_meta_and_lines(paper_id)
        if not pattern:
            raise ValueError("pattern must be non-empty")
        try:
            rx = re.compile(pattern, re.IGNORECASE)
        except re.error:
            rx = re.compile(re.escape(pattern), re.IGNORECASE)

        outline = meta.get("outline", [])
        hits = []
        cap = max(1, min(50, int(max_hits)))
        for idx, line in enumerate(lines, 1):
            if rx.search(line):
                hits.append({
                    "line": idx,
                    "section": self._section_for_line(outline, idx),
                    "text": line[:300],
                })
                if len(hits) >= cap:
                    break
        return {"paper_id": meta["id"], "pattern": pattern, "hits": hits}

    def find_passages(self, paper_id, query, k=5):
        meta, lines = self._load_meta_and_lines(paper_id)
        q_tokens = tokenize_bm25(query)
        if not q_tokens:
            raise ValueError("query must contain words")

        passages = []
        cur_lines = []
        start_ln = None
        for idx, line in enumerate(lines, 1):
            if line.strip():
                if start_ln is None:
                    start_ln = idx
                cur_lines.append(line)
            else:
                if cur_lines:
                    passages.append((start_ln, idx - 1, "\n".join(cur_lines)))
                    cur_lines = []
                    start_ln = None
        if cur_lines:
            passages.append((start_ln, len(lines), "\n".join(cur_lines)))

        docs = [tokenize_bm25(p[2]) for p in passages]
        n_docs = len(docs)
        if n_docs == 0:
            return {"paper_id": meta["id"], "query": query, "passages": []}

        avgdl = sum(len(d) for d in docs) / n_docs
        df = Counter()
        for d in docs:
            for t in set(d):
                df[t] += 1

        k1 = 1.5
        b = 0.75
        scored = []
        outline = meta.get("outline", [])
        for (s, e, text), d in zip(passages, docs):
            dl = len(d)
            if dl == 0:
                continue
            tf = Counter(d)
            score = 0.0
            for t in q_tokens:
                if t not in tf:
                    continue
                idf = math.log(1.0 + (n_docs - df[t] + 0.5) / (df[t] + 0.5))
                denom = tf[t] + k1 * (1.0 - b + b * dl / avgdl)
                score += idf * (tf[t] * (k1 + 1.0)) / denom
            if score > 0:
                scored.append((score, s, e, text))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_k = max(1, min(15, int(k)))
        out = []
        for sc, s, e, text in scored[:top_k]:
            out.append({
                "start_line": s,
                "end_line": e,
                "section": self._section_for_line(outline, s),
                "score": round(sc, 3),
                "text": text[:600],
            })
        return {"paper_id": meta["id"], "query": query, "passages": out}

    def list_tables(self, paper_id):
        meta, _ = self._load_meta_and_lines(paper_id)
        return {"paper_id": meta["id"], "tables": meta.get("tables", [])}

    def read_table(self, paper_id, index):
        pid = normalize_ref(paper_id)
        meta, _ = self._load_meta_and_lines(pid)
        idx = int(index)
        safe_id = pid.replace("/", "_")
        tpath = os.path.join(self.files_dir, safe_id, "tables", f"table_{idx}.md")
        if not os.path.exists(tpath):
            raise FileNotFoundError(f"table {idx} not found for paper {pid}")
        with open(tpath, "r", encoding="utf-8") as f:
            content = f.read()
        return {"paper_id": meta["id"], "index": idx, "content": content}

    def raw_text(self, paper_id):
        _, lines = self._load_meta_and_lines(paper_id)
        return "\n".join(lines), lines
