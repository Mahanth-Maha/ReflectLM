import argparse
import json
import os
import sqlite3

from harness.runlog import RunLogger


def build_db(snapshot_path, db_path, with_abstract=False, batch_size=20000):
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    if os.path.exists(db_path):
        os.remove(db_path)

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode = OFF")
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute("PRAGMA temp_store = MEMORY")

    conn.execute(
        """
        CREATE TABLE papers_meta (
            id TEXT PRIMARY KEY,
            title TEXT,
            authors TEXT,
            categories TEXT,
            license TEXT,
            yymm TEXT,
            abstract TEXT
        )
        """
    )
    if with_abstract:
        conn.execute(
            """
            CREATE VIRTUAL TABLE papers_fts USING fts5(
                id UNINDEXED,
                title,
                authors,
                abstract,
                tokenize='porter unicode61'
            )
            """
        )
    else:
        conn.execute(
            """
            CREATE VIRTUAL TABLE papers_fts USING fts5(
                id UNINDEXED,
                title,
                authors,
                tokenize='porter unicode61'
            )
            """
        )

    meta_batch = []
    fts_batch = []
    total = 0

    with open(snapshot_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            aid = d.get("id", "")
            if not aid:
                continue
            title = " ".join((d.get("title") or "").split())
            authors = " ".join((d.get("authors") or "").split())
            cats = d.get("categories") or ""
            lic = d.get("license") or ""
            yymm = aid[:4] if len(aid) >= 4 and aid[:4].isdigit() else ""
            abstract = " ".join((d.get("abstract") or "").split()) if with_abstract else ""

            meta_batch.append((aid, title, authors, cats, lic, yymm, abstract))
            if with_abstract:
                fts_batch.append((aid, title, authors, abstract))
            else:
                fts_batch.append((aid, title, authors))
            total += 1

            if len(meta_batch) >= batch_size:
                conn.executemany("INSERT OR IGNORE INTO papers_meta VALUES (?,?,?,?,?,?,?)", meta_batch)
                if with_abstract:
                    conn.executemany("INSERT INTO papers_fts VALUES (?,?,?,?)", fts_batch)
                else:
                    conn.executemany("INSERT INTO papers_fts VALUES (?,?,?)", fts_batch)
                conn.commit()
                meta_batch.clear()
                fts_batch.clear()

    if meta_batch:
        conn.executemany("INSERT OR IGNORE INTO papers_meta VALUES (?,?,?,?,?,?,?)", meta_batch)
        if with_abstract:
            conn.executemany("INSERT INTO papers_fts VALUES (?,?,?,?)", fts_batch)
        else:
            conn.executemany("INSERT INTO papers_fts VALUES (?,?,?)", fts_batch)
        conn.commit()

    conn.execute("INSERT INTO papers_fts(papers_fts) VALUES('optimize')")
    conn.commit()
    conn.close()
    return total


def search_db(db_path, query, limit=10):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    tokens = [t.strip('"\'.,:;!?()[]{}') for t in query.split() if len(t.strip('"\'.,:;!?()[]{}')) >= 2]
    fts_q = " ".join(f'"{t}"' for t in tokens) if tokens else query
    rows = conn.execute(
        """
        SELECT m.id, m.title, m.authors, m.categories, m.license, m.yymm,
               (CASE WHEN lower(m.title) = lower(?) THEN -1000.0 ELSE bm25(papers_fts, 10.0, 1.0) END) AS rank
        FROM papers_fts
        JOIN papers_meta m ON m.id = papers_fts.id
        WHERE papers_fts MATCH ?
        ORDER BY rank, length(m.title)
        LIMIT ?
        """,
        (query.strip(), fts_q, limit),
    ).fetchall()
    conn.close()
    return [
        {
            "id": r["id"],
            "url": f"https://arxiv.org/abs/{r['id']}",
            "title": r["title"],
            "authors": r["authors"],
            "categories": r["categories"],
            "license": r["license"],
            "yymm": r["yymm"],
        }
        for r in rows
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default="data/arxiv_meta/arxiv-metadata-oai-snapshot.json")
    ap.add_argument("--db", default="data/arxiv_meta/arxiv_search.sqlite")
    ap.add_argument("--with-abstract", action="store_true")
    ap.add_argument("--query", default=None)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--log-dir", default="logs")
    args = ap.parse_args()

    if args.query:
        res = search_db(args.db, args.query, args.limit)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    logger = RunLogger("data", "build_search_db", args.log_dir)
    logger.info(f"indexing {args.snapshot} -> {args.db} (with_abstract={args.with_abstract})")
    n = build_db(args.snapshot, args.db, with_abstract=args.with_abstract)
    size_mb = round(os.path.getsize(args.db) / (1024 * 1024), 1)
    logger.info(f"indexed {n} papers ({size_mb} MB)")
    logger.finish(status="ok", metrics={"papers": n, "size_mb": size_mb}, extra={"db": args.db})


if __name__ == "__main__":
    main()
