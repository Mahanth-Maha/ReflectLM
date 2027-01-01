import argparse
import gzip
import io
import json
import os
import re
import sqlite3
import tarfile
import time
from html.parser import HTMLParser
import requests

USER_AGENT = "ResearchReflect/0.2 (academic research; polite 3s delay)"


class ArxivHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks = []
        self.tables = []
        self.skip_depth = 0
        self.in_heading = None
        self.in_p = False
        self.in_table = False
        self.in_caption = False
        self.in_cell = False
        self.buf = []
        self.cur_table = []
        self.cur_row = []
        self.cur_caption = []
        self.cur_cell = []

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        cls = attrs_dict.get("class", "")
        if tag in ("script", "style", "nav", "header", "footer"):
            self.skip_depth += 1
            return
        if "ltx_bibliography" in cls or "ltx_authors" in cls or "ltx_dates" in cls:
            self.skip_depth += 1
            return
        if self.skip_depth > 0:
            if tag in ("div", "section", "ul", "ol", "nav", "header", "footer"):
                self.skip_depth += 1
            return
        if tag == "math" and "alttext" in attrs_dict:
            tex = " " + attrs_dict["alttext"].strip() + " "
            if self.in_cell:
                self.cur_cell.append(tex)
            elif self.in_caption:
                self.cur_caption.append(tex)
            elif self.in_p or self.in_heading:
                self.buf.append(tex)
            self.skip_depth += 1
            return
        if tag in ("h1", "h2", "h3", "h4") and not self.in_table:
            self.in_heading = tag
            self.buf = []
        elif tag == "p" and not self.in_table:
            self.in_p = True
            self.buf = []
        elif tag == "table":
            self.in_table = True
            self.cur_table = []
            self.cur_caption = []
        elif tag == "figcaption" or (tag == "caption" and self.in_table):
            self.in_caption = True
            self.cur_caption = []
        elif tag == "tr" and self.in_table:
            self.cur_row = []
        elif tag in ("td", "th") and self.in_table:
            self.in_cell = True
            self.cur_cell = []

    def handle_endtag(self, tag):
        if self.skip_depth > 0:
            if tag in ("script", "style", "nav", "header", "footer", "math", "div", "section", "ul", "ol"):
                self.skip_depth = max(0, self.skip_depth - 1)
            return
        if tag == self.in_heading:
            text = " ".join("".join(self.buf).split())
            if text:
                level = {"h1": "#", "h2": "##", "h3": "###", "h4": "####"}[tag]
                self.blocks.append(("heading", f"{level} {text}"))
            self.in_heading = None
            self.buf = []
        elif tag == "p" and self.in_p:
            text = " ".join("".join(self.buf).split())
            if text and not text.startswith("Content selection saved.") and not text.startswith("Describe the issue"):
                self.blocks.append(("para", text))
            self.in_p = False
            self.buf = []
        elif tag in ("td", "th") and self.in_cell:
            self.cur_row.append(" ".join("".join(self.cur_cell).split()))
            self.in_cell = False
            self.cur_cell = []
        elif tag == "tr" and self.in_table:
            if any(c for c in self.cur_row):
                self.cur_table.append(self.cur_row)
            self.cur_row = []
        elif tag in ("figcaption", "caption") and self.in_caption:
            self.in_caption = False
        elif tag == "table" and self.in_table:
            if self.cur_table:
                cap = " ".join("".join(self.cur_caption).split())
                self.tables.append({"caption": cap, "rows": self.cur_table})
            self.in_table = False
            self.cur_table = []

    def handle_data(self, data):
        if self.skip_depth > 0:
            return
        if self.in_cell:
            self.cur_cell.append(data)
        elif self.in_caption:
            self.cur_caption.append(data)
        elif self.in_p or self.in_heading:
            self.buf.append(data)


def table_to_md(rows):
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    norm = [r + [""] * (width - len(r)) for r in rows]
    clean = [[c.replace("|", "\\|").strip() for c in r] for r in norm]
    lines = ["| " + " | ".join(clean[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
    for r in clean[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def parse_html(html_text):
    p = ArxivHTMLParser()
    p.feed(html_text)
    lines = []
    for kind, text in p.blocks:
        if kind == "heading":
            lines.append("")
            lines.append(text)
            lines.append("")
        else:
            lines.append(text)
            lines.append("")
    md = "\n".join(lines).strip()
    tables_md = []
    for idx, t in enumerate(p.tables, 1):
        md_t = table_to_md(t["rows"])
        if md_t:
            tables_md.append({"index": idx, "caption": t["caption"], "markdown": md_t})
    return md, tables_md


def strip_latex_commands(s):
    s = re.sub(r"(?m)%.*$", "", s)
    s = re.sub(r"\\(cite|citep|citet|ref|eqref|label)\{[^}]*\}", "", s)
    s = re.sub(r"\\(textbf|textit|emph|texttt|mathrm|mathbf)\{([^}]*)\}", r"\2", s)
    s = re.sub(r"\\begin\{[^}]*\}|\\end\{[^}]*\}", "\n", s)
    s = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", s)
    s = s.replace("{", "").replace("}", "")
    return s


def parse_latex_bytes(raw_bytes):
    tex_files = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:*") as tf:
            for m in tf.getmembers():
                if m.isfile() and m.name.endswith(".tex"):
                    f = tf.extractfile(m)
                    if f:
                        tex_files[m.name] = f.read().decode("utf-8", errors="ignore")
    except Exception:
        try:
            text = gzip.decompress(raw_bytes).decode("utf-8", errors="ignore")
            tex_files["main.tex"] = text
        except Exception:
            text = raw_bytes.decode("utf-8", errors="ignore")
            if "\\section" in text:
                tex_files["main.tex"] = text

    if not tex_files:
        return "", []

    main_name = None
    for name, content in tex_files.items():
        if "\\documentclass" in content and "\\begin{document}" in content:
            main_name = name
            break
    if main_name is None:
        main_name = max(tex_files, key=lambda k: len(tex_files[k]))

    src = tex_files[main_name]
    base_dir = os.path.dirname(main_name)

    def repl_input(match):
        target = match.group(1).strip()
        if not target.endswith(".tex"):
            target += ".tex"
        cand = os.path.normpath(os.path.join(base_dir, target)).replace("\\", "/")
        for k, v in tex_files.items():
            if k.endswith(cand) or os.path.basename(k) == os.path.basename(target):
                return "\n" + v + "\n"
        return ""

    for _ in range(3):
        src = re.sub(r"\\(?:input|include)\{([^}]+)\}", repl_input, src)

    m = re.search(r"\\begin\{document\}(.*)\\end\{document\}", src, re.DOTALL)
    body = m.group(1) if m else src
    bib = re.search(r"\\begin\{thebibliography\}|\\bibliography\{", body)
    if bib:
        body = body[:bib.start()]

    body = re.sub(r"\\section\*?\{([^}]+)\}", r"\n\n## \1\n\n", body)
    body = re.sub(r"\\subsection\*?\{([^}]+)\}", r"\n\n### \1\n\n", body)
    body = re.sub(r"\\subsubsection\*?\{([^}]+)\}", r"\n\n#### \1\n\n", body)
    cleaned = strip_latex_commands(body)
    out_lines = []
    for para in re.split(r"\n\s*\n", cleaned):
        p = " ".join(para.split())
        if p:
            out_lines.append(p)
            out_lines.append("")
    return "\n".join(out_lines).strip(), []


def build_outline(md_text):
    lines = md_text.splitlines()
    headings = []
    for idx, line in enumerate(lines, 1):
        m = re.match(r"^(#{1,4})\s+(.+)$", line.strip())
        if m:
            headings.append((idx, len(m.group(1)), m.group(2).strip()))
    outline = []
    for i, (start, level, title) in enumerate(headings):
        end = headings[i + 1][0] - 1 if i + 1 < len(headings) else len(lines)
        chunk = "\n".join(lines[start - 1:end])
        words = len(chunk.split())
        outline.append({
            "title": title,
            "level": level,
            "start_line": start,
            "end_line": end,
            "word_count": words,
            "est_tokens": int(words * 1.35),
        })
    return outline, len(lines)


def init_db(db_path):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS papers (
            id TEXT PRIMARY KEY,
            target_split TEXT,
            final_split TEXT,
            venue TEXT,
            yymm TEXT,
            categories TEXT,
            license TEXT,
            title TEXT,
            authors TEXT,
            abstract TEXT,
            source_type TEXT,
            status TEXT,
            word_count INTEGER,
            est_tokens INTEGER,
            line_count INTEGER,
            section_count INTEGER,
            table_count INTEGER,
            md_path TEXT,
            meta_path TEXT
        )
        """
    )
    conn.commit()
    return conn


def polite_get(session, url, delay, last_req_ts, max_retries=3):
    wait = delay - (time.time() - last_req_ts[0])
    if wait > 0:
        time.sleep(wait)
    for attempt in range(max_retries):
        last_req_ts[0] = time.time()
        try:
            r = session.get(url, timeout=30)
        except requests.RequestException:
            if attempt == max_retries - 1:
                return None
            time.sleep(min(delay, 1.0) * (attempt + 1))
            continue
        if r.status_code == 200:
            return r
        if r.status_code == 404:
            return r
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(delay * (2 ** (attempt + 1)))
            continue
        return r
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="data/papers/candidates.jsonl")
    ap.add_argument("--out-dir", default="data/papers")
    ap.add_argument("--delay", type=float, default=3.1)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    db_path = os.path.join(args.out_dir, "store.sqlite")
    files_root = os.path.join(args.out_dir, "files")
    os.makedirs(files_root, exist_ok=True)
    conn = init_db(db_path)

    done_ids = {row[0] for row in conn.execute("SELECT id FROM papers")}
    rows = []
    with open(args.candidates, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    if args.limit > 0:
        rows = rows[:args.limit]

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    last_ts = [0.0]

    ok = 0
    failed = 0
    skipped = 0

    for idx, rec in enumerate(rows, 1):
        aid = rec["id"]
        if aid in done_ids:
            skipped += 1
            continue

        md_text = ""
        tables = []
        source_type = "none"

        r_html = polite_get(session, f"https://arxiv.org/html/{aid}", args.delay, last_ts)
        if r_html is not None and r_html.status_code == 200 and "<html" in r_html.text[:2000].lower():
            md_text, tables = parse_html(r_html.text)
            if len(md_text.split()) >= 1500:
                source_type = "html"

        r_tex = None
        if source_type == "none":
            r_tex = polite_get(session, f"https://arxiv.org/e-print/{aid}", args.delay, last_ts)
            if r_tex is not None and r_tex.status_code == 200 and len(r_tex.content) > 500:
                if not r_tex.content[:4].startswith(b"%PDF"):
                    md_text, tables = parse_latex_bytes(r_tex.content)
                    if len(md_text.split()) >= 1500:
                        source_type = "latex"

        if source_type == "none" and r_html is None and r_tex is None:
            raise RuntimeError("network unreachable while fetching from arxiv.org")

        if source_type == "none":
            failed += 1
            conn.execute(
                "INSERT OR REPLACE INTO papers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    aid, rec["target_split"], None, rec["venue"], rec["yymm"],
                    rec["categories"], rec["license"], rec["title"], rec["authors"],
                    rec["abstract"], "none", "failed", 0, 0, 0, 0, 0, "", "",
                ),
            )
            conn.commit()
        else:
            ok += 1
            safe_id = aid.replace("/", "_")
            pdir = os.path.join(files_root, safe_id)
            os.makedirs(pdir, exist_ok=True)

            full_md = f"# {rec['title']}\n\n## Abstract\n\n{rec['abstract']}\n\n{md_text}\n"
            outline, line_count = build_outline(full_md)
            word_count = len(full_md.split())
            est_tokens = int(word_count * 1.35)

            md_path = os.path.join(pdir, "paper.md")
            with open(md_path, "w", encoding="utf-8") as mf:
                mf.write(full_md)

            tables_dir = os.path.join(pdir, "tables")
            if tables:
                os.makedirs(tables_dir, exist_ok=True)
                for t in tables:
                    tpath = os.path.join(tables_dir, f"table_{t['index']}.md")
                    with open(tpath, "w", encoding="utf-8") as tf:
                        if t["caption"]:
                            tf.write(f"Caption: {t['caption']}\n\n")
                        tf.write(t["markdown"] + "\n")

            meta = {
                "id": aid,
                "title": rec["title"],
                "authors": rec["authors"],
                "yymm": rec["yymm"],
                "venue": rec["venue"],
                "categories": rec["categories"],
                "license": rec["license"],
                "abstract": rec["abstract"],
                "source_type": source_type,
                "word_count": word_count,
                "est_tokens": est_tokens,
                "line_count": line_count,
                "section_count": len(outline),
                "table_count": len(tables),
                "outline": outline,
                "tables": [{"index": t["index"], "caption": t["caption"]} for t in tables],
            }
            meta_path = os.path.join(pdir, "meta.json")
            with open(meta_path, "w", encoding="utf-8") as jf:
                json.dump(meta, jf, ensure_ascii=False, indent=2)

            conn.execute(
                "INSERT OR REPLACE INTO papers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    aid, rec["target_split"], None, rec["venue"], rec["yymm"],
                    rec["categories"], rec["license"], rec["title"], rec["authors"],
                    rec["abstract"], source_type, "ok", word_count, est_tokens,
                    line_count, len(outline), len(tables), md_path, meta_path,
                ),
            )
            conn.commit()

        if idx % 20 == 0 or idx == len(rows):
            print(f"[{idx}/{len(rows)}] ok={ok} failed={failed} skipped={skipped}", flush=True)

    conn.close()


if __name__ == "__main__":
    main()
