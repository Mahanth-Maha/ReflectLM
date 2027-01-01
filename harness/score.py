import re
from collections import Counter

from harness.parse import parse_with_adapter, strip_think

NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(%)?(?![A-Za-z0-9_])")
QUOTE_RE = re.compile(r'"([^"]{12,300})"')
LINE_CITE_RE = re.compile(r"\[L(\d+)(?:\s*[-–to]+\s*L?(\d+))?\]")
WORD_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "by",
    "at", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "that", "this", "these", "those", "it", "its", "their", "they", "we",
    "our", "which", "who", "into", "over", "under", "between", "through",
    "than", "more", "most", "such", "also", "can", "may", "not", "but", "has", "have",
}

REQUIRED_HEADINGS = [
    "tl;dr",
    "problem",
    "method",
    "key results",
    "limitations",
    "why it matters",
]

UNANSWERABLE_RE = re.compile(
    r"\b(not (?:mentioned|stated|reported|specified|provided|found|in the paper|present)|"
    r"does not (?:mention|state|report|specify|contain|provide)|"
    r"cannot be (?:determined|answered)|no information|unanswerable)\b",
    re.IGNORECASE,
)


def norm_val(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 6)
    if isinstance(v, str):
        return " ".join(v.strip().lower().split())
    if isinstance(v, list):
        return [norm_val(x) for x in v]
    if isinstance(v, dict):
        return {k: norm_val(val) for k, val in sorted(v.items())}
    return v


def call_matches(pred, gold):
    if pred.get("name") != gold.get("name"):
        return False
    p_args = pred.get("arguments") or {}
    g_args = gold.get("arguments") or {}
    for k in p_args:
        if k not in g_args:
            return False
    for k, gv in g_args.items():
        if k not in p_args:
            if isinstance(gv, list) and "" in gv:
                continue
            return False
        pv = p_args[k]
        if isinstance(gv, list):
            if any(norm_val(pv) == norm_val(x) for x in gv):
                continue
            return False
        if norm_val(pv) != norm_val(gv):
            return False
    return True


def score_tool_call(pred_text, gold_calls, schemas=None, adapter="qwen3_xml", partial=False):
    parsed = parse_with_adapter(pred_text, schemas=schemas, adapter=adapter)
    pred_calls = parsed["calls"]
    errors = parsed["errors"]
    gold = gold_calls or []

    if errors:
        return {"total": -0.5, "reason": errors[0], "format_drift": parsed["format_drift"]}

    if not gold:
        if not pred_calls:
            return {"total": 1.0, "reason": "ok_abstain", "format_drift": parsed["format_drift"]}
        return {"total": -0.5, "reason": "false_call", "format_drift": parsed["format_drift"]}

    if not pred_calls:
        return {"total": 0.0, "reason": "no_call", "format_drift": parsed["format_drift"]}

    used = set()
    matched = 0
    for gc in gold:
        for i, pc in enumerate(pred_calls):
            if i not in used and call_matches(pc, gc):
                used.add(i)
                matched += 1
                break

    if matched == len(gold) and len(pred_calls) == len(gold):
        return {"total": 1.0, "reason": "ok", "format_drift": parsed["format_drift"]}

    if not partial:
        reason = "wrong_count" if len(pred_calls) != len(gold) else "wrong_args_or_fn"
        return {"total": 0.0, "reason": reason, "format_drift": parsed["format_drift"]}

    pred_names = Counter(c["name"] for c in pred_calls)
    gold_names = Counter(c["name"] for c in gold)
    name_inter = sum((pred_names & gold_names).values())
    name_f1 = (2 * name_inter) / (len(pred_calls) + len(gold)) if (pred_calls or gold) else 0.0

    key_hits = 0
    key_total_p = 0
    key_total_g = 0
    val_hits = 0
    val_total = 0
    used_g = set()
    for pc in pred_calls:
        for gi, gc in enumerate(gold):
            if gi not in used_g and pc["name"] == gc["name"]:
                used_g.add(gi)
                pk = set((pc.get("arguments") or {}).keys())
                gk = set((gc.get("arguments") or {}).keys())
                key_hits += len(pk & gk)
                key_total_p += len(pk)
                key_total_g += len(gk)
                for k in gk:
                    val_total += 1
                    if k in pk and norm_val(pc["arguments"][k]) == norm_val(gc["arguments"][k]):
                        val_hits += 1
                break

    key_f1 = (2 * key_hits) / (key_total_p + key_total_g) if (key_total_p + key_total_g) else 1.0
    val_acc = val_hits / val_total if val_total else 1.0
    extra = max(0, len(pred_calls) - len(gold))
    score = 0.2 * name_f1 + 0.3 * key_f1 + 0.5 * val_acc - 0.2 * extra
    score = max(-0.5, min(1.0, score))
    return {"total": round(score, 4), "reason": "partial", "format_drift": parsed["format_drift"]}


def extract_numbers(text):
    out = []
    cleaned = LINE_CITE_RE.sub("", text or "")
    for num_str, pct in NUM_RE.findall(cleaned):
        val = float(num_str)
        out.append((num_str, val, bool(pct)))
    return out


def number_variants(val, is_pct):
    vs = {round(val, 4), round(val, 3), round(val, 2), round(val, 1)}
    if is_pct:
        vs.update({round(val / 100.0, 4), round(val / 100.0, 3), round(val / 100.0, 2)})
    elif 0.0 < val <= 1.0:
        vs.update({round(val * 100.0, 2), round(val * 100.0, 1)})
    return vs


def verify_numbers(summary_text, paper_text):
    s_nums = extract_numbers(summary_text)
    if not s_nums:
        return 0.5, []
    p_vals = set()
    for _, v, is_pct in extract_numbers(paper_text):
        p_vals.update(number_variants(v, is_pct))
    missing = []
    hits = 0
    for raw, v, is_pct in s_nums:
        if number_variants(v, is_pct) & p_vals:
            hits += 1
        else:
            missing.append(raw + ("%" if is_pct else ""))
    return hits / len(s_nums), missing


def content_words(text):
    words = WORD_RE.findall((text or "").lower())
    return {w for w in words if len(w) > 2 and w not in STOPWORDS}


def verify_quotes_and_sections(summary_text, paper_text, outline):
    low_paper = " ".join((paper_text or "").lower().split())
    quotes = QUOTE_RE.findall(summary_text or "")
    if quotes:
        valid_q = sum(1 for q in quotes if " ".join(q.lower().split()) in low_paper)
        q_score = valid_q / len(quotes)
    else:
        q_score = 1.0

    sec_titles = [o["title"].lower() for o in (outline or []) if len(o.get("title", "")) >= 3]
    low_sum = (summary_text or "").lower()
    matched_secs = sum(1 for t in sec_titles if t in low_sum)
    sec_score = min(1.0, matched_secs / 3.0)
    return 0.5 * q_score + 0.5 * sec_score


def verify_citation_grounding(summary_text, lines, min_overlap=0.30):
    sections = {}
    cur = ""
    for line in (summary_text or "").splitlines():
        m = re.match(r"^##+\s+(.+)$", line.strip())
        if m:
            cur = m.group(1).strip().lower()
            sections[cur] = []
        elif cur:
            sections[cur].append(line)

    target_text = "\n".join(sections.get("method", []) + sections.get("key results", []))
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n-\s+|\n\*\s+", target_text) if len(s.strip().split()) >= 5]
    if not sents:
        return 0.0

    grounded = 0
    total_lines = len(lines)
    for s in sents:
        cites = LINE_CITE_RE.findall(s)
        if not cites or len(cites) > 1:
            continue
        start = int(cites[0][0])
        end = int(cites[0][1]) if cites[0][1] else start
        if start < 1 or end > total_lines or end < start or (end - start) > 60:
            continue
        cited_text = " ".join(lines[start - 1:end])
        s_clean = LINE_CITE_RE.sub("", s)
        s_words = content_words(s_clean)
        c_words = content_words(cited_text)
        if not s_words:
            continue
        overlap = len(s_words & c_words) / len(s_words)
        s_nums = extract_numbers(s_clean)
        if s_nums:
            num_score, _ = verify_numbers(s_clean, cited_text)
        else:
            num_score = 1.0
        if overlap >= min_overlap and num_score >= 0.99:
            grounded += 1
    return grounded / len(sents)


def verify_structure(summary_text):
    low = (summary_text or "").lower()
    headings = [m.group(1).strip().lower() for m in re.finditer(r"(?m)^##+\s+(.+)$", low)]
    found = sum(1 for h in REQUIRED_HEADINGS if any(h in x for x in headings))
    heading_score = found / len(REQUIRED_HEADINGS)
    wc = len((summary_text or "").split())
    len_ok = 1.0 if 250 <= wc <= 900 else (0.5 if 150 <= wc <= 1200 else 0.0)
    return 0.7 * heading_score + 0.3 * len_ok


def verify_anchor_coverage(summary_text, checklist):
    if not checklist:
        return 1.0
    low = " ".join((summary_text or "").lower().split())
    covered = 0
    for item in checklist:
        anchors = item.get("anchors") or []
        if not anchors:
            continue
        if any(str(a).lower() in low for a in anchors):
            covered += 1
    return covered / len(checklist)


def score_summary(traj, paper_text, lines, outline, checklist=None, min_cite_overlap=0.30):
    notes = traj.get("notes") or {}
    gate_ok = (
        traj.get("stop_reason") == "final_answer"
        and traj.get("total_calls", 0) <= 12
        and traj.get("total_errors", 0) <= 3
        and len(notes) >= 1
    )
    if not gate_ok:
        return {"total": 0.0, "gate_ok": False, "parts": {}}

    summary_text = next(iter(notes.values()))
    p_struct = verify_structure(summary_text)
    p_num, missing_nums = verify_numbers(summary_text, paper_text)
    p_quote_sec = verify_quotes_and_sections(summary_text, paper_text, outline)
    p_cite = verify_citation_grounding(summary_text, lines, min_overlap=min_cite_overlap)
    p_cov = verify_anchor_coverage(summary_text, checklist)

    calls = traj.get("total_calls", 0)
    rep = traj.get("repeated_calls", 0)
    p_eff = max(0.0, 1.0 - max(0, calls - 8) * 0.15 - rep * 0.25)

    parts = {
        "structure": round(p_struct, 4),
        "number_faithfulness": round(p_num, 4),
        "quote_and_section": round(p_quote_sec, 4),
        "citation_grounding": round(p_cite, 4),
        "anchor_coverage": round(p_cov, 4),
        "efficiency": round(p_eff, 4),
    }
    total = (
        0.10 * p_struct
        + 0.20 * p_num
        + 0.10 * p_quote_sec
        + 0.20 * p_cite
        + 0.35 * p_cov
        + 0.05 * p_eff
    )
    return {"total": round(total, 4), "gate_ok": True, "parts": parts, "missing_numbers": missing_nums}


def token_f1(pred, gold):
    p_toks = Counter(WORD_RE.findall((pred or "").lower()))
    g_toks = Counter(WORD_RE.findall((gold or "").lower()))
    if not p_toks or not g_toks:
        return 0.0
    common = sum((p_toks & g_toks).values())
    if common == 0:
        return 0.0
    prec = common / sum(p_toks.values())
    rec = common / sum(g_toks.values())
    return 2 * prec * rec / (prec + rec)


def score_qa(traj, gold_answer="", evidence_lines=None, unanswerable=False, paper_text=""):
    ans = strip_think(traj.get("final_answer", ""))
    gate_ok = traj.get("stop_reason") == "final_answer" and traj.get("total_errors", 0) <= 3
    if not gate_ok or not ans:
        return {"total": 0.0, "gate_ok": False, "parts": {}}

    calls = traj.get("total_calls", 0)
    p_eff = max(0.0, 1.0 - max(0, calls - 4) * 0.20)

    if unanswerable:
        looked = any(
            c.get("name") in ("grep_paper", "read_lines", "find_passages", "read_table")
            for st in traj.get("steps", [])
            for c in st.get("calls", [])
        )
        abstained = bool(UNANSWERABLE_RE.search(ans))
        p_ans = 1.0 if (looked and abstained) else 0.0
        total = 0.90 * p_ans + 0.10 * p_eff
        return {
            "total": round(total, 4),
            "gate_ok": True,
            "parts": {"unanswerable": p_ans, "looked": float(looked), "efficiency": round(p_eff, 4)},
        }

    gold_norm = " ".join((gold_answer or "").lower().split())
    ans_norm = " ".join(ans.lower().split())
    if gold_norm and gold_norm in ans_norm:
        p_ans = 1.0
    else:
        f1 = token_f1(ans, gold_answer)
        p_ans = 1.0 if f1 >= 0.6 else f1

    p_ev = 0.0
    cites = LINE_CITE_RE.findall(ans)
    if evidence_lines and cites:
        ev_s, ev_e = evidence_lines
        for cs, ce in cites:
            s = int(cs)
            e = int(ce) if ce else s
            if not (e < ev_s or s > ev_e):
                p_ev = 1.0
                break
    elif cites:
        p_ev = 0.5

    quotes = QUOTE_RE.findall(ans)
    if quotes and paper_text:
        low_paper = " ".join(paper_text.lower().split())
        if all(" ".join(q.lower().split()) in low_paper for q in quotes):
            p_ev = min(1.0, p_ev + 0.5)
        else:
            p_ev = 0.0

    total = 0.70 * p_ans + 0.20 * p_ev + 0.10 * p_eff
    return {
        "total": round(total, 4),
        "gate_ok": True,
        "parts": {
            "answer": round(p_ans, 4),
            "evidence": round(p_ev, 4),
            "efficiency": round(p_eff, 4),
        },
    }
