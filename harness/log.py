import json
import os


class TrajectoryLogger:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def log(self, record):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_trajectories(path):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def rescore_file(path, score_fn, out_path=None):
    rows = load_trajectories(path)
    scored = []
    for r in rows:
        res = score_fn(r)
        r = dict(r)
        r["score"] = res
        scored.append(r)
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for r in scored:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    totals = [r["score"]["total"] for r in scored]
    mean = sum(totals) / len(totals) if totals else 0.0
    return {"n": len(scored), "mean_score": round(mean, 4), "records": scored}
