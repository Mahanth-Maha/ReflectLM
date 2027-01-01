import json
import os
import time
from datetime import datetime, timezone


class RunLogger:
    def __init__(self, category, tag, log_root="logs"):
        self.category = category
        self.tag = tag
        self.log_root = log_root
        self.started_at = time.time()
        self.started_utc = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        cat_dir = os.path.join(log_root, category)
        os.makedirs(cat_dir, exist_ok=True)
        safe_tag = "".join(c if c.isalnum() or c in "-_." else "_" for c in tag)
        self.log_path = os.path.join(cat_dir, f"{safe_tag}_{self.started_utc}.log")
        self.index_path = os.path.join(log_root, "runs.jsonl")
        self._fp = open(self.log_path, "a", encoding="utf-8")

    def info(self, msg):
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        self._fp.write(line + "\n")
        self._fp.flush()

    def finish(self, status="ok", metrics=None, extra=None):
        duration = round(time.time() - self.started_at, 2)
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "category": self.category,
            "tag": self.tag,
            "status": status,
            "duration_s": duration,
            "log_path": self.log_path,
            "metrics": metrics or {},
            "extra": extra or {},
        }
        with open(self.index_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.info(f"finished status={status} duration_s={duration}")
        self._fp.close()
        return record
