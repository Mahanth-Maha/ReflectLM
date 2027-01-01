import os


class NoteWorkspace:
    def __init__(self, root_dir, max_bytes=200000):
        self.root_dir = os.path.abspath(root_dir)
        self.notes_dir = os.path.join(self.root_dir, "notes")
        os.makedirs(self.notes_dir, exist_ok=True)
        self.max_bytes = max_bytes

    def _safe_path(self, path):
        if not path or not isinstance(path, str):
            raise ValueError("path must be a non-empty string")
        norm = path.replace("\\", "/").lstrip("/")
        if norm.startswith("notes/"):
            rel = norm[len("notes/"):]
        else:
            rel = norm
        if ".." in rel.split("/"):
            raise ValueError("path traversal is not allowed")
        if not rel.endswith(".md"):
            raise ValueError("only .md files are allowed under notes/")
        full = os.path.abspath(os.path.join(self.notes_dir, rel))
        if not (full == self.notes_dir or full.startswith(self.notes_dir + os.sep)):
            raise ValueError("path escapes notes/ directory")
        return full, "notes/" + rel

    def write_note(self, path, content):
        full, rel = self._safe_path(path)
        data = (content or "").encode("utf-8")
        if len(data) > self.max_bytes:
            raise ValueError(f"note exceeds size cap of {self.max_bytes} bytes")
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as f:
            f.write(data)
        lines = len((content or "").splitlines())
        return {"ok": True, "path": rel, "bytes": len(data), "lines": lines}

    def read_note(self, path, start=1, end=200):
        full, rel = self._safe_path(path)
        if not os.path.exists(full):
            raise FileNotFoundError(f"note not found: {rel}")
        with open(full, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
        total = len(lines)
        s = max(1, int(start))
        e = min(total, int(end))
        if s > total:
            raise ValueError(f"start {s} is beyond end of note ({total} lines)")
        numbered = [f"L{i}: {lines[i - 1]}" for i in range(s, e + 1)]
        return {
            "path": rel,
            "start": s,
            "end": e,
            "total_lines": total,
            "has_more": e < total,
            "content": "\n".join(numbered),
        }

    def edit_note(self, path, old_text, new_text):
        full, rel = self._safe_path(path)
        if not os.path.exists(full):
            raise FileNotFoundError(f"note not found: {rel}")
        with open(full, "r", encoding="utf-8") as f:
            text = f.read()
        if not old_text or old_text not in text:
            raise ValueError("old_text not found in note")
        count = text.count(old_text)
        if count > 1:
            raise ValueError(f"old_text matched {count} times; provide more surrounding context")
        updated = text.replace(old_text, new_text, 1)
        if len(updated.encode("utf-8")) > self.max_bytes:
            raise ValueError(f"edited note exceeds size cap of {self.max_bytes} bytes")
        with open(full, "w", encoding="utf-8") as f:
            f.write(updated)
        return {"ok": True, "path": rel, "bytes": len(updated.encode("utf-8"))}

    def list_notes(self):
        out = []
        for root, _, files in os.walk(self.notes_dir):
            for fn in sorted(files):
                if fn.endswith(".md"):
                    full = os.path.join(root, fn)
                    rel = os.path.relpath(full, self.root_dir).replace("\\", "/")
                    out.append(rel)
        return out
