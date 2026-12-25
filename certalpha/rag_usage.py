"""Source-use rules attached to the corpus registry. Unknowns in a managed registry are metadata-only."""
import json
import os
import re
from pathlib import Path

LEVELS = {"metadata_only": 0, "local_index": 1, "model_excerpt": 2, "model_fulltext": 3}


def key(name):
    return os.path.normcase(os.path.normpath(str(name))).replace(chr(92), "/")


class Usage:
    def __init__(self, root):
        self.root = Path(root).resolve()
        path = self.root / "kb_corpus.json"
        registry = json.loads(path.read_bytes()) if path.exists() else {}
        if not isinstance(registry, dict):
            raise ValueError("Invalid corpus registry")
        self.managed = "usage" in registry
        self.rules = {}
        self.groups = {}
        if not self.managed:
            return
        cfg = registry["usage"]
        if not isinstance(cfg, dict) or cfg.get("schema") != "rag-usage/v1" or not isinstance(cfg.get("documents"), dict):
            raise ValueError("Invalid RAG document usage policy")
        for name, mode in cfg["documents"].items():
            if not name or Path(name).anchor or ".." in Path(name).parts or mode not in LEVELS:
                raise ValueError("Invalid RAG usage rule")
            name = key(name)
            if name in self.rules:
                raise ValueError("Repeated RAG usage rule")
            self.rules[name] = LEVELS[mode]
        state = self.root / "rag_library_state.json"
        if state.is_file():
            for row in json.loads(state.read_bytes())["originals"].values():
                group = {key(n) for n in row["files"]} | {key(row["doc"])}
                for n in group:
                    self.groups.setdefault(n,set()).update(group)

    def level(self, name):
        if not self.managed:
            return 3  # operators may opt legacy corpora into managed mode
        real = (self.root / name).resolve().relative_to(self.root)
        return self._resolved_level(name, real)

    def allows_resolved(self, name, real, purpose):
        """The registry walk has already checked this path against the corpus root."""
        level = self._resolved_level(name, real) if self.managed else 3
        return level >= LEVELS[purpose]

    def _resolved_level(self, name, real):
        names = {key(name), key(real)}
        for n in list(names):
            m = re.fullmatch(r"(?:papermine_original_|rag_pdfs/original_)([0-9a-f]{64})(?:\.md|\.pdf(?:\.pages\.json|\.method_spec\.json)?)", n)
            if m:
                base = "rag_pdfs/original_" + m[1] + ".pdf"
                names.update({"papermine_original_"+m[1]+".md", base, base+".pages.json",base+".method_spec.json"})
            names.update(self.groups.get(n, ()))
            if ".pdf." in n:
                names.add(n.split(".pdf.",1)[0]+".pdf")
        explicit = [self.rules[n] for n in names if n in self.rules]
        return min(explicit, default=0)

    def allows(self, name, purpose="local_index"):
        return self.level(name) >= LEVELS[purpose]
