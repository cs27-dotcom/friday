"""
Codebase Index — FRIDAY 2030 Layer 3
======================================
AST-based symbol graph + semantic search over FRIDAY's own codebase.
FRIDAY natural language me pooch sakta hai: "voice engine kahan hai?"
"""
import ast
import os
import json
import logging
import time

logger = logging.getLogger("FRIDAY.CodeIndex")

_INDEX_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "code_index.json")

_SCAN_IGNORE_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "env", "node_modules",
    ".idea", ".vscode", ".next", "dist", "build",
    ".mypy_cache", ".pytest_cache", ".ruff_cache",
    "chroma_db", "qdrant_db", "vector_store", "vectorstore", ".chromadb", ".qdrant",
    "traces", "exports", "charts", "screenshots",
    "web_sessions", "session_data",
    "backups", "rsi_backups", "rsi_code_backups",
    "vendor", "packages", "site-packages",
    "Lib", "Scripts",
}


class CodeIndex:
    """
    Builds and searches FRIDAY's codebase using AST analysis.
    Tracks: classes, functions, imports, docstrings, call chains.
    """

    def __init__(self):
        self._symbols: dict[str, list[dict]] = {}       # "function_name" → [locations]
        self._modules: dict[str, dict] = {}              # "path" → {classes, funcs, imports}
        self._call_graph: dict[str, list[str]] = {}      # "caller" → [callees]
        self._import_graph: dict[str, list[str]] = {}    # "module" → [imported_modules]
        self._built = False
        self._root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    # ── Index Building ────────────────────────────────────────

    def build(self) -> int:
        """Walk repo, parse AST, build symbol index. Returns file count."""
        start = time.time()
        count = 0
        for dirpath, dirnames, filenames in os.walk(self._root):
            base = os.path.basename(dirpath)
            if base in _SCAN_IGNORE_DIRS or base.startswith("."):
                dirnames.clear()
                continue
            for f in filenames:
                if f.endswith(".py"):
                    fpath = os.path.join(dirpath, f)
                    if self._index_file(fpath):
                        count += 1

        dur = time.time() - start
        self._built = True
        logger.info("CodeIndex: %d files indexed in %.1fs (%d symbols, %d call edges)",
                     count, dur, len(self._symbols), len(self._call_graph))
        return count

    def _index_file(self, fpath: str) -> bool:
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                source = f.read()
        except Exception:
            return False

        try:
            tree = ast.parse(source, filename=fpath)
        except SyntaxError:
            return False

        rel_path = os.path.relpath(fpath, self._root).replace("\\", "/")
        mod_info = {"classes": [], "functions": [], "imports": [], "docstring": ""}
        if ast.get_docstring(tree):
            mod_info["docstring"] = ast.get_docstring(tree)[:200]

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                cls_info = {
                    "name": node.name, "path": rel_path,
                    "line": node.lineno, "methods": [],
                    "docstring": ast.get_docstring(node) or "",
                }
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        cls_info["methods"].append(item.name)
                        self._add_symbol(item.name, rel_path, item.lineno, "method", node.name)
                        self._extract_calls(item, rel_path)
                mod_info["classes"].append(cls_info)
                self._add_symbol(node.name, rel_path, node.lineno, "class")

            elif isinstance(node, ast.FunctionDef):
                fn_info = {
                    "name": node.name, "path": rel_path,
                    "line": node.lineno,
                    "docstring": ast.get_docstring(node) or "",
                }
                mod_info["functions"].append(fn_info)
                self._add_symbol(node.name, rel_path, node.lineno, "function")
                self._extract_calls(node, rel_path)

            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        mod_info["imports"].append(alias.name)
                else:
                    module = node.module or ""
                    for alias in node.names:
                        full = f"{module}.{alias.name}" if module else alias.name
                        mod_info["imports"].append(full)

        self._modules[rel_path] = mod_info
        return True

    def _add_symbol(self, name: str, path: str, line: int, kind: str, parent: str = ""):
        entry = {"path": path, "line": line, "kind": kind}
        if parent:
            entry["parent"] = parent
        self._symbols.setdefault(name, []).append(entry)

    def _extract_calls(self, func_node: ast.FunctionDef, mod_path: str):
        caller = f"{mod_path}:{func_node.name}"
        for node in ast.walk(func_node):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                callee = node.func.attr
                self._call_graph.setdefault(caller, []).append(callee)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                callee = node.func.id
                self._call_graph.setdefault(caller, []).append(callee)

    # ── Search ────────────────────────────────────────────────

    @staticmethod
    def _normalize(text: str) -> str:
        """Normalize spaces/underscores/camelCase for fuzzy matching."""
        t = text.lower().strip()
        t = t.replace("_", "").replace("-", "").replace(" ", "")
        return t

    def search(self, query: str, max_results: int = 10) -> list[dict]:
        """
        Search codebase by symbol name, file name, module name, or docstring keyword.
        Returns sorted results with path, line, kind, snippet.
        """
        if not self._built:
            self.build()

        query_lower = query.lower()
        query_norm = self._normalize(query)
        results = []

        # 1. Symbol name match (exact + normalized substring)
        for sym_name, locations in self._symbols.items():
            sym_norm = self._normalize(sym_name)
            if query_lower in sym_name.lower() or (len(query_norm) >= 3 and query_norm in sym_norm):
                for loc in locations[:3]:
                    snippet = self._read_snippet(loc["path"], loc["line"])
                    results.append({
                        "type": "symbol",
                        "name": sym_name,
                        "path": loc["path"],
                        "line": loc["line"],
                        "kind": loc.get("kind", "?"),
                        "parent": loc.get("parent", ""),
                        "snippet": snippet,
                        "score": 1.0 if query_lower == sym_name.lower() else 0.8,
                    })

        # 2. File/module path match
        for mod_path in self._modules:
            mod_norm = self._normalize(mod_path)
            if query_lower in mod_path.lower() or (len(query_norm) >= 3 and query_norm in mod_norm):
                mod = self._modules[mod_path]
                snippet = mod.get("docstring", "") or ", ".join(
                    mod.get("functions", [])[:3] + mod.get("classes", [])[:3]
                )
                results.append({
                    "type": "module",
                    "name": mod_path,
                    "path": mod_path,
                    "line": 1,
                    "kind": "module",
                    "parent": "",
                    "snippet": snippet[:200],
                    "score": 0.7,
                })

        # 3. Docstring keyword match
        for mod_path, mod in self._modules.items():
            if mod.get("docstring") and query_lower in mod["docstring"].lower():
                results.append({
                    "type": "module_doc",
                    "name": mod_path,
                    "path": mod_path,
                    "line": 1,
                    "kind": "module",
                    "parent": "",
                    "snippet": mod["docstring"][:200],
                    "score": 0.5,
                })
            for cls in mod.get("classes", []):
                if query_lower in cls.get("docstring", "").lower():
                    results.append({
                        "type": "class_doc",
                        "name": cls["name"],
                        "path": cls["path"],
                        "line": cls["line"],
                        "kind": "class",
                        "parent": "",
                        "snippet": cls.get("docstring", "")[:200],
                        "score": 0.5,
                    })
            for fn in mod.get("functions", []):
                if query_lower in fn.get("docstring", "").lower():
                    results.append({
                        "type": "function_doc",
                        "name": fn["name"],
                        "path": fn["path"],
                        "line": fn["line"],
                        "kind": "function",
                        "parent": "",
                        "snippet": fn.get("docstring", "")[:200],
                        "score": 0.5,
                    })

        # Deduplicate by (path, line)
        seen = set()
        unique = []
        for r in sorted(results, key=lambda x: -x["score"]):
            key = (r["path"], r["line"], r.get("name", ""))
            if key not in seen:
                seen.add(key)
                unique.append(r)

        return unique[:max_results]

    def search_formatted(self, query: str, max_results: int = 10) -> str:
        """Search and return human-readable text."""
        results = self.search(query, max_results)
        if not results:
            return f"No results found for: '{query}'"

        lines = [f"Codebase search results for '{query}':\n"]
        for r in results:
            kind = r.get("kind", "?").upper()
            parent = f" in {r['parent']}" if r.get("parent") else ""
            lines.append(f"  [{kind}] {r['name']}{parent}")
            lines.append(f"         {r['path']}:{r['line']}")
            if r.get("snippet"):
                lines.append(f"         {r['snippet'][:100]}")
            lines.append("")
        return "\n".join(lines)

    def get_call_path(self, function_name: str) -> str:
        """Find call chains for a function."""
        if not self._built:
            self.build()

        callers = [k for k, v in self._call_graph.items()
                   if function_name in v]
        callees = self._call_graph.get(function_name, [])

        lines = [f"Call paths for '{function_name}':"]
        if callers:
            lines.append("  Called by:")
            for c in callers[:5]:
                lines.append(f"    {c}")
        if callees:
            lines.append("  Calls:")
            for c in callees[:10]:
                lines.append(f"    {c}")
        if not callers and not callees:
            lines.append("  (no call graph data)")
        return "\n".join(lines)

    def find_implementation(self, name: str) -> str:
        """Locate a class or function across the codebase."""
        results = self.search(name, max_results=5)
        if not results:
            # Try harder: partial match across call graph
            for caller in self._call_graph:
                if name.lower() in caller.lower():
                    parts = caller.split(":")
                    results.append({
                        "type": "caller", "name": caller,
                        "path": parts[0] if len(parts) > 0 else "?",
                        "line": 1, "kind": "function",
                        "parent": "", "snippet": "",
                        "score": 0.3,
                    })
        if not results:
            return f"'{name}' not found anywhere in codebase."

        lines = [f"Implementation of '{name}':"]
        for r in results:
            snippet = self._read_snippet(r["path"], r["line"], lines=5)
            lines.append(f"\n  {r['path']}:{r['line']}")
            if snippet:
                lines.append(f"  {snippet}")
        return "\n".join(lines)

    # ── Persistence ───────────────────────────────────────────

    def save(self):
        data = {
            "built": self._built,
            "symbols": self._symbols,
            "call_graph": {k: v for k, v in self._call_graph.items()},
        }
        os.makedirs(os.path.dirname(_INDEX_PATH), exist_ok=True)
        with open(_INDEX_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        logger.debug("CodeIndex saved (%d symbols)", len(self._symbols))

    def load(self) -> bool:
        if not os.path.exists(_INDEX_PATH):
            return False
        try:
            with open(_INDEX_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._symbols = data.get("symbols", {})
            self._call_graph = data.get("call_graph", {})
            self._built = data.get("built", False)
            logger.debug("CodeIndex loaded (%d symbols)", len(self._symbols))
            return True
        except Exception as e:
            logger.warning("CodeIndex load failed: %s", e)
            return False

    def _read_snippet(self, path: str, line: int, lines: int = 3) -> str:
        full_path = os.path.join(self._root, path)
        try:
            with open(full_path, "r", encoding="utf-8") as f:
                all_lines = f.readlines()
            start = max(0, line - 2)
            end = min(len(all_lines), line + lines - 1)
            snippet = "".join(all_lines[start:end]).strip()
            return snippet[:300]
        except Exception:
            return ""

    def stats(self) -> str:
        if not self._built:
            self.build()
        return (
            f"CodeIndex: {len(self._symbols)} symbols, "
            f"{len(self._modules)} modules, "
            f"{len(self._call_graph)} call edges"
        )


# Module-level singleton
_index = CodeIndex()


def get_index() -> CodeIndex:
    return _index


# ── Tools for FRIDAY ─────────────────────────────────────────

def search_codebase(query: str) -> str:
    """Search FRIDAY's own codebase by symbol name, file path, or keyword.
    Finds classes, functions, modules, and their locations.
    Example: search_codebase('voice engine') or search_codebase('TTS call path')"""
    try:
        idx = get_index()
        if not idx._built:
            idx.load() or idx.build()
        return idx.search_formatted(query)
    except Exception as e:
        return f"Code search error: {e}"


def find_code_implementation(name: str) -> str:
    """Locate where a class or function is implemented in FRIDAY's codebase.
    Shows file path, line number, and surrounding code.
    Example: find_code_implementation('VoiceEngine') or find_code_implementation('speak_text')"""
    try:
        idx = get_index()
        if not idx._built:
            idx.load() or idx.build()
        return idx.find_implementation(name)
    except Exception as e:
        return f"Implementation lookup error: {e}"


def get_call_path(function_name: str) -> str:
    """Show who calls a function and what it calls.
    Returns the call chain for a given function name.
    Example: get_call_path('process_user_intent')"""
    try:
        idx = get_index()
        if not idx._built:
            idx.load() or idx.build()
        return idx.get_call_path(function_name)
    except Exception as e:
        return f"Call path error: {e}"