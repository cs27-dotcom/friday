"""
FRIDAY Phase 2: Safe Code Sandbox + LATM (LLMs as Tool Makers)
===============================================================
Primary isolation: Docker container (full unrestricted execution).
Fallback: AST-verified RestrictedPython (limited, no Docker needed).

Security layers (Docker path):
  Layer 1: OS-level container (non-root user, CPU/RAM/PIDs limits)
  Layer 2: Ephemeral container (destroyed after execution)

Security layers (fallback path):
  Layer 1: AST NodeVisitor (blocks dangerous imports/calls before execution)
  Layer 2: RestrictedPython compile (restricts language features)
  Layer 3: Restricted globals (no eval/exec, builtins limited)
  Layer 4: Ephemeral execution (no persistent state between runs)
"""

import ast
import os
import json
import logging
import math
import statistics
import concurrent.futures
from datetime import datetime
from typing import Any
from langchain_core.tools import tool

logger = logging.getLogger("FRIDAY.SafeSandbox")

# ─── DANGEROUS PATTERNS (Block before execution) ──────────────────────────────

BLOCKED_MODULES = {
    'importlib', 'multiprocessing', 'signal',
    'pickle', 'marshal', '__builtin__', 'builtins', 'resource',
}

BLOCKED_CALLS = {
    'eval', 'exec', 'compile',
    'getattr', 'setattr', 'delattr', 'vars', 'dir',
    'globals', 'locals', 'breakpoint',
}

BLOCKED_DUNDERS = {
    '__class__', '__bases__', '__subclasses__',
    '__globals__', '__builtins__', '__import__',
    '__reduce__', '__reduce_ex__',
}


# ─── AST SAFETY CHECKER ───────────────────────────────────────────────────────

class _SecurityVisitor(ast.NodeVisitor):
    """Walks the AST tree and collects security violations."""

    def __init__(self):
        self.violations: list[str] = []

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            module_root = alias.name.split('.')[0]
            if module_root in BLOCKED_MODULES:
                self.violations.append(
                    f"Line {node.lineno}: Blocked import '{alias.name}'"
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        if node.module:
            module_root = node.module.split('.')[0]
            if module_root in BLOCKED_MODULES:
                self.violations.append(
                    f"Line {node.lineno}: Blocked 'from {node.module} import ...'"
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        if isinstance(node.func, ast.Name):
            if node.func.id in BLOCKED_CALLS:
                self.violations.append(
                    f"Line {node.lineno}: Blocked call '{node.func.id}()'"
                )
        elif isinstance(node.func, ast.Attribute):
            dangerous_attrs = {
                'system', 'popen', 'Popen', 'run', 'call',
                'check_output', 'getoutput', 'loads', 'load',
            }
            if node.func.attr in dangerous_attrs:
                self.violations.append(
                    f"Line {node.lineno}: Suspicious method '.{node.func.attr}()'"
                )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute):
        if node.attr in BLOCKED_DUNDERS:
            self.violations.append(
                f"Line {node.lineno}: Blocked dunder '{node.attr}'"
            )
        self.generic_visit(node)


def _ast_safety_check(code: str) -> dict:
    """
    Returns {'safe': True} or {'safe': False, 'violations': [...]}
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return {'safe': False, 'violations': [f"Syntax error: {e}"]}

    visitor = _SecurityVisitor()
    visitor.visit(tree)

    if visitor.violations:
        return {'safe': False, 'violations': visitor.violations}
    return {'safe': True, 'violations': []}


# ─── SAFE EXECUTION ENVIRONMENT ───────────────────────────────────────────────

def _build_safe_globals() -> dict:
    """
    Minimal safe global environment for sandboxed execution.
    Only whitelisted builtins and safe math libraries.
    """
    safe_builtins = {
        # Safe built-ins
        'print': print,
        'range': range, 'len': len, 'sum': sum,
        'min': min, 'max': max, 'abs': abs,
        'round': round, 'sorted': sorted, 'reversed': reversed,
        'enumerate': enumerate, 'zip': zip, 'map': map, 'filter': filter,
        'list': list, 'dict': dict, 'set': set, 'tuple': tuple,
        'int': int, 'float': float, 'str': str, 'bool': bool,
        'type': type, 'isinstance': isinstance, 'issubclass': issubclass,
        'repr': repr, 'format': format,
        'True': True, 'False': False, 'None': None,
        'open': open, 'bytes': bytes, 'bytearray': bytearray,
        # Safe exceptions
        'Exception': Exception, 'ValueError': ValueError,
        'TypeError': TypeError, 'KeyError': KeyError,
        'IndexError': IndexError, 'StopIteration': StopIteration,
        'ZeroDivisionError': ZeroDivisionError, 'AttributeError': AttributeError,
        'NameError': NameError, 'RuntimeError': RuntimeError,
    }

    # Safe __import__ — only whitelisted modules allowed
    _ALLOWED_IMPORTS = frozenset({
        'math', 'statistics', 'json', 're', 'datetime', 'time',
        'itertools', 'functools', 'collections', 'random', 'string',
        'decimal', 'fractions', 'cmath', 'numbers', 'operator',
        'bisect', 'heapq', 'array', 'enum', 'dataclasses',
        'os', 'base64', 'binascii', 'hashlib', 'textwrap',
    })

    def _safe_import(name, *args, **kwargs):
        if name in _ALLOWED_IMPORTS:
            return __builtins__['__import__'](name, *args, **kwargs) if isinstance(__builtins__, dict) \
                else __import__(name, *args, **kwargs)
        raise ImportError(f"Import '{name}' is not allowed in sandbox. Allowed: {sorted(_ALLOWED_IMPORTS)}")

    safe_builtins['__import__'] = _safe_import


    # RestrictedPython print collector — captures print() output
    try:
        from RestrictedPython.PrintCollector import PrintCollector
        _print_collector = PrintCollector
    except ImportError:
        _print_collector = None

    # Safe iter guard for for-loops
    def _safe_getiter_(ob):
        return iter(ob)

    def _safe_iter_unpack_(it, count, extra=0):
        result = list(it)
        if len(result) < count:
            raise ValueError(f"not enough values to unpack (expected {count})")
        return result

    def _safe_inplacevar(op, x, y, *a):
        import operator
        op_map = {
            '+=': operator.add,
            '-=': operator.sub,
            '*=': operator.mul,
            '/=': operator.truediv,
            '//=': operator.floordiv,
            '%=': operator.mod,
            '**=': operator.pow,
            '<<=': operator.lshift,
            '>>=': operator.rshift,
            '&=': operator.and_,
            '|=': operator.or_,
            '^=': operator.xor,
        }
        if op in op_map:
            return op_map[op](x, y)
        return x

    env = {
        '__builtins__': safe_builtins,
        # Safe libraries (pre-imported)
        'math': math,
        'statistics': statistics,
        # RestrictedPython required guards
        '_getattr_':              getattr,
        '_getitem_':              lambda obj, key, *a: obj[key],
        '_write_':                lambda x, *a: x,
        '_inplacevar_':           _safe_inplacevar,
        '_getiter_':              _safe_getiter_,
        '_iter_unpack_sequence_': _safe_iter_unpack_,
        # Tuple unpacking: a, b = b, a+b
        '_unpack_sequence_':      lambda it, *a: list(it),
        # Function apply guard
        '_apply_':                lambda f, a=(), kw=None: f(*a, **(kw or {})),
    }

    # Add print collector so print() works in RestrictedPython
    if _print_collector:
        env['_print_'] = _print_collector

    return env



# ─── SANDBOXED EXECUTION HELPER (with timeout support) ────────────────────────

def _exec_sandboxed(byte_code, safe_globals, rp_available: bool) -> str:
    """Run byte_code in sandbox, collect output. Called from thread pool."""
    import io, contextlib

    local_vars: dict[str, Any] = {}

    stdout_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf):
        exec(byte_code, safe_globals, local_vars)

    print_output = ""
    if rp_available and '_print' in local_vars:
        try:
            pc_instance = local_vars['_print']
            if hasattr(pc_instance, 'txt') and pc_instance.txt:
                print_output = ''.join(str(x) for x in pc_instance.txt).strip()
        except Exception:
            pass

    stdout_output = stdout_buf.getvalue().strip()
    result_var = str(local_vars['result']) if 'result' in local_vars else ""

    if print_output:
        return print_output
    elif stdout_output:
        return stdout_output
    elif result_var:
        return result_var
    else:
        output_vars = {k: v for k, v in local_vars.items() if not k.startswith('_')}
        return str(output_vars) if output_vars else "✅ Code executed (no output)"


# ─── TOOL 1: SAFE CODE EXECUTOR ───────────────────────────────────────────────

@tool
def execute_safe_code(python_code: str, pip_packages: str = "",
                       timeout: int = 30, network: bool = False) -> str:
    """
    Safely executes Python code in an isolated Docker container.
    NO restrictions — full Python, any import, any library.
    Falls back to RestrictedPython if Docker is unavailable.
    
    Parameters:
    - python_code: The Python code to execute
    - pip_packages: Comma-separated packages to pip install first (e.g. "numpy, pandas")
    - timeout: Max execution time in seconds (default 30)
    - network: Whether to allow network access (default False)
    
    Examples:
      execute_safe_code("import os; print(os.listdir('.'))")
      execute_safe_code("import numpy; print(numpy.__version__)", pip_packages="numpy")
    """
    if not python_code or not python_code.strip():
        return "❌ No code provided."

    # ── Primary: Docker sandbox (fully unrestricted) ────────────────────
    try:
        from action.sandbox.docker_sandbox import sandbox_execute_python, sandbox_install_and_run
        packages = [p.strip() for p in pip_packages.split(",") if p.strip()] if pip_packages else None
        if packages:
            return sandbox_install_and_run(packages, python_code,
                                           timeout=timeout, network=network)
        return sandbox_execute_python(python_code, timeout=timeout, network=network)
    except Exception as e:
        logger.warning(f"Docker sandbox unavailable ({e}), falling back to RestrictedPython")

    # ── Fallback: RestrictedPython (limited but no Docker needed) ───────
    try:
        safety = _ast_safety_check(python_code)
        if not safety['safe']:
            violations_str = "\n   ".join(safety['violations'])
            logger.warning(f"SANDBOX: Code BLOCKED — {violations_str}")
            return (
                f"[BLOCKED] Unsafe code detected (AST Check):\n"
                f"   {violations_str}\n"
                f"   Remove dangerous imports/calls and try again."
            )

        safe_globals = _build_safe_globals()
        try:
            from RestrictedPython import compile_restricted
            byte_code = compile_restricted(python_code, '<friday_sandbox>', 'exec')
        except ImportError:
            byte_code = compile(python_code, '<friday_sandbox>', 'exec')
        except SyntaxError as e:
            return f"❌ Code syntax error: {e}"

        try:
            import sympy
            safe_globals['sympy'] = sympy
        except ImportError:
            pass

        _rp_available = False
        try:
            from RestrictedPython.PrintCollector import PrintCollector
            safe_globals['_print_'] = PrintCollector
            _rp_available = True
        except Exception:
            pass

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(_exec_sandboxed, byte_code, safe_globals, _rp_available)
                output = future.result(timeout=min(timeout, 10))
        except concurrent.futures.TimeoutError:
            return "[TIMEOUT] Code execution timed out."

        return f"[SANDBOX OUTPUT]\n{output}"
    except Exception as e:
        return f"[ERROR] {type(e).__name__}: {e}"


# ─── TOOL 2: LATM — SAVE LEARNED TOOL ────────────────────────────────────────

@tool
def save_learned_tool(tool_name: str, python_code: str, description: str) -> str:
    """
    LATM (LLMs as Tool Makers): Saves a new Python tool that FRIDAY created.
    The tool is safety-checked, then permanently cached for future reuse.
    
    Requirements:
    - tool_name: snake_case name (e.g., "calculate_bmi")
    - python_code: Complete Python function with @tool decorator
    - description: What this tool does and when to use it
    
    After saving, FRIDAY can use this tool in future conversations without
    rewriting the code — LATM functional caching pattern.
    """
    # Safety check first
    safety = _ast_safety_check(python_code)
    if not safety['safe']:
        violations_str = "\n".join(safety['violations'])
        return (
            f"🚫 Cannot save unsafe tool '{tool_name}':\n"
            f"{violations_str}"
        )

    # Validate tool_name
    if not tool_name.replace('_', '').isalnum():
        return "❌ tool_name must be snake_case alphanumeric (e.g., 'calculate_bmi')"

    # Save to disk
    tools_dir = "action/skills/dynamic"
    os.makedirs(tools_dir, exist_ok=True)
    file_path = os.path.join(tools_dir, f"{tool_name}.py")

    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(f'"""\nFRIDAY Auto-Generated Tool: {tool_name}\n'
                    f'Description: {description}\n'
                    f'Created: {datetime.now().isoformat()}\n"""\n\n')
            f.write(python_code)

        # Also save metadata
        meta_path = os.path.join(tools_dir, f"{tool_name}_meta.json")
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump({
                'name': tool_name,
                'description': description,
                'created': datetime.now().isoformat(),
                'safe': True,
            }, f, indent=2)

        logger.info(f"✅ LATM: Tool '{tool_name}' saved to {file_path}")
        return (
            f"✅ TOOL SAVED: '{tool_name}'\n"
            f"   Path: {file_path}\n"
            f"   FRIDAY will reuse this tool in future without rewriting it.\n"
            f"   [LATM Functional Cache — skill permanently learned]"
        )
    except Exception as e:
        return f"❌ Failed to save tool: {e}"


# ─── TOOL 3: LIST LEARNED TOOLS ───────────────────────────────────────────────

@tool
def list_learned_tools() -> str:
    """
    Shows all tools that FRIDAY has autonomously created and saved.
    These are permanent skills learned through the LATM process.
    """
    tools_dir = "action/skills/dynamic"
    if not os.path.exists(tools_dir):
        return "📭 No learned tools yet. FRIDAY hasn't created any custom tools."

    tool_files = [f for f in os.listdir(tools_dir)
                  if f.endswith('.py') and not f.startswith('__')]

    if not tool_files:
        return "📭 No learned tools yet."

    tool_list = []
    for f in tool_files:
        name = f.replace('.py', '')
        meta_file = os.path.join(tools_dir, f"{name}_meta.json")
        if os.path.exists(meta_file):
            with open(meta_file, 'r') as mf:
                meta = json.load(mf)
            tool_list.append(f"  🔧 {name}: {meta.get('description', 'N/A')[:60]}")
        else:
            tool_list.append(f"  🔧 {name}")

    return (
        f"🧰 FRIDAY's Learned Tools ({len(tool_list)} total):\n"
        + "\n".join(tool_list)
        + "\n   [LATM Cache — reused without rewriting]"
    )
