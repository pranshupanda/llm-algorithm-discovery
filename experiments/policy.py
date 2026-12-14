"""Static Python submission checks from the research controller."""
import ast
import re


def check_python_only(tree):
    """Screen direct native-code and process APIs before spending evaluation time."""
    blocked = {
        "ctypes", "_ctypes", "ctypeslib", "cffi", "_cffi_backend", "subprocess",
        "numba", "cython", "Cython", "pyximport", "triton", "cpp_extension",
        "f2py", "CDLL", "PyDLL", "LoadLibrary", "load_library", "load_inline",
    }
    forbidden = {"os.system", "os.popen", "os.posix_spawn", "os.posix_spawnp",
                 "torch.compile", "torch.compiler.compile", "torch.jit", "importlib.import_module"}
    aliases = {}

    def check(name):
        if blocked.intersection(name.split(".")) or name in forbidden:
            raise ValueError(f"Python-only submission disallows {name}")

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            prefix = f"{node.module}." if isinstance(node, ast.ImportFrom) else ""
            for item in node.names:
                name = prefix + item.name
                check(name)
                if item.asname or prefix:
                    aliases[item.asname or item.name] = name
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in {
                "__import__", "exec", "eval", "compile"}:
            raise ValueError("Python-only submission requires static imports and source")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if re.search(r"(?m)^\s*#\s*include\s*[<\"]", node.value):
                raise ValueError("Python-only submission contains embedded native source")
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            check(node.attr)
            if isinstance(node.value, ast.Name):
                root = aliases.get(node.value.id, node.value.id)
                check(f"{root}.{node.attr}")


def check_source(source):
    if len(source.encode()) > 1024 * 1024:
        raise ValueError("Source exceeds 1 MiB")
    check_python_only(ast.parse(source, filename="submission.py"))
