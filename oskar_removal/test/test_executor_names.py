import ast
from pathlib import Path

SOURCE = Path(__file__).parents[1] / "oskar_removal" / "removal_executor_node.py"


def test_no_method_is_shadowed_by_an_attribute():
    tree = ast.parse(SOURCE.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                and n.name == "RemovalExecutorNode")
    methods = {f.name for f in node.body if isinstance(f, ast.FunctionDef)}
    attributes = {t.attr for n in ast.walk(node) if isinstance(n, ast.Assign)
                  for t in n.targets if isinstance(t, ast.Attribute)
                  and isinstance(t.value, ast.Name) and t.value.id == "self"}
    assert not methods & attributes
