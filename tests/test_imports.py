import ast
import pathlib
import unittest

import mesa_geo

PACKAGE_DIR = pathlib.Path(mesa_geo.__file__).parent


def _imported_modules(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


class TestImports(unittest.TestCase):
    def test_no_mesa_space_imports(self):
        # mesa.space was removed in Mesa 4, so mesa-geo must not import it.
        # On Mesa 3, `import mesa` loads mesa.space itself, so checking
        # sys.modules would not catch this; inspect the source instead.
        offenders = [
            str(path.relative_to(PACKAGE_DIR))
            for path in sorted(PACKAGE_DIR.rglob("*.py"))
            if any(
                module == "mesa.space" or module.startswith("mesa.space.")
                for module in _imported_modules(path)
            )
        ]
        self.assertEqual(offenders, [])
