"""Lazy handles for heavy SciPy submodules (``scipy.optimize``, ``scipy.integrate``).

``from stochpylib._lazy import optimize`` costs nothing; the real module loads on the first
attribute access, so importing a subpackage no longer pays for solvers it never calls.
"""

import importlib


class LazyModule:
    def __init__(self, name):
        self.__dict__["_name"] = name
        self.__dict__["_module"] = None

    def _load(self):
        module = self.__dict__["_module"]
        if module is None:
            module = importlib.import_module(self.__dict__["_name"])
            self.__dict__["_module"] = module
        return module

    def __getattr__(self, attr):
        return getattr(self._load(), attr)

    def __dir__(self):
        return dir(self._load())

    def __repr__(self):
        return f"<lazy module {self.__dict__['_name']!r}>"


optimize = LazyModule("scipy.optimize")
integrate = LazyModule("scipy.integrate")
