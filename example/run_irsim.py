#!/usr/bin/env python3
"""Launcher for ir-sim examples under the gazebo_pro venv/ROS mixed environment.

Why this exists
---------------
The venv enables `include-system-site-packages` so ROS rclpy is visible, which
also pulls in the *system* matplotlib 3.6.3. Its `mpl_toolkits` ships a regular
`__init__.py` (calling `pkg_resources.declare_namespace`) and an `axes3d.py`
that does `from matplotlib.tri.triangulation import Triangulation` — a name
renamed away in the pip matplotlib 3.11 installed in the venv. Because the
system mpl_toolkits is a *regular* package, it shadows the pip (namespace)
mpl_toolkits, and `import irsim` (which does `from mpl_toolkits.mplot3d import
Axes3D`) blows up with `ModuleNotFoundError: No module named
'matplotlib.tri.triangulation'`.

Fix (non-invasive — does NOT touch venv package files): install a meta_path
finder that pins every `mpl_toolkits.*` import to the venv site-packages copy,
so the system 3.6.3 mpl_toolkits is never loaded. ROS PYTHONPATH is also
dropped (ir-sim examples are pure Python, no rclpy needed).

Usage (run from repo root):
    env -u PYTHONPATH venv/bin/python example/run_irsim.py -e dyna_obs -k diff
    env -u PYTHONPATH venv/bin/python example/run_irsim.py -e dyna_obs -k diff -a   # save gif
"""
import os
import sys
import importlib.util
import importlib.abc
import importlib.machinery
import runpy

# venv site-packages lives here regardless of cwd
_VENV_SP = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "venv", "lib", "python3.12", "site-packages",
)


class _VenvMplToolkitsFinder(importlib.abc.MetaPathFinder):
    """Resolve `mpl_toolkits` and its submodules from the venv, not the system."""

    def find_spec(self, name, path, target=None):
        if name != "mpl_toolkits" and not name.startswith("mpl_toolkits."):
            return None
        sub = name[len("mpl_toolkits"):].strip(".")
        base = os.path.join(_VENV_SP, "mpl_toolkits")
        loc = os.path.join(base, *sub.split(".")) if sub else base
        if not os.path.isdir(loc):
            mod = loc + ".py"
            if os.path.exists(mod):
                return importlib.util.spec_from_file_location(name, mod)
            return None
        init = os.path.join(loc, "__init__.py")
        if os.path.exists(init):
            return importlib.util.spec_from_file_location(
                name, init, submodule_search_locations=[loc]
            )
        # namespace package dir (no __init__.py) -> pin to venv loc
        spec = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
        spec.submodule_search_locations = [loc]
        return spec


def main():
    sys.meta_path.insert(0, _VenvMplToolkitsFinder())
    run_exp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_exp.py")
    runpy.run_path(run_exp, run_name="__main__")


if __name__ == "__main__":
    main()
