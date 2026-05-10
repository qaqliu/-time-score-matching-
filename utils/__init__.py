"""Utilities package.

This package auto-imports submodules and re-exports their public symbols.
Submodules should either define `__all__` or their non-underscore names
will be exported.
"""

from importlib import import_module
import pkgutil

__all__ = []
__version__ = "0.0.0"


def _discover_submodules(package_name=__name__):
	pkg = import_module(package_name)
	if not hasattr(pkg, "__path__"):
		return
	for finder, name, ispkg in pkgutil.iter_modules(pkg.__path__):
		yield f"{package_name}.{name}"


# Import submodules and export public symbols
for fullname in _discover_submodules(__name__):
	try:
		mod = import_module(fullname)
	except Exception:
		# ignore modules that fail to import here
		continue

	names = getattr(mod, "__all__", [n for n in dir(mod) if not n.startswith("_")])
	for name in names:
		# skip modules
		try:
			obj = getattr(mod, name)
		except AttributeError:
			continue
		globals()[name] = obj
		if name not in __all__:
			__all__.append(name)
