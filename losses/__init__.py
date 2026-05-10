"""Top-level package for `losses` utilities.

This module auto-imports loss factory functions from submodules and
exports them at package level. It exposes any function named
`make_*_loss` found in submodules (e.g. `make_ctsm_loss`).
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


# Import submodules and expose any `make_*_loss` factories at package level
for fullname in _discover_submodules(__name__):
	try:
		mod = import_module(fullname)
	except Exception:
		# ignore modules that fail to import here
		continue

	for attr in dir(mod):
		if attr.startswith("make_") and attr.endswith("_loss"):
			globals()[attr] = getattr(mod, attr)
			__all__.append(attr)

def list_losses():
    """List all registered loss factory functions."""
    return __all__