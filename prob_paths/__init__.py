"""Top-level package for local `prob_paths` library.

This file provides a registry system for easy component management.
Use @register decorator to register classes.
"""

import sys
from importlib import import_module
import pkgutil

__all__ = ["register", "get_path", "list_paths"]
__version__ = "0.0.0"

# Global registry
_REGISTRY = {}


def register(name=None):
	"""Decorator to register a class.
	
	Usage:
		@register
		class MyClass:
			...
		
		@register("custom_name")
		class MyClass:
			...
	"""
	def decorator(cls):
		reg_name = name if name is not None else cls.__name__
		_REGISTRY[reg_name] = cls
		return cls
	
	# Support both @register and @register("name")
	if callable(name):
		# Called as @register without parentheses
		cls = name
		reg_name = cls.__name__
		_REGISTRY[reg_name] = cls
		return cls
	else:
		# Called as @register("name") with parentheses
		return decorator


def get_path(name):
	"""Get a registered class by name.
	
	Args:
		name: Class name
		
	Returns:
		The registered class
		
	Raises:
		KeyError: If name not found in registry
	"""
	if name not in _REGISTRY:
		raise KeyError(f"'{name}' not found. Available: {list_paths()}")
	return _REGISTRY[name]


def list_paths():
	"""List all registered names."""
	return list(_REGISTRY.keys())


# Auto-import submodules to trigger @register decorators
def _discover_submodules(package_name=__name__):
	pkg = import_module(package_name)
	if not hasattr(pkg, "__path__"):
		return
	for finder, name, ispkg in pkgutil.iter_modules(pkg.__path__):
		yield f"{package_name}.{name}"

for fullname in _discover_submodules(__name__):
	try:
		import_module(fullname)
	except Exception:
		# ignore submodules that fail to import here
		continue
