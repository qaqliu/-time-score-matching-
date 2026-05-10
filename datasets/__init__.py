"""Top-level package for local `datasets` library.

This file provides a registry system for easy component management.
Use @register decorator to register dataset classes.
"""

import sys
from importlib import import_module
import pkgutil

__all__ = ["register", "get_dataset", "list_datasets"]
__version__ = "0.0.0"

# Global registry
_REGISTRY = {}


def register(name=None):
	"""Decorator to register a dataset class.
	
	Usage:
		@register
		class MyDataset:
			...
		
		@register("custom_name")
		class MyDataset:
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


def get_dataset(name):
	"""Get a registered dataset class by name.
	
	Args:
		name: Dataset class name
		
	Returns:
		The registered dataset class
		
	Raises:
		KeyError: If name not found in registry
	"""
	if name not in _REGISTRY:
		raise KeyError(f"'{name}' not found. Available: {list_datasets()}")
	return _REGISTRY[name]


def list_datasets():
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
