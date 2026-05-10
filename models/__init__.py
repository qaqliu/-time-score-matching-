
"""Top-level package for local `models` library.

This file provides a model registry system for easy model management.
Use @model_register decorator to register model classes.
"""

from importlib import import_module
import sys

__all__ = ["register", "get_model", "list_models"]
__version__ = "0.0.0"

# Global model registry
_MODEL_REGISTRY = {}


def register(name=None):
	"""Decorator to register a model class.
	
	Usage:
		@model_register
		class MyModel(nn.Module):
			...
		
		@model_register("custom_name")
		class MyModel(nn.Module):
			...
	"""
	def decorator(cls):
		model_name = name if name is not None else cls.__name__
		_MODEL_REGISTRY[model_name] = cls
		return cls
	
	# Support both @model_register and @model_register("name")
	if callable(name):
		# Called as @model_register without parentheses
		cls = name
		model_name = cls.__name__
		_MODEL_REGISTRY[model_name] = cls
		return cls
	else:
		# Called as @model_register("name") with parentheses
		return decorator


def get_model(name):
	"""Get a registered model class by name.
	
	Args:
		name: Model class name
		
	Returns:
		The registered model class
		
	Raises:
		KeyError: If model name not found in registry
	"""
	if name not in _MODEL_REGISTRY:
		raise KeyError(f"Model '{name}' not found. Available models: {list_models()}")
	return _MODEL_REGISTRY[name]


def list_models():
	"""List all registered model names."""
	return list(_MODEL_REGISTRY.keys())


# Auto-import submodules to trigger @model_register decorators
from . import toy_models
