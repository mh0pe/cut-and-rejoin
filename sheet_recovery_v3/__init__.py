"""Sheet recovery v3 algorithms (flattening, layer separation, wrapping detection).

Generic public algorithms only: no scroll coordinate lists, Drive IDs, or private
paths are bundled here. Callers supply geometry directories and scan mappings.
"""
from . import flat, layers, wrapping

__all__ = ["flat", "layers", "wrapping"]
