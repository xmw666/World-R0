"""Minimal attribute-dict for YAML configs."""

from __future__ import annotations

from typing import Any, Mapping


class AttrDict(dict):
    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def get(self, key, default=None):
        return dict.get(self, key, default)


def to_attr(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return AttrDict({k: to_attr(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [to_attr(v) for v in obj]
    return obj
