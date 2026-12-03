"""Typed access to the few Pipecat APIs that leave a parameter untyped.

Pipecat's ``add_event_handler`` and some base-class constructors take an untyped handler or
``**kwargs``, which strict pyright reports at every call site. The ignores live here, once.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from pipecat.utils.base_object import BaseObject

EventHandler = Callable[..., Awaitable[None]]


def add_event_handler(target: BaseObject, event_name: str, handler: EventHandler) -> None:
    """Register ``handler`` for one of ``target``'s events (``on_client_connected``, ...)."""
    target.add_event_handler(event_name, handler)  # pyright: ignore[reportUnknownMemberType]
