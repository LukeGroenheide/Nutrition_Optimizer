"""Optional execution-local diagnostic observer; never an application authority."""
from contextlib import contextmanager
from contextvars import ContextVar
import logging

_sink = ContextVar("nutrition_interaction_observer", default=None)


def observe(stage, value):
    sink = _sink.get()
    if sink is not None:
        try:
            sink(stage, value)
        except Exception:
            logging.getLogger(__name__).warning("Interaction observer failed at %s", stage)


@contextmanager
def observing(sink):
    token = _sink.set(sink)
    try:
        yield
    finally:
        _sink.reset(token)
