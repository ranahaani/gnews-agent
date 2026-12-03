"""Optional Langfuse tracing (Python SDK v5, ``gnews-agent[evals]``).

Tracing is a no-op unless ``LANGFUSE_PUBLIC_KEY`` and ``LANGFUSE_SECRET_KEY``
are set and ``langfuse`` is importable. The SDK reads ``LANGFUSE_BASE_URL``
(or the deprecated ``LANGFUSE_HOST``) itself; Langfuse Cloud EU is the default.

Every Langfuse call goes through a guard: an SDK or network failure is logged
and dropped, never raised into ``search``/``brief``. Exceptions raised by the
traced code itself still propagate unchanged.

Callers send article ids, titles and counts only; article text never leaves
the process through a trace.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger(__name__)

KEY_ENV_VARS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")


def _call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return fn(*args, **kwargs)
    except Exception:
        logger.warning("langfuse call %s failed; tracing continues without it",
                       getattr(fn, "__name__", fn), exc_info=True)
        return None


@contextmanager
def _guarded(open_cm: Callable[[], Any]) -> Iterator[Any]:
    """Enter a Langfuse context manager; yields ``None`` if Langfuse fails to open it."""
    try:
        cm = open_cm()
        value = cm.__enter__()
    except Exception:
        logger.warning("langfuse context failed to open; continuing untraced", exc_info=True)
        yield None
        return
    try:
        yield value
    except BaseException as exc:
        _call(cm.__exit__, type(exc), exc, exc.__traceback__)
        raise
    _call(cm.__exit__, None, None, None)


class Observation:
    """No-op observation handle."""

    trace_id: str | None = None
    id: str | None = None

    def update(self, **fields: Any) -> None:
        return None


NOOP_OBSERVATION = Observation()


class _LangfuseObservation(Observation):
    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.trace_id = getattr(inner, "trace_id", None)
        self.id = getattr(inner, "id", None)

    def update(self, **fields: Any) -> None:
        _call(self._inner.update, **fields)


class Tracer:
    """No-op tracer used when Langfuse is not configured."""

    enabled = False

    @contextmanager
    def observation(self, name: str, *, as_type: str = "span", **fields: Any) -> Iterator[Observation]:
        yield NOOP_OBSERVATION

    @contextmanager
    def attributes(self, **attrs: Any) -> Iterator[None]:
        yield None

    def score(self, **fields: Any) -> None:
        return None

    def flush(self) -> None:
        return None


class LangfuseTracer(Tracer):
    """Adapter over a ``langfuse.Langfuse`` client and ``langfuse.propagate_attributes``."""

    enabled = True

    def __init__(self, client: Any, propagate: Callable[..., Any]) -> None:
        self._client = client
        self._propagate = propagate

    @contextmanager
    def observation(self, name: str, *, as_type: str = "span", **fields: Any) -> Iterator[Observation]:
        with _guarded(lambda: self._client.start_as_current_observation(
            name=name, as_type=as_type, **fields
        )) as inner:
            yield NOOP_OBSERVATION if inner is None else _LangfuseObservation(inner)

    @contextmanager
    def attributes(self, **attrs: Any) -> Iterator[None]:
        """Trace attributes (tags, session_id, metadata) for every observation opened inside."""
        with _guarded(lambda: self._propagate(**attrs)):
            yield None

    def score(self, **fields: Any) -> None:
        _call(self._client.create_score, **fields)

    def flush(self) -> None:
        _call(self._client.flush)


_tracer: Tracer | None = None


def keys_present() -> bool:
    return all(os.environ.get(name) for name in KEY_ENV_VARS)


def _build_tracer() -> Tracer:
    if not keys_present():
        return Tracer()
    try:
        from langfuse import Langfuse, propagate_attributes
    except ImportError:
        logger.warning("LANGFUSE keys are set but langfuse is not installed: "
                       "pip install 'gnews-agent[evals]'; tracing disabled")
        return Tracer()
    client = _call(Langfuse)
    return Tracer() if client is None else LangfuseTracer(client, propagate_attributes)


def get_tracer() -> Tracer:
    global _tracer
    if _tracer is None:
        _tracer = _build_tracer()
    return _tracer


def set_tracer(tracer: Tracer | None) -> None:
    """Replace the process tracer (tests); ``None`` rebuilds it from the environment."""
    global _tracer
    _tracer = tracer


def flush() -> None:
    """Flush pending events if a tracer was ever built; never raises."""
    if _tracer is not None:
        _tracer.flush()


def article_refs(articles: list[dict[str, Any]]) -> dict[str, Any]:
    """What a trace may carry about retrieved articles: ids, titles, count, search mode."""
    modes = list(dict.fromkeys(str(a.get("search_mode")) for a in articles if a.get("search_mode")))
    return {
        "count": len(articles),
        "article_ids": [a.get("id") for a in articles],
        "titles": [a.get("title") for a in articles],
        "search_mode": modes[0] if len(modes) == 1 else modes or None,
    }
