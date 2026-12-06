"""
In-memory, namespaced cache implementing ``interfaces.icache.ICacheModule``.

Thread-safe, with optional per-entry TTL and a maximum number of entries
(least-recently-used entries are evicted first). Intended as the default
implementation for module-level caches such as
``modules.personality.cache_personality``.
"""

from __future__ import annotations

import json
import pickle
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, Hashable, Optional, Tuple, Union

Key = Union[str, int, float, tuple, dict, list]

_MISSING = object()


def _freeze(key: Key) -> Hashable:
    """Turn dict/list keys into a hashable, order-independent form."""
    if isinstance(key, dict):
        return ("__dict__",) + tuple(sorted((k, _freeze(v)) for k, v in key.items()))
    if isinstance(key, (list, tuple)):
        return ("__seq__",) + tuple(_freeze(v) for v in key)
    return key


class NamespacedMemoryCache:
    """Namespaced LRU cache with optional TTL per entry."""

    def __init__(self, max_size: int = 10000, default_ttl: Optional[float] = None):
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        self.max_size = max_size
        self.default_ttl = default_ttl
        # (namespace, frozen key) -> (value, expires_at or None)
        self._data: "OrderedDict[Tuple[str, Hashable], Tuple[Any, Optional[float]]]" = OrderedDict()
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    # -- core operations -------------------------------------------------

    def set(self, namespace: str, key: Key, value: Any, ttl: Optional[float] = None) -> None:
        ttl = self.default_ttl if ttl is None else ttl
        expires_at = time.monotonic() + ttl if ttl is not None else None
        full_key = (namespace, _freeze(key))
        with self._lock:
            self._data[full_key] = (value, expires_at)
            self._data.move_to_end(full_key)
            while len(self._data) > self.max_size:
                self._data.popitem(last=False)
                self._evictions += 1

    def get(self, namespace: str, key: Key) -> Optional[Any]:
        value = self._lookup(namespace, key)
        return None if value is _MISSING else value

    def get_or_set(
        self,
        namespace: str,
        key: Key,
        compute_fn: Callable[[], Any],
        ttl: Optional[float] = None,
    ) -> Any:
        with self._lock:
            value = self._lookup(namespace, key)
            if value is _MISSING:
                value = compute_fn()
                self.set(namespace, key, value, ttl)
            return value

    def _lookup(self, namespace: str, key: Key) -> Any:
        full_key = (namespace, _freeze(key))
        with self._lock:
            entry = self._data.get(full_key)
            if entry is None or self._expired(entry):
                if entry is not None:
                    del self._data[full_key]
                self._misses += 1
                return _MISSING
            self._data.move_to_end(full_key)
            self._hits += 1
            return entry[0]

    @staticmethod
    def _expired(entry: Tuple[Any, Optional[float]]) -> bool:
        expires_at = entry[1]
        return expires_at is not None and time.monotonic() >= expires_at

    # -- maintenance -----------------------------------------------------

    def clear_namespace(self, namespace: str) -> int:
        with self._lock:
            keys = [k for k in self._data if k[0] == namespace]
            for k in keys:
                del self._data[k]
            return len(keys)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def cleanup(self) -> int:
        with self._lock:
            expired = [k for k, entry in self._data.items() if self._expired(entry)]
            for k in expired:
                del self._data[k]
            return len(expired)

    def size(self) -> Tuple[int, int]:
        with self._lock:
            approx_bytes = sum(sys.getsizeof(v) for v, _ in self._data.values())
            return len(self._data), approx_bytes

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            namespaces: Dict[str, int] = {}
            for namespace, _ in self._data:
                namespaces[namespace] = namespaces.get(namespace, 0) + 1
            return {
                "entries": len(self._data),
                "max_size": self.max_size,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": self._hits / total if total else 0.0,
                "evictions": self._evictions,
                "namespaces": namespaces,
            }

    def get_ttl(self, namespace: str, key: Key) -> Optional[float]:
        """Remaining TTL in seconds, or None if the entry has no TTL or is missing."""
        with self._lock:
            entry = self._data.get((namespace, _freeze(key)))
            if entry is None or entry[1] is None or self._expired(entry):
                return None
            return entry[1] - time.monotonic()

    def __contains__(self, item: Tuple[str, Key]) -> bool:
        namespace, key = item
        with self._lock:
            entry = self._data.get((namespace, _freeze(key)))
            return entry is not None and not self._expired(entry)

    # -- persistence -----------------------------------------------------

    def _snapshot(self) -> Dict[str, Any]:
        now_mono, now_wall = time.monotonic(), time.time()
        with self._lock:
            entries = [
                (ns, key, value, None if exp is None else now_wall + (exp - now_mono))
                for (ns, key), (value, exp) in self._data.items()
                if not self._expired((value, exp))
            ]
        return {"max_size": self.max_size, "entries": entries}

    def _restore(self, state: Dict[str, Any]) -> None:
        now_mono, now_wall = time.monotonic(), time.time()
        with self._lock:
            self._data.clear()
            for ns, key, value, expires_wall in state.get("entries", []):
                if expires_wall is not None and expires_wall <= now_wall:
                    continue
                exp = None if expires_wall is None else now_mono + (expires_wall - now_wall)
                self._data[(ns, key)] = (value, exp)

    def save_to_pickle(self, file_path: Union[str, Path]) -> None:
        with open(file_path, "wb") as f:
            pickle.dump(self._snapshot(), f)

    def load_from_pickle(self, file_path: Union[str, Path]) -> None:
        """Restore a snapshot written by ``save_to_pickle``.

        Warning: unpickling runs arbitrary code. Only load files this
        application wrote itself; never load user-supplied files.
        """
        with open(file_path, "rb") as f:
            self._restore(pickle.load(f))  # nosec B301 - trusted local cache file only

    def save_to_json(self, file_path: Union[str, Path]) -> None:
        """Save metadata only (namespaces, keys, expiry); values are not stored."""
        snapshot = self._snapshot()
        meta = {
            "max_size": snapshot["max_size"],
            "entries": [
                {"namespace": ns, "key": repr(key), "expires_at": exp}
                for ns, key, _value, exp in snapshot["entries"]
            ],
            "stats": self.stats(),
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=str)

    def load_from_json(self, file_path: Union[str, Path]) -> None:
        """JSON holds metadata only, so there are no values to restore."""
        with open(file_path, "r", encoding="utf-8") as f:
            json.load(f)  # validate the file; nothing to restore

    def save_to_disk(self, file_path: Union[str, Path], format: str = "auto") -> None:
        if format == "auto":
            format = "pickle" if str(file_path).endswith(".pkl") else "json"
        if format == "pickle":
            self.save_to_pickle(file_path)
        elif format == "json":
            self.save_to_json(file_path)
        else:
            raise ValueError(f"Unknown format: {format!r}")
