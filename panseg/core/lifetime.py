"""Reference-counted lifetime for format-adapter and session resources.

Format adapters and sessions own backing stores and handles. Delayed reads,
workflow tasks and napari layers that depend on such a resource hold a
``ResourceLease``; the resource's close callback runs only after the owner has
released its own claim and every lease has been released. This keeps a lazy
result readable until its dependent graph, task or in-flight read finishes.

Owners and leases are runtime-only objects and must not be stored in serialized
image metadata, workflow YAML or task parameters.
"""

import threading
from collections.abc import Callable
from typing import Self


class ResourceOwner:
    """Own a backing resource and release it after all dependents release.

    Owners are held by the runner or session that created the resource and
    must be released explicitly (via ``release()`` or as a context manager).
    There is intentionally no finalizer: closing backing stores from ``__del__``
    is unsafe at interpreter shutdown and would make lifetime depend on garbage
    collection timing.

    Args:
        release: Callable closing or freeing the resource. Called at most once.
    """

    def __init__(self, release: Callable[[], None]):
        if not callable(release):
            raise TypeError("ResourceOwner requires a callable release callback")
        self._release = release
        self._lock = threading.Lock()
        self._leases = 0
        self._owner_released = False
        self._closed = False

    @property
    def lease_count(self) -> int:
        with self._lock:
            return self._leases

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return self._closed

    def retain(self) -> "ResourceLease":
        """Return a new lease keeping the resource alive."""
        with self._lock:
            if self._owner_released or self._closed:
                raise RuntimeError("Cannot retain a released resource")
            self._leases += 1
        return ResourceLease(self)

    def release(self) -> None:
        """Release the owner's own claim, closing once no leases remain."""
        release = None
        with self._lock:
            if self._owner_released:
                return
            self._owner_released = True
            release = self._take_close_callback_locked()
        if release is not None:
            release()

    def _release_lease(self) -> None:
        release = None
        with self._lock:
            if self._leases <= 0:
                raise RuntimeError("Resource lease has no active owner claim")
            self._leases -= 1
            release = self._take_close_callback_locked()
        if release is not None:
            release()

    def _take_close_callback_locked(self) -> Callable[[], None] | None:
        if self._owner_released and self._leases == 0 and not self._closed:
            self._closed = True
            return self._release
        return None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    def __reduce__(self):
        raise TypeError("ResourceOwner is runtime-only and cannot be serialized")


class ResourceLease:
    """A dependent's retained claim on a ``ResourceOwner``."""

    def __init__(self, owner: ResourceOwner):
        self._owner: ResourceOwner | None = owner
        self._released = False
        self._lock = threading.Lock()

    @property
    def is_released(self) -> bool:
        with self._lock:
            return self._released

    def release(self) -> None:
        """Release the lease; idempotent and safe under concurrent calls."""
        with self._lock:
            if self._released:
                return
            self._released = True
            owner = self._owner
            self._owner = None
        if owner is not None:
            owner._release_lease()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    def __del__(self) -> None:
        # Best-effort fallback for a lazy graph dropped without explicit
        # release; shutdown may have torn down module state already.
        try:
            self.release()
        except Exception:  # noqa: BLE001
            return

    def __reduce__(self):
        raise TypeError("ResourceLease is runtime-only and cannot be serialized")
