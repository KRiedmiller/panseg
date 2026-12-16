"""Runtime-only resource dependencies for lazy images and napari layers.

Backing stores and handles are owned by sessions, runners or format adapters
through :class:`panseg.core.lifetime.ResourceOwner`.  Lazy images and published
layers depend on those resources without owning them: they retain leases in a
:class:`RuntimeResources` collection so a resource stays open until every
dependent graph, task, layer and in-flight read has released its claim.

A :class:`RuntimeResources` collection can be copied or extended without
retaining the same owner again after its owner claim was released: copies share
the same underlying lease through a small reference-counted handle.  Leases are
runtime-only and are never stored in serialized image metadata, workflow YAML
or task parameters.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from typing import Any, Self

from panseg.core.lifetime import ResourceLease, ResourceOwner


class _SharedLease:
    """One underlying ``ResourceLease`` shared by copies of a dependency."""

    def __init__(self, owner: ResourceOwner):
        self.owner = owner
        self._lease: ResourceLease | None = owner.retain()
        self._references = 0
        self._lock = threading.Lock()

    def acquire(self) -> _LeaseHandle:
        with self._lock:
            if self._lease is None:
                raise RuntimeError("Cannot retain a released runtime resource")
            self._references += 1
        return _LeaseHandle(self)

    def release_once(self) -> None:
        lease = None
        with self._lock:
            if self._references <= 0:
                return
            self._references -= 1
            if self._references == 0:
                lease = self._lease
                self._lease = None
        if lease is not None:
            lease.release()


class _LeaseHandle:
    """A dependant's reference to a shared runtime resource lease."""

    def __init__(self, shared: _SharedLease):
        self._shared: _SharedLease | None = shared
        self._lock = threading.Lock()

    @property
    def owner(self) -> ResourceOwner | None:
        shared = self._shared
        return shared.owner if shared is not None else None

    def acquire_copy(self) -> _LeaseHandle:
        shared = self._shared
        if shared is None:
            raise RuntimeError("Cannot retain a released runtime resource")
        return shared.acquire()

    def release_once(self) -> None:
        shared = None
        with self._lock:
            if self._shared is not None:
                shared = self._shared
                self._shared = None
        if shared is not None:
            shared.release_once()

    def __del__(self) -> None:
        try:
            self.release_once()
        except Exception:  # noqa: BLE001
            return


class RuntimeResources:
    """Owned runtime leases for one lazy image or published layer.

    ``attach`` creates a new lease from a live owner. ``copy`` and ``extend``
    share existing leases so a dependent created after the owner claim was
    released still keeps the backing resource alive. Releasing a collection
    only drops its own handles; the resource closes when the owner and every
    dependent handle are gone.
    """

    def __init__(self, owners: Iterable[ResourceOwner] | None = None):
        self._lock = threading.Lock()
        self._handles: list[_LeaseHandle] = []
        for owner in owners or ():
            self.attach(owner)

    def _find_owner_handle_locked(self, owner: ResourceOwner) -> _LeaseHandle | None:
        for handle in self._handles:
            if handle.owner is owner:
                return handle
        return None

    @property
    def owners(self) -> tuple[ResourceOwner, ...]:
        with self._lock:
            return tuple(
                handle.owner for handle in self._handles if handle.owner is not None
            )

    def __len__(self) -> int:
        with self._lock:
            return len(self._handles)

    def __bool__(self) -> bool:
        return len(self) > 0

    def attach(self, owner: ResourceOwner) -> None:
        """Retain a new lease on a live resource owner."""
        if not isinstance(owner, ResourceOwner):
            raise TypeError("RuntimeResources.attach expects a ResourceOwner")
        with self._lock:
            if self._find_owner_handle_locked(owner) is not None:
                return
            handle = _SharedLease(owner).acquire()
            self._handles.append(handle)

    def _attach_handle(self, handle: _LeaseHandle) -> None:
        with self._lock:
            owner = handle.owner
            if owner is None:
                return
            if self._find_owner_handle_locked(owner) is not None:
                return
            self._handles.append(handle.acquire_copy())

    def copy(self) -> RuntimeResources:
        """Return an independent collection sharing the same resource leases."""
        with self._lock:
            handles = list(self._handles)
        result = RuntimeResources()
        for handle in handles:
            result._attach_handle(handle)
        return result

    def extend(self, other: RuntimeResources | None) -> None:
        """Share every dependency held by ``other`` without duplicating owners."""
        if other is None:
            return
        if other is self:
            return
        with other._lock:
            handles = list(other._handles)
        for handle in handles:
            self._attach_handle(handle)

    def release(self) -> None:
        """Release this collection's handles (idempotent)."""
        with self._lock:
            handles = self._handles
            self._handles = []
        for handle in handles:
            handle.release_once()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()

    def __reduce__(self):
        raise TypeError("RuntimeResources is runtime-only and cannot be serialized")


def runtime_resources_for(obj: Any) -> RuntimeResources | None:
    """Return the runtime resources attached to ``obj``, if any.

    PanSeg images and guarded layers expose their collection on
    ``_panseg_runtime_resources``; this duck-typed lookup keeps core modules
    independent from the napari publishing module.
    """
    resources = getattr(obj, "_panseg_runtime_resources", None)
    if isinstance(resources, RuntimeResources):
        return resources
    return None


__all__ = ["RuntimeResources", "runtime_resources_for"]
