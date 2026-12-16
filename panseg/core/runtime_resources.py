"""Runtime-only resource dependencies for lazy images and napari layers.

Backing stores and handles are owned by sessions, runners or format adapters
through :class:`panseg.core.lifetime.ResourceOwner`.  Lazy images and published
layers depend on those resources without owning them: they retain leases in a
:class:`RuntimeResources` collection so a resource stays open until every
dependent graph, task, layer and in-flight read has released its claim.

:class:`RuntimeResources` also adapts arbitrary *release-able* resources (an
object with a callable ``release()`` method, such as a staged intermediate
state).  All collections that attach the same object share one reference
count; the object's ``release()`` runs once, after the last dependent
collection releases its claim.  This keeps the runtime-resource API unified
across newer ``ResourceOwner``/``ResourceLease`` resources and older
release()-able staged resources (and future ticket-style resources built on the
same seam).

A :class:`RuntimeResources` collection can be copied or extended without
retaining the same dependency again after its owner claim was released: copies
share the same underlying lease through a small reference-counted handle.
Leases are runtime-only and are never stored in serialized image metadata,
workflow YAML or task parameters.  Attempting to pickle or deep-copy a
:class:`RuntimeResources` collection raises ``TypeError``; the same applies to
the ``ResourceOwner``/``ResourceLease`` objects and staged tasks that own
runtime-only state, so a serialized workflow can never silently capture a live
lease.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Iterable
from typing import Any, Self

from panseg.core.lifetime import ResourceLease, ResourceOwner


class _ResourceAdapter:
    """Reference-counted adapter for any object exposing ``release()``."""

    def __init__(self, resource: Any):
        self._resource: Any | None = resource
        self._references = 0
        self._closed = False
        self._lock = threading.Lock()

    @property
    def resource(self) -> Any | None:
        return self._resource

    def acquire(self) -> None:
        with self._lock:
            if self._closed or self._resource is None:
                raise RuntimeError("Cannot retain a released runtime resource")
            self._references += 1

    def release_once(self) -> None:
        resource = None
        remove = False
        with self._lock:
            if self._references <= 0:
                return
            self._references -= 1
            if self._references == 0:
                self._closed = True
                resource = self._resource
                self._resource = None
                remove = True
        if remove and resource is not None:
            try:
                resource.release()
            finally:
                _forget_adapter(resource, self)


_ADAPTERS: dict[int, tuple[Any, _ResourceAdapter]] = {}
_ADAPTERS_LOCK = threading.Lock()


def _forget_adapter(resource: Any, adapter: _ResourceAdapter) -> None:
    key = id(resource)
    with _ADAPTERS_LOCK:
        entry = _ADAPTERS.get(key)
        if entry is not None and entry[1] is adapter:
            del _ADAPTERS[key]


def _adapter_for(resource: Any) -> _ResourceAdapter:
    key = id(resource)
    with _ADAPTERS_LOCK:
        entry = _ADAPTERS.get(key)
        if entry is not None:
            reference, adapter = entry
            current = (
                reference()
                if isinstance(reference, weakref.ReferenceType)
                else reference
            )
            if current is resource:
                return adapter
        adapter = _ResourceAdapter(resource)
        try:
            reference: Any = weakref.ref(
                resource,
                lambda _dead, key=key, adapter=adapter: _forget_dead_adapter(
                    key, adapter
                ),
            )
        except TypeError:
            # Resources with __slots__ and no __weakref__ still get the same
            # shared adapter; the adapter removes itself once released.
            reference = resource
        _ADAPTERS[key] = (reference, adapter)
        return adapter


def _forget_dead_adapter(key: int, adapter: _ResourceAdapter) -> None:
    with _ADAPTERS_LOCK:
        entry = _ADAPTERS.get(key)
        if entry is not None and entry[1] is adapter:
            del _ADAPTERS[key]


class _SharedLease:
    """One underlying resource claim shared by copies of a dependency."""

    def __init__(self, resource: Any):
        self.resource = resource
        if isinstance(resource, ResourceOwner):
            self.owner: ResourceOwner | None = resource
            self._lease: ResourceLease | None = resource.retain()
            self._adapter: _ResourceAdapter | None = None
        else:
            release = getattr(resource, "release", None)
            if not callable(release):
                raise TypeError(
                    "RuntimeResources expects a ResourceOwner or an object "
                    "with a callable release() method"
                )
            self.owner = None
            self._lease = None
            self._adapter = _adapter_for(resource)
            self._adapter.acquire()
        self._references = 0
        self._lock = threading.Lock()

    def acquire(self) -> _LeaseHandle:
        with self._lock:
            if self.owner is not None:
                if self._lease is None:
                    raise RuntimeError("Cannot retain a released runtime resource")
                self._references += 1
                return _LeaseHandle(self)
            if self._adapter is not None:
                # The adapter claim was acquired when this shared lease was
                # created; copies only share this shared lease's references.
                self._references += 1
                return _LeaseHandle(self)
            raise RuntimeError("Cannot retain a released runtime resource")

    def release_once(self) -> None:
        lease = None
        adapter = None
        with self._lock:
            if self._references <= 0:
                return
            self._references -= 1
            if self._references == 0:
                lease = self._lease
                self._lease = None
                adapter = self._adapter
                self._adapter = None
        if lease is not None:
            lease.release()
        elif adapter is not None:
            adapter.release_once()


class _LeaseHandle:
    """A dependent's reference to a shared runtime resource lease."""

    def __init__(self, shared: _SharedLease):
        self._shared: _SharedLease | None = shared
        self._lock = threading.Lock()

    @property
    def resource(self) -> Any | None:
        shared = self._shared
        return shared.resource if shared is not None else None

    @property
    def owner(self) -> ResourceOwner | None:
        shared = self._shared
        return shared.owner if shared is not None else None

    def acquire_copy(self) -> _LeaseHandle:
        with self._lock:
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

    ``attach`` creates a new lease from a live ``ResourceOwner`` or an adapter
    reference for any object with a callable ``release()`` method. ``copy`` and
    ``extend`` share existing leases so a dependent created after the owner
    claim was released still keeps the backing resource alive. Releasing a
    collection only drops its own handles; the resource closes when the owner
    and every dependent handle are gone.
    """

    def __init__(self, resources: Iterable[Any] | None = None):
        self._lock = threading.Lock()
        self._handles: list[_LeaseHandle] = []
        for resource in resources or ():
            self.attach(resource)

    def _find_resource_handle_locked(self, resource: Any) -> _LeaseHandle | None:
        for handle in self._handles:
            if handle.resource is resource:
                return handle
        return None

    @property
    def resources(self) -> tuple[Any, ...]:
        """Original owners/resources retained by this collection."""
        with self._lock:
            return tuple(
                handle.resource
                for handle in self._handles
                if handle.resource is not None
            )

    @property
    def owners(self) -> tuple[ResourceOwner, ...]:
        """Original ``ResourceOwner`` dependencies retained by this collection."""
        with self._lock:
            return tuple(
                resource
                for handle in self._handles
                if isinstance((resource := handle.resource), ResourceOwner)
            )

    def __len__(self) -> int:
        with self._lock:
            return len(self._handles)

    def __bool__(self) -> bool:
        return len(self) > 0

    def __iter__(self):
        return iter(self.resources)

    def __getitem__(self, index: int) -> Any:
        return self.resources[index]

    def attach(self, resource: Any) -> None:
        """Retain a lease on a ``ResourceOwner`` or release()-able resource."""
        if isinstance(resource, RuntimeResources):
            self.extend(resource)
            return
        if not isinstance(resource, ResourceOwner) and not callable(
            getattr(resource, "release", None)
        ):
            raise TypeError(
                "RuntimeResources.attach expects a ResourceOwner or an object "
                "with a callable release() method"
            )
        with self._lock:
            if self._find_resource_handle_locked(resource) is not None:
                return
            shared = _SharedLease(resource)
            handle = shared.acquire()
            self._handles.append(handle)

    @staticmethod
    def _copy_handles_locked(collection: RuntimeResources) -> list[_LeaseHandle]:
        copied: list[_LeaseHandle] = []
        try:
            for handle in collection._handles:
                copied.append(handle.acquire_copy())
        except BaseException:
            for copied_handle in copied:
                copied_handle.release_once()
            raise
        return copied

    def copy(self) -> RuntimeResources:
        """Return an independent collection sharing the same resource leases."""
        result = RuntimeResources()
        with self._lock:
            result._handles = self._copy_handles_locked(self)
        return result

    def extend(self, other: RuntimeResources | None) -> None:
        """Share every dependency held by ``other`` without duplicating owners."""
        if other is None:
            return
        if other is self:
            return
        if not isinstance(other, RuntimeResources):
            raise TypeError("RuntimeResources.extend expects a RuntimeResources")
        with other._lock:
            copied = self._copy_handles_locked(other)
        with self._lock:
            for handle in copied:
                resource = handle.resource
                if resource is None or self._find_resource_handle_locked(resource):
                    handle.release_once()
                else:
                    self._handles.append(handle)

    def release(self) -> None:
        """Release this collection's handles (idempotent)."""
        with self._lock:
            handles = self._handles
            self._handles = []
        first_error: BaseException | None = None
        for handle in handles:
            try:
                handle.release_once()
            except BaseException as error:  # noqa: BLE001 - release remaining
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RuntimeResources):
            return NotImplemented
        self_resources = self.resources
        other_resources = other.resources
        if len(self_resources) != len(other_resources):
            return False
        return all(
            any(left is right for right in other_resources) for left in self_resources
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()

    def __copy__(self) -> RuntimeResources:
        return self.copy()

    def __reduce__(self):
        raise TypeError(
            "RuntimeResources is runtime-only and cannot be pickled or deep-copied"
        )

    def __deepcopy__(self, memo):
        raise TypeError(
            "RuntimeResources is runtime-only and cannot be pickled or deep-copied"
        )

    def __repr__(self) -> str:
        return f"RuntimeResources({list(self.resources)!r})"


def runtime_resources_for(obj: Any) -> RuntimeResources | None:
    """Return the runtime resources attached to ``obj``, if any.

    PanSeg images and guarded layers expose their collection on
    ``_panseg_runtime_resources``; raw array attributes may also carry an
    iterable of release-able resources (for example a staged intermediate
    state).  This duck-typed lookup keeps core modules independent from the
    napari publishing module.
    """
    resources = getattr(obj, "_panseg_runtime_resources", None)
    if resources is None:
        return None
    if isinstance(resources, RuntimeResources):
        return resources
    if isinstance(resources, (str, bytes)):
        return None
    try:
        iterator = iter(resources)
    except TypeError:
        return RuntimeResources([resources])
    collection = RuntimeResources()
    for resource in iterator:
        collection.attach(resource)
    return collection


def collect_attached_runtime_resources(values: Iterable[Any]) -> list[Any]:
    """Collect unique raw resources attached to arrays/objects for propagation.

    The array attribute is a non-owning reference list; the owning
    ``RuntimeResources`` collections are created when a ``PanSegImage`` or
    layer is constructed from the array.  ``RuntimeResources`` values are
    flattened to their original resources so leases are shared via the
    resource identity when the resulting image attaches them.
    """
    collected: list[Any] = []
    for value in values:
        attached = getattr(value, "_panseg_runtime_resources", None)
        if attached is None:
            continue
        if isinstance(attached, RuntimeResources):
            items: Iterable[Any] = attached.resources
        elif isinstance(attached, (str, bytes)):
            continue
        else:
            try:
                items = iter(attached)
            except TypeError:
                items = (attached,)
        for resource in items:
            if not any(resource is seen for seen in collected):
                collected.append(resource)
    return collected


def extend_runtime_resources(target: RuntimeResources, source: Any) -> None:
    """Extend ``target`` from a ``RuntimeResources`` or raw attached resources."""
    if source is None:
        return
    if isinstance(source, RuntimeResources):
        target.extend(source)
        return
    if isinstance(source, (str, bytes)):
        return
    try:
        iterator = iter(source)
    except TypeError:
        target.attach(source)
        return
    for resource in iterator:
        target.attach(resource)


__all__ = [
    "RuntimeResources",
    "collect_attached_runtime_resources",
    "extend_runtime_resources",
    "runtime_resources_for",
]
