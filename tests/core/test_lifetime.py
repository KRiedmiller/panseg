import pickle

import pytest

from panseg.core.lifetime import ResourceLease, ResourceOwner


def test_resource_owner_releases_only_after_last_lease():
    releases = []
    owner = ResourceOwner(lambda: releases.append("closed"))
    first = owner.retain()
    second = owner.retain()
    assert isinstance(first, ResourceLease)
    assert owner.lease_count == 2

    owner.release()
    assert releases == []
    assert not owner.is_closed

    first.release()
    assert releases == []
    assert owner.lease_count == 1

    # Releasing a lease twice is harmless.
    first.release()
    assert owner.lease_count == 1

    second.release()
    assert releases == ["closed"]
    assert owner.lease_count == 0
    assert owner.is_closed

    # Releasing the owner again does not call the callback twice.
    owner.release()
    assert releases == ["closed"]


def test_resource_owner_releases_when_no_leases_remain():
    releases = []
    owner = ResourceOwner(lambda: releases.append("closed"))
    owner.release()
    assert releases == ["closed"]
    with pytest.raises(RuntimeError, match="released"):
        owner.retain()


def test_resource_lease_context_managers():
    releases = []
    with ResourceOwner(lambda: releases.append("closed")) as owner:
        with owner.retain():
            assert releases == []
        assert releases == []
    assert releases == ["closed"]


def test_resource_owner_and_lease_are_not_serializable():
    owner = ResourceOwner(lambda: None)
    lease = owner.retain()
    with pytest.raises(TypeError, match="serialized"):
        pickle.dumps(owner)
    with pytest.raises(TypeError, match="serialized"):
        pickle.dumps(lease)
    lease.release()
    owner.release()
