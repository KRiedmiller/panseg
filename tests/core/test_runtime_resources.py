import copy
import pickle
import threading

import dask.array as da
import numpy as np
import pytest

from panseg.core.image import (
    ImageLayout,
    ImageProperties,
    PanSegImage,
    SemanticType,
    _import_array_to_images,
    _stack_arrays,
)
from panseg.core.lifetime import ResourceOwner
from panseg.core.runtime_resources import (
    RuntimeResources,
    collect_attached_runtime_resources,
    runtime_resources_for,
)
from panseg.io.voxelsize import VoxelSize


class _Releaseable:
    def __init__(self, log=None, name="resource"):
        self.name = name
        self.log = log if log is not None else []
        self.release_count = 0

    def release(self):
        self.release_count += 1
        self.log.append(self.name)

    def __reduce__(self):
        raise TypeError("_Releaseable is runtime-only and cannot be pickled")


def _props(layout="ZYX", name="image"):
    voxel_size = VoxelSize(voxels_size=(1.0, 1.0, 1.0))
    return ImageProperties(
        name=name,
        semantic_type=SemanticType.RAW,
        voxel_size=voxel_size,
        image_layout=ImageLayout(layout),
        original_voxel_size=voxel_size,
    )


def test_runtime_resources_releaseable_resource_released_once_across_copies():
    log = []
    resource = _Releaseable(log)
    resources = RuntimeResources([resource])
    assert resources
    assert resources.resources == (resource,)
    copy_one = resources.copy()
    copy_two = resources.copy()
    assert copy_one == resources
    assert copy_two == resources

    resources.release()
    assert log == []
    copy_one.release()
    assert log == []
    copy_two.release()
    assert log == ["resource"]
    assert resource.release_count == 1
    # Idempotent release on every collection.
    resources.release()
    copy_one.release()
    assert resource.release_count == 1


def test_runtime_resources_extend_shares_releaseable_resource_identity():
    log = []
    resource = _Releaseable(log)
    first = RuntimeResources([resource])
    second = RuntimeResources()
    second.extend(first)
    assert first == second
    first.release()
    assert log == []
    second.release()
    assert log == ["resource"]


def test_runtime_resources_context_manager_releases():
    log = []
    resource = _Releaseable(log)
    with RuntimeResources([resource]) as resources:
        assert resources
        assert log == []
    assert log == ["resource"]


def test_runtime_resources_resource_owner_semantics_preserved():
    releases = []
    owner = ResourceOwner(lambda: releases.append("closed"))
    resources = RuntimeResources([owner])
    owner.release()
    assert releases == []
    copy_one = resources.copy()
    resources.release()
    assert releases == []
    copy_one.release()
    assert releases == ["closed"]


def test_runtime_resources_rejects_serialization_and_deepcopy():
    resource = _Releaseable()
    resources = RuntimeResources([resource])
    with pytest.raises(TypeError, match="runtime-only") as exc_info:
        pickle.dumps(resources)
    assert "cannot be pickled or deep-copied" in str(exc_info.value)
    with pytest.raises(TypeError, match="cannot be pickled or deep-copied"):
        copy.deepcopy(resources)
    shallow = copy.copy(resources)
    assert shallow == resources
    resources.release()
    shallow.release()


def test_runtime_resources_concurrent_copy_extend_and_release():
    releases: list[str] = []
    owner = ResourceOwner(lambda: releases.append("closed"))
    resources = RuntimeResources([owner])
    owner.release()
    target = RuntimeResources()
    n_threads = 8
    barrier = threading.Barrier(n_threads + 1)
    errors: list[BaseException] = []
    held: list[RuntimeResources] = []
    held_lock = threading.Lock()

    def copy_worker():
        try:
            barrier.wait()
            for _ in range(100):
                copied = resources.copy()
                if len(copied):
                    if len(held) % 3 == 0:
                        target.extend(copied)
                    with held_lock:
                        held.append(copied)
                else:
                    copied.release()
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=copy_worker) for _ in range(n_threads)]
    for thread in threads:
        thread.start()
    barrier.wait()
    resources.release()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert errors == []
    for copied in held:
        copied.release()
    target.release()
    assert releases == ["closed"]


def test_array_attached_resources_propagate_through_stack_and_image_construction():
    log = []
    resource = _Releaseable(log, "array-resource")
    left = da.from_array(np.ones((2, 2), dtype=np.float32), chunks=(1, 1))
    right = da.from_array(np.ones((2, 2), dtype=np.float32), chunks=(1, 1))
    left._panseg_runtime_resources = [resource]
    right._panseg_runtime_resources = [resource]
    stacked = _stack_arrays([left, right], axis=0)
    assert collect_attached_runtime_resources([stacked]) == [resource]

    image = PanSegImage(stacked, _props(layout="ZYX"))
    assert image.runtime_resources.resources == (resource,)
    image.release_runtime_resources()
    assert log == ["array-resource"]


def test_channel_split_and_merge_propagate_releaseable_resource():
    log = []
    resource = _Releaseable(log, "channel-resource")
    array = da.from_array(np.ones((2, 3, 4), dtype=np.float32), chunks=(1, 2, 2))
    array._panseg_runtime_resources = [resource]
    image = PanSegImage(array, _props(layout="CYX", name="multi"))
    channels = image.split_channels()
    assert len(channels) == 2
    for channel in channels:
        assert channel.runtime_resources.resources == (resource,)
    merged = image.merge_with(image)
    assert merged.runtime_resources.resources == (resource,)
    image.release_runtime_resources()
    for channel in channels:
        channel.release_runtime_resources()
    assert log == []
    merged.release_runtime_resources()
    assert log == ["channel-resource"]


def test_import_array_to_images_propagates_array_attached_resources_to_channels():
    log = []
    resource = _Releaseable(log, "reader-resource")
    data = da.from_array(np.ones((2, 3, 4), dtype=np.float32), chunks=(1, 2, 2))
    data._panseg_runtime_resources = [resource]
    images = _import_array_to_images(
        data,
        voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
        t_spacing=None,
        t_unit="s",
        stack_layout="CYX",
        slicing=None,
        image_name="imported",
        semantic_type="raw",
        source_file_name="source.tif",
    )
    assert isinstance(images, list) and len(images) == 2
    for image in images:
        assert image.runtime_resources.resources == (resource,)
    images[0].release_runtime_resources()
    assert log == []
    images[1].release_runtime_resources()
    assert log == ["reader-resource"]


def test_single_import_propagation_survives_normalization_view():
    log = []
    resource = _Releaseable(log, "normalized-resource")
    data = da.from_array(np.ones((3, 4, 4), dtype=np.float32), chunks=(1, 2, 2))
    data._panseg_runtime_resources = [resource]
    image = _import_array_to_images(
        data,
        voxel_size=VoxelSize(voxels_size=(1.0, 1.0, 1.0)),
        t_spacing=None,
        t_unit="s",
        stack_layout="ZYX",
        slicing=None,
        image_name="single",
        semantic_type="raw",
        source_file_name="source.tif",
    )
    assert isinstance(image, PanSegImage)
    assert image.runtime_resources.resources == (resource,)
    image.release_runtime_resources()
    assert log == ["normalized-resource"]


def test_runtime_resources_for_adapts_legacy_list_attr_for_layers():
    log = []
    resource = _Releaseable(log)
    holder = type("Layer", (), {})()
    holder._panseg_runtime_resources = [resource]
    resources = runtime_resources_for(holder)
    assert isinstance(resources, RuntimeResources)
    assert resources.resources == (resource,)
    resources.release()
    assert log == ["resource"]


def test_derive_restack_and_timepoint_accumulator_propagate_resources():
    from panseg.core.image import restack_timepoints
    from panseg.tasks.workflow_handler import _StreamingTimepointOutputAccumulator

    log = []
    resource = _Releaseable(log, "timepoint-resource")
    data = da.from_array(np.ones((2, 3, 4), dtype=np.float32), chunks=(1, 2, 2))
    data._panseg_runtime_resources = [resource]
    timeseries = PanSegImage(data, _props(layout="TYX", name="series"))
    assert timeseries.runtime_resources.resources == (resource,)

    first = timeseries.timepoint_view(0)
    second = timeseries.timepoint_view(1)
    restacked = restack_timepoints([first, second], t_spacing=1.0)
    assert restacked.runtime_resources.resources == (resource,)

    accumulator = _StreamingTimepointOutputAccumulator(
        "probe_task", {"input": timeseries}, shared_t_spacing=None
    )
    output = PanSegImage(
        da.from_array(np.zeros((3, 4), dtype=np.float32), chunks=(2, 2)),
        _props(layout="YX", name="out"),
    )
    output.attach_runtime_resource(resource)
    accumulator.add(0, output)
    finished = accumulator.finish()
    assert isinstance(finished, PanSegImage)
    assert finished.runtime_resources.resources == (resource,)

    timeseries.release_runtime_resources()
    first.release_runtime_resources()
    second.release_runtime_resources()
    restacked.release_runtime_resources()
    output.release_runtime_resources()
    finished.release_runtime_resources()
    accumulator._runtime_resources.release()
    assert log == ["timepoint-resource"]


def test_array_attach_propagation_with_multiple_resource_types():
    log = []
    owner_releases: list[str] = []
    owner = ResourceOwner(lambda: owner_releases.append("owner"))
    resource = _Releaseable(log, "releaseable")
    array = da.from_array(np.ones((2, 3, 4), dtype=np.float32), chunks=(1, 2, 2))
    array._panseg_runtime_resources = [owner, resource]
    image = PanSegImage(array, _props(layout="CYX", name="mixed"))
    channels = image.split_channels()
    image.release_runtime_resources()
    owner.release()
    assert owner_releases == []
    channels[0].release_runtime_resources()
    assert owner_releases == []
    assert log == []
    channels[1].release_runtime_resources()
    assert owner_releases == ["owner"]
    assert log == ["releaseable"]
