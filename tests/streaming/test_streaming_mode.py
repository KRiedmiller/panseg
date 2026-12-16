import sys
from pathlib import Path
from uuid import uuid4

import pytest
import yaml

from panseg.core.streaming import (
    StreamingCapability,
    StreamingUnsupportedError,
    WorkingSet,
    is_streaming,
)
from panseg.headless.headless import format_streaming_refusal, run_headless_workflow
from panseg.tasks import task_tracker
from panseg.tasks.workflow_handler import (
    DAG,
    NodeType,
    RunTimeInputSchema,
    Task,
    WorkflowHandler,
    workflow_handler,
)
from tests.conftest import write_still_tiff


@pytest.fixture(autouse=True)
def _clean_registry_dag_and_env(monkeypatch):
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)
    registry = workflow_handler.func_registry
    funcs = dict(registry._funcs)
    capabilities = dict(registry._streaming_capabilities)
    yield
    registry._funcs.clear()
    registry._funcs.update(funcs)
    registry._streaming_capabilities.clear()
    registry._streaming_capabilities.update(capabilities)
    workflow_handler.clean_dag()
    workflow_handler.set_streaming(False)


def _make_leaf_handler(streaming: bool) -> WorkflowHandler:
    dag = DAG(streaming=streaming)
    dag.inputs = {"export_directory": "/tmp"}
    dag.infos.inputs_schema["export_directory"] = RunTimeInputSchema(
        description="Output directory"
    )
    dag.list_tasks.append(
        Task(
            func="export_image_task",
            images_inputs={
                "image": "some_image",
                "export_directory": "export_directory",
            },
            parameters={"name_pattern": "{image_name}_export"},
            outputs=[],
            node_type=NodeType.LEAF,
        )
    )
    handler = WorkflowHandler()
    handler._dag = dag
    return handler


def test_workflow_yaml_streaming_roundtrip_and_legacy_default(tmp_path):
    resolved_path = tmp_path / "streaming.yaml"
    handler = _make_leaf_handler(streaming=True)
    handler.save_to_yaml(resolved_path)

    raw = yaml.safe_load(resolved_path.read_text())
    assert raw["streaming"] is True
    loaded = WorkflowHandler().from_yaml(resolved_path)
    assert loaded.dag.streaming is True

    legacy_path = tmp_path / "legacy.yaml"
    legacy_path.write_text("infos: {}\ninputs: {}\nlist_tasks: []\n")
    legacy = WorkflowHandler().from_yaml(legacy_path)
    assert legacy.dag.streaming is False

    eager_path = tmp_path / "eager.yaml"
    eager_path.write_text("infos: {}\ninputs: {}\nlist_tasks: []\nstreaming: false\n")
    eager = WorkflowHandler().from_yaml(eager_path)
    assert eager.dag.streaming is False


def test_runtime_budget_and_state_never_serialized(monkeypatch, tmp_path):
    monkeypatch.setenv("PANSEG_STREAMING_BUDGET_BYTES", "987654321")
    path = tmp_path / "workflow.yaml"
    _make_leaf_handler(streaming=True).save_to_yaml(path)

    text = path.read_text()
    config = yaml.safe_load(text)
    assert config["streaming"] is True
    assert "987654321" not in text
    assert "budget" not in text.lower()
    assert "available_memory" not in text
    assert "mode_context" not in text


def _write_headless_probe_config(
    path: Path,
    input_file: Path,
    tasks: list[dict],
    streaming: bool | None,
):
    config = {
        "infos": {
            "inputs_schema": {
                "input_path": {
                    "description": "Input file",
                    "required": True,
                    "is_input_file": True,
                }
            }
        },
        "inputs": {"input_path": str(input_file)},
        "list_tasks": tasks,
    }
    if streaming is not None:
        config["streaming"] = streaming
    path.write_text(yaml.safe_dump(config))
    return path


def _task_entry(func: str) -> dict:
    return {
        "func": func,
        "id": str(uuid4()),
        "images_inputs": {"input_path": "input_path"},
        "parameters": {},
        "outputs": [],
        "node_type": "root",
        "skip": False,
    }


def test_headless_replay_uses_workflow_streaming_setting(tmp_path):
    calls = []

    @task_tracker(
        is_root=True,
        stack_level=True,
        streaming=StreamingCapability(check=lambda kwargs: WorkingSet()),
    )
    def probe_headless_streaming_task(input_path) -> None:
        calls.append(is_streaming())

    input_file = write_still_tiff(tmp_path / "input.tiff", (4, 4), 1)
    task = _task_entry("probe_headless_streaming_task")

    streaming_path = _write_headless_probe_config(
        tmp_path / "streaming.yaml", input_file, [task], streaming=True
    )
    run_headless_workflow(streaming_path)
    assert calls == [True]

    calls.clear()
    absent_path = _write_headless_probe_config(
        tmp_path / "absent.yaml", input_file, [task], streaming=None
    )
    run_headless_workflow(absent_path)
    assert calls == [False]

    calls.clear()
    false_path = _write_headless_probe_config(
        tmp_path / "false.yaml", input_file, [task], streaming=False
    )
    run_headless_workflow(false_path)
    assert calls == [False]


def test_headless_has_no_separate_workflow_preflight(tmp_path):
    calls = []

    @task_tracker(
        is_root=True,
        stack_level=True,
        streaming=StreamingCapability(check=lambda kwargs: WorkingSet()),
    )
    def probe_first_headless_task(input_path) -> None:
        calls.append("first")

    @task_tracker(is_root=True, stack_level=True)
    def probe_second_headless_task(input_path) -> None:
        calls.append("second")

    input_file = write_still_tiff(tmp_path / "input.tiff", (4, 4), 1)
    workflow_path = _write_headless_probe_config(
        tmp_path / "workflow.yaml",
        input_file,
        [
            _task_entry("probe_first_headless_task"),
            _task_entry("probe_second_headless_task"),
        ],
        streaming=True,
    )

    with pytest.raises(StreamingUnsupportedError) as exc_info:
        run_headless_workflow(workflow_path)

    assert exc_info.value.task_name == "probe_second_headless_task"
    assert exc_info.value.reason
    assert calls == ["first"]


def test_cli_formats_streaming_refusal(monkeypatch, capsys):
    from panseg import run_panseg

    def refuse(path):
        raise StreamingUnsupportedError("probe_task", "unsupported parameter")

    monkeypatch.setattr(run_panseg, "check_version", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_panseg, "launch_workflow_headless", refuse)
    monkeypatch.setattr(sys, "argv", ["panseg", "--config", "dummy.yaml"])

    with pytest.raises(SystemExit) as exit_info:
        run_panseg.main()

    assert exit_info.value.code == 1
    stderr = capsys.readouterr().err
    assert "probe_task" in stderr
    assert "unsupported parameter" in stderr
    assert "probe_task" in format_streaming_refusal(
        StreamingUnsupportedError("probe_task", "unsupported parameter")
    )
