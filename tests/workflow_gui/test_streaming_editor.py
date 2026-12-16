import yaml

from panseg.workflow_gui.editor import Workflow_gui


def _save_config(gui, tmp_path):
    out_file = tmp_path / "saved_streaming_workflow.yaml"
    gui.save_b.native.click()
    gui.save.path.value = str(out_file)
    gui.save.call_button.native.click()
    with open(out_file) as file:
        return yaml.safe_load(file)


def test_workflow_editor_shows_streaming_checkbox_default_false(
    qtbot, workflow_yaml, tmp_path
):
    gui = Workflow_gui(config_path=workflow_yaml, run=False)
    qtbot.addWidget(gui.main_window.native)

    assert gui.widget_streaming.label == "Streaming"
    assert gui.widget_streaming.value is False

    # Legacy files without the setting stay unchanged when saved untouched.
    parsed_out = _save_config(gui, tmp_path)
    assert "streaming" not in parsed_out


def test_workflow_editor_can_enable_streaming_and_save(qtbot, workflow_yaml, tmp_path):
    gui = Workflow_gui(config_path=workflow_yaml, run=False)
    qtbot.addWidget(gui.main_window.native)

    gui.widget_streaming.value = True
    parsed_out = _save_config(gui, tmp_path)
    assert parsed_out["streaming"] is True


def test_workflow_editor_loads_and_edits_streaming_true(qtbot, workflow_yaml, tmp_path):
    config = yaml.safe_load(workflow_yaml.read_text())
    config["streaming"] = True
    streaming_file = tmp_path / "streaming_workflow.yaml"
    streaming_file.write_text(yaml.safe_dump(config))

    gui = Workflow_gui(config_path=streaming_file, run=False)
    qtbot.addWidget(gui.main_window.native)

    assert gui.widget_streaming.value is True
    parsed_out = _save_config(gui, tmp_path)
    assert parsed_out["streaming"] is True

    gui.widget_streaming.value = False
    parsed_out = _save_config(gui, tmp_path)
    assert parsed_out["streaming"] is False
