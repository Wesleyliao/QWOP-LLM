import json

from qwop_llm.config import Config
from qwop_llm.recorder import Recorder


def test_write_config_never_persists_api_key(tmp_path):
    recorder = Recorder(
        Config(runs_dir=tmp_path, api_key="secret-test-key"),
        run_id="test-run",
    )

    recorder.write_config(recorder.config)

    payload = json.loads((recorder.run_dir / "config.json").read_text())
    assert payload["api_key"] == "<redacted>"
    assert "secret-test-key" not in (recorder.run_dir / "config.json").read_text()


def test_run_directory_collision_reserves_a_new_id(tmp_path):
    config = Config(runs_dir=tmp_path)

    first = Recorder(config, run_id="same-second")
    second = Recorder(config, run_id="same-second")

    assert first.run_id == "same-second"
    assert second.run_id == "same-second-001"
    assert first.run_dir != second.run_dir
    assert first.run_dir.is_dir() and second.run_dir.is_dir()
