"""What a person is told when ``config.yaml`` is wrong (D102).

The key, the value found, what is allowed and the line; a "did you mean" for a
key nothing reads; no secret ever repeated; and the two ways a save could lose
settings (a section-shaped PATCH, a good ``.bak`` overwritten by an empty file).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

import studioforge.__main__ as entry
from studioforge.config import (
    Config,
    apply_live,
    apply_overrides,
    check_config_file,
    load_config,
    restart_required_for,
)
from studioforge.config_explain import suggest_key
from studioforge.errors import ConfigError

pytestmark = pytest.mark.usefixtures("restore_logging")

SECRET = "sk-very-secret-value-0123456789"  # scrub-ok: fixture


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "data"
    path.mkdir()
    monkeypatch.setenv("SF_DATA_DIR", str(path))
    monkeypatch.setenv("SF_GPU_PROBE", "null")
    return path


def write(data: Path, text: str) -> Path:
    path = data / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def refused(path: Path) -> str:
    with pytest.raises(ConfigError) as caught:
        load_config(path)
    return caught.value.message


def test_a_bad_value_names_the_key_the_value_the_rule_and_the_line(data: Path) -> None:
    path = write(data, "server:\n  host: 127.0.0.1\n  port: 99999\n")
    message = refused(path)
    assert "server.port:" in message and "got 99999" in message
    assert "allowed: int, >= 1, <= 65535" in message and "line 3" in message
    assert "pydantic.dev" not in message and "input_value" not in message
    [(key, reason)] = check_config_file(path).problems
    assert key == "server.port" and "line 3" in reason


def test_a_choice_lists_the_choices(data: Path) -> None:
    message = refused(write(data, "logging:\n  level: LOUD\n"))
    assert "got 'LOUD'" in message and "'DEBUG', 'INFO'" in message


def test_a_value_with_two_accepted_types_is_one_problem(data: Path) -> None:
    path = write(data, "models:\n  default_parallel: many\n")
    [(key, reason)] = check_config_file(path).problems
    assert key == "models.default_parallel" and "got 'many'" in reason and "line 2" in reason


def test_a_bad_item_in_a_list_says_which(data: Path) -> None:
    path = write(data, "planner:\n  excluded_devices:\n    - 0\n    - two\n")
    [(key, reason)] = check_config_file(path).problems
    assert key == "planner.excluded_devices.1" and "line 4" in reason


def test_a_secret_is_never_repeated(data: Path) -> None:
    for text in (
        f"server:\n  api_key: [{SECRET}]\n",
        f"mcp:\n  pin: [{SECRET}]\n",
        f"server: {SECRET}\n",
        f"hf:\n  token: {{a: {SECRET}}}\n",
    ):
        message = refused(write(data, text))
        assert SECRET not in message, text


def test_a_yaml_mistake_says_where(data: Path) -> None:
    path = write(data, "server:\n  host: 127.0.0.1\n   port: 1234\n")
    message = refused(path)
    assert "not valid YAML: line 3, column" in message
    assert "line 3" in check_config_file(path).problems[0][1]


def test_a_file_saved_as_utf16_is_explained_not_a_traceback(data: Path) -> None:
    path = data / "config.yaml"
    path.write_bytes("server:\n  port: 1234\n".encode("utf-16"))
    assert "not UTF-8" in refused(path)
    assert "not UTF-8" in check_config_file(path).problems[0][1]


@pytest.mark.parametrize(
    ("typo", "meant"),
    [
        ("server.api_kye", "server.api_key"),
        ("planer", "planner"),
        ("models.defualt_ctx", "models.default_ctx"),
        ("default_ctx", "models.default_ctx"),
        ("server.tls.moed", "server.tls.mode"),
    ],
)
def test_a_mistyped_key_suggests_the_real_one(typo: str, meant: str) -> None:
    assert suggest_key(typo) == meant


def test_unknown_and_repeated_keys_are_warnings_not_failures(data: Path) -> None:
    path = write(
        data,
        "server:\n  port: 4000\n  prot: 1\n  tls:\n    moed: off\nserver:\n  prot: 2\n",
    )
    result = check_config_file(path)
    assert result.ok
    warned = dict(result.warnings)
    assert "did you mean server.port?" in warned["server.prot"]
    assert "line 6" in warned["server"]
    load_config(path)  # still starts


def test_the_cli_prints_the_warnings_and_still_passes(data: Path) -> None:
    write(data, "models:\n  defualt_ctx: 4096\n")
    result = CliRunner().invoke(entry.app, ["config", "check"])
    assert result.exit_code == 0, result.output
    assert "did you mean models.default_ctx?" in result.output and "OK" in result.output


def test_an_emptied_section_means_the_defaults(data: Path) -> None:
    path = write(data, "server:\n  # port: 1\nmodels:\n  extra_dirs:\n  default_model:\n")
    config = load_config(path)
    assert config.server.port == 1234 and config.models.extra_dirs == []
    assert check_config_file(path).ok


# --- saving -------------------------------------------------------------------


def test_an_update_with_an_unknown_key_suggests_one(data: Path) -> None:
    config = Config(data_dir=data)
    for updates in ({"server.prot": 1}, {"server": {"prot": 1}}):
        with pytest.raises(ConfigError) as caught:
            apply_overrides(config, updates)
        assert "unknown config key: server.prot (did you mean server.port?)" in str(caught.value)


def test_a_section_shaped_update_keeps_the_keys_it_does_not_name(data: Path) -> None:
    config = Config(data_dir=data, server={"api_key": SECRET, "tls": {"mode": "self_signed"}})
    updated = apply_overrides(config, {"server": {"port": 4321, "tls": {"mode": "off"}}})
    assert (updated.server.port, updated.server.api_key) == (4321, SECRET)
    assert updated.server.tls.mode == "off"
    # A map that is a value is still replaced whole.
    tiers = apply_overrides(config, {"models": {"ttl_by_priority": {1: 5}}})
    assert tiers.models.ttl_by_priority == {1: 5}


def test_restart_is_reported_however_the_change_is_spelled(data: Path) -> None:
    before = Config(data_dir=data)
    after = apply_overrides(
        before,
        {
            "server": {"port": 4321, "request_timeout_s": 5},
            "leases": {"vacate_timeout_s": 7},
            "monitor.interval_s": 60,
            "logging.level": "DEBUG",
        },
    )
    assert restart_required_for(before.to_yaml_dict(), after.to_yaml_dict()) == [
        "leases.vacate_timeout_s",
        "logging.level",
        "server.port",
    ]
    live = Config(data_dir=data)
    apply_live(live, after)
    assert live.monitor.interval_s == 60  # it used to need a restart nobody was told about


def test_save_keeps_the_last_good_file_when_the_current_one_is_broken(data: Path) -> None:
    config = Config(data_dir=data, server={"port": 4000})
    path = config.save(data / "config.yaml")
    config.server.port = 4001
    config.save(path)
    backup = path.with_name("config.yaml.bak")
    assert yaml.safe_load(backup.read_text(encoding="utf-8"))["server"]["port"] == 4000

    path.write_text("server:\n  port: [\n", encoding="utf-8")  # a half-finished hand edit
    config.save(path)
    assert yaml.safe_load(backup.read_text(encoding="utf-8"))["server"]["port"] == 4000
    assert "port: [" in path.with_name("config.yaml.broken").read_text(encoding="utf-8")


def test_an_emptied_config_does_not_destroy_the_backup_on_first_run(data: Path) -> None:
    good = Config(data_dir=data, server={"port": 4000})
    path = good.save(data / "config.yaml")
    good.save(path)
    backup = path.with_name("config.yaml.bak")
    path.write_text("", encoding="utf-8")  # a crash left a zero-length file
    load_config(path, create=True)
    assert yaml.safe_load(backup.read_text(encoding="utf-8"))["server"]["port"] == 4000


def test_a_second_save_does_not_undo_a_change_still_waiting_for_a_restart(data: Path) -> None:
    """Changing the port and then anything else used to write the old port back."""
    running = Config(data_dir=data)
    running.save()
    for updates in ({"server.port": 4321}, {"gui.port": 4322}, {"models.default_ctx": 4096}):
        updated = apply_overrides(running, updates)
        updated.save()
        apply_live(running, updated)
    saved = load_config(data / "config.yaml")
    assert (saved.server.port, saved.gui.port, saved.models.default_ctx) == (4321, 4322, 4096)
