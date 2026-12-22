"""Settings backup and restore (D102): what goes in, what never does, and all or nothing.

A backup is a file somebody hands the server, so most of this is about refusing
one: paths in the zip, oversized entries, damage, a newer schema.
"""

from __future__ import annotations

import asyncio
import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import studioforge.__main__ as entry
from studioforge.config import Config
from studioforge.core import backup as backups
from studioforge.db import SCHEMA_VERSION, Database
from tests.unit.native_stub import StubChild, build_app, instance, record

pytestmark = pytest.mark.usefixtures("restore_logging")

CHAT = "vendor/chat-Q4_K_M"
GONE = "vendor/gone-Q4_K_M"
LOOPBACK = ("127.0.0.1", 50000)
LAN = ("192.168.1.50", 50000)
API_KEY = "sk-fixture-api-key-0123456789"  # scrub-ok: fixture
PIN = "87654321"  # scrub-ok: fixture
HF_TOKEN = "hf_fixturefixturefixturefixture"  # scrub-ok: fixture


def make_config(data: Path, **overrides: Any) -> Config:
    config = Config(
        data_dir=data,
        models={"dir": data.parent / "models"},
        logging={"level": "ERROR"},
        **overrides,
    )
    config.ensure_dirs()
    # Not load_config: SF_DATA_DIR would move every install to the same place.
    config.source_path = config.save(data / "config.yaml")
    return config


def make_db(config: Config) -> Database:
    database = Database(config.db_path)
    database.migrate()
    return database


def fill(db: Database) -> None:
    db.save_model_settings(CHAT, {"ctx_size": 4096, "pinned": False})
    db.save_model_settings(GONE, {"ctx_size": 2048, "extra_flags": f"--x {HF_TOKEN}"})
    db.save_virtual_model(
        "persona", CHAT, "Persona", [], preset={"system_prompt": "Be brief.", "temperature": 0.1}
    )
    db.save_benchmark(CHAT, {"tps": 12.5})


@pytest.fixture
def install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Config, Database]:
    monkeypatch.setenv("SF_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SF_GPU_PROBE", "null")
    config = make_config(
        tmp_path / "data",
        server={"api_key": API_KEY},
        mcp={"pin": PIN},
        hf={"token": HF_TOKEN},
        tenants={"registry": [{"name": "speech", "health_url": "http://127.0.0.1:1/h"}]},
    )
    db = make_db(config)
    fill(db)
    return config, db


def entries(payload: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def rezip(files: dict[str, bytes], *, resign: bool = True) -> bytes:
    """A zip of ``files``, with the manifest's checksums redone to match."""
    import hashlib

    files = dict(files)
    if resign and "manifest.json" in files:
        manifest = json.loads(files["manifest.json"])
        manifest["entries"] = [
            {"name": n, "bytes": len(p), "sha256": hashlib.sha256(p).hexdigest()}
            for n, p in files.items()
            if n != "manifest.json"
        ]
        files["manifest.json"] = json.dumps(manifest).encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in files.items():
            archive.writestr(name, payload)
    return buffer.getvalue()


def restore(config: Config, db: Database, payload: bytes, **kwargs: Any) -> dict[str, Any]:
    plan = backups.plan_restore(backups.read_backup(payload), config, db, **kwargs)
    return backups.apply_restore(plan, config, db)


def on_disk(config: Config) -> dict[str, Any]:
    return dict(yaml.safe_load(config.config_path.read_text(encoding="utf-8")))


# --- what goes in ------------------------------------------------------------


def test_the_zip_has_a_manifest_and_no_secret_lease_or_tenant(
    install: tuple[Config, Database],
) -> None:
    config, db = install
    files = entries(backups.create_backup(config, db))
    manifest = json.loads(files["manifest.json"])
    assert manifest["schema_version"] == SCHEMA_VERSION and manifest["secrets_included"] is False
    assert any("server.api_key" in item for item in manifest["excluded"])
    assert {e["name"] for e in manifest["entries"]} == set(files) - {"manifest.json"}
    everything = b"".join(files.values())
    for secret in (API_KEY, PIN, HF_TOKEN):
        assert secret.encode() not in everything
    saved = yaml.safe_load(files["config.yaml"])
    assert "tenants" not in saved and "api_key" not in saved["server"]
    assert "pin" not in saved["mcp"] and "token" not in saved["hf"]


def test_a_stored_row_nothing_can_read_is_left_out_so_the_backup_still_restores(
    install: tuple[Config, Database],
) -> None:
    config, db = install
    db.save_model_settings("vendor/broken-Q4", {"ctx_size": -5})
    payload = backups.create_backup(config, db)
    read = backups.read_backup(payload)
    assert "vendor/broken-Q4" not in read.settings and CHAT in read.settings
    assert read.manifest["skipped_invalid"] == ["settings of vendor/broken-Q4"]


# --- round trip ----------------------------------------------------------------


def test_a_restore_brings_everything_back_and_keeps_the_secrets(
    install: tuple[Config, Database], tmp_path: Path
) -> None:
    config, db = install
    payload = backups.create_backup(config, db)

    other = make_config(tmp_path / "other", server={"api_key": "sk-other-install-key-000000"})
    target = make_db(other)
    result = restore(other, target, payload)
    assert result["applied"] and Path(result["auto_backup"]).is_file()
    assert target.all_model_settings()[CHAT]["ctx_size"] == 4096
    [virtual] = target.list_virtual_models()
    assert virtual["preset"]["system_prompt"] == "Be brief."
    assert len(target.list_benchmarks()) == 1
    saved = on_disk(other)
    assert saved["models"]["dir"] == str(config.models.dir)
    assert saved["server"]["api_key"] == "sk-other-install-key-000000"
    assert saved["tenants"]["registry"] == []

    # Restoring again changes nothing and does not duplicate the benchmarks.
    again = restore(other, target, payload)
    assert again["nothing_to_change"] and not again["applied"]
    assert len(target.list_benchmarks()) == 1


def test_the_dry_run_lists_what_would_change_and_writes_nothing(
    install: tuple[Config, Database],
) -> None:
    config, db = install
    payload = backups.create_backup(config, db)
    db.save_model_settings(CHAT, {"ctx_size": 8192})
    db.save_model_settings("vendor/new-Q4", {"ctx_size": 1024})
    config.server.port = 4321
    config.save()
    before = config.config_path.read_bytes()

    plan = backups.plan_restore(backups.read_backup(payload), config, db)
    changes = plan.to_dict()["changes"]
    assert changes["config"] == [{"key": "server.port", "from": 4321, "to": 1234}]
    assert changes["model_settings"]["changed"] == [CHAT]
    assert changes["model_settings"]["fields"][CHAT] == ["ctx_size"]
    assert changes["model_settings"]["kept"] == ["vendor/new-Q4"]
    assert plan.needs_restart == ["server.port"]
    assert config.config_path.read_bytes() == before
    assert db.all_model_settings()[CHAT]["ctx_size"] == 8192


def test_replace_removes_what_the_backup_does_not_have_and_merge_keeps_it(
    install: tuple[Config, Database],
) -> None:
    config, db = install
    payload = backups.create_backup(config, db)
    db.save_model_settings("vendor/new-Q4", {"ctx_size": 1024})
    db.save_virtual_model("extra", CHAT, "Extra", [])
    assert not restore(config, db, payload)["applied"]
    result = restore(config, db, payload, mode="replace")
    assert result["changes"]["model_settings"]["removed"] == ["vendor/new-Q4"]
    assert "vendor/new-Q4" not in db.all_model_settings()
    assert [v["id"] for v in db.list_virtual_models()] == ["persona"]
    # The automatic backup still has them.
    undo = backups.read_backup(Path(result["auto_backup"]).read_bytes())
    assert "vendor/new-Q4" in undo.settings and "extra" in undo.virtual


def test_a_restore_that_cannot_write_the_config_changes_nothing(
    install: tuple[Config, Database], monkeypatch: pytest.MonkeyPatch
) -> None:
    config, db = install
    payload = backups.create_backup(config, db)
    db.save_model_settings(CHAT, {"ctx_size": 8192})
    config.server.port = 4321
    config.save()
    before = config.config_path.read_bytes()

    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk full")

    plan = backups.plan_restore(backups.read_backup(payload), config, db)
    with monkeypatch.context() as patch:
        patch.setattr(Config, "save", fail)
        with pytest.raises(OSError, match="disk full"):
            backups.apply_restore(plan, config, db)
    assert db.all_model_settings()[CHAT]["ctx_size"] == 8192
    assert config.config_path.read_bytes() == before


def test_only_the_newest_automatic_backups_are_kept(
    install: tuple[Config, Database], monkeypatch: pytest.MonkeyPatch
) -> None:
    config, db = install
    monkeypatch.setattr(backups, "AUTO_BACKUPS_KEPT", 3)
    for _ in range(5):
        backups._auto_backup(config, db)
    assert len(list((config.data_dir / "backups").glob("pre-restore-*.zip"))) == 3


# --- refusing a bad file -----------------------------------------------------


def refused(payload: bytes) -> str:
    with pytest.raises(backups.BackupError) as caught:
        backups.read_backup(payload)
    return caught.value.message


@pytest.mark.parametrize(
    "name", ["../config.yaml", "..\\evil", "/etc/passwd", "C:/x", "extra.txt", "sub/config.yaml"]
)
def test_any_other_entry_name_is_refused(install: tuple[Config, Database], name: str) -> None:
    files = entries(backups.create_backup(*install))
    files.pop("benchmarks.json")
    files[name] = b"x"
    assert "unexpected entry" in refused(rezip(files))


def test_an_entry_that_decompresses_too_large_is_refused(
    install: tuple[Config, Database], monkeypatch: pytest.MonkeyPatch
) -> None:
    files = entries(backups.create_backup(*install))
    files["config.yaml"] = b"#" * (backups.ENTRY_LIMITS["config.yaml"] + 1)
    payload = rezip(files)
    assert len(payload) < 100_000  # a bomb is small on the wire
    assert "larger than" in refused(payload)


def test_an_upload_over_the_total_limit_is_refused() -> None:
    assert "larger than" in refused(b"0" * (backups.MAX_ARCHIVE_BYTES + 1))


def test_damage_and_nonsense_are_refused(install: tuple[Config, Database]) -> None:
    good = backups.create_backup(*install)
    files = entries(good)
    assert "not a readable zip" in refused(b"not a zip at all")
    assert "no manifest" in refused(rezip({"config.yaml": b"{}"}))
    files["config.yaml"] += b"\n# edited"
    assert "checksum" in refused(rezip(files, resign=False))
    del files["benchmarks.json"]
    assert "do not list the same files" in refused(rezip(files))


@pytest.mark.parametrize(("key", "value"), [("schema_version", 999), ("format_version", 9)])
def test_a_backup_from_a_newer_build_is_refused(
    install: tuple[Config, Database], key: str, value: int
) -> None:
    files = entries(backups.create_backup(*install))
    manifest = json.loads(files["manifest.json"])
    manifest[key] = value
    files["manifest.json"] = json.dumps(manifest).encode()
    with pytest.raises(backups.BackupError) as caught:
        backups.read_backup(rezip(files))
    assert caught.value.code == "backup_too_new"


@pytest.mark.parametrize(
    ("name", "content", "expected"),
    [
        ("model_settings.json", b'[{"model_id": "a", "settings": {"ctx_size": -1}}]', "ctx_size"),
        ("model_settings.json", b"{}", "does not hold"),
        ("virtual_models.json", b'[{"id": "x"}]', "item 0"),
        ("benchmarks.json", b'[{"model_id": "a", "ts": 1, "report_json": "no"}]', "item 0"),
        ("config.yaml", b"a: &x [1]\nb: *x\n", "aliases"),
        ("config.yaml", b"- 1\n", "mapping"),
    ],
)
def test_a_bad_value_refuses_the_whole_backup(
    install: tuple[Config, Database], name: str, content: bytes, expected: str
) -> None:
    files = entries(backups.create_backup(*install))
    files[name] = content
    assert expected in refused(rezip(files))


def test_a_config_value_this_install_refuses_stops_the_plan(
    install: tuple[Config, Database],
) -> None:
    config, db = install
    files = entries(backups.create_backup(config, db))
    saved = yaml.safe_load(files["config.yaml"])
    saved["server"]["port"] = 99999
    saved["server"]["api_key"] = "sk-injected-key-from-a-file-000"  # scrub-ok: fixture
    files["config.yaml"] = yaml.safe_dump(saved).encode()
    with pytest.raises(backups.BackupError, match=r"server\.port"):
        backups.plan_restore(backups.read_backup(rezip(files)), config, db)


def test_secrets_and_unknown_keys_in_a_file_are_ignored_with_a_note(
    install: tuple[Config, Database],
) -> None:
    config, db = install
    files = entries(backups.create_backup(config, db))
    saved = yaml.safe_load(files["config.yaml"])
    saved["server"]["api_key"] = "sk-injected-key-from-a-file-000"  # scrub-ok: fixture
    saved["server"]["from_the_future"] = 1
    saved["tenants"] = {"registry": []}
    files["config.yaml"] = yaml.safe_dump(saved).encode()
    result = restore(config, db, rezip(files))
    assert result["nothing_to_change"]
    notes = " ".join(result["warnings"])
    assert "server.api_key" in notes and "server.from_the_future" in notes and "tenants" in notes


def test_the_dry_run_flags_a_download_source_change_and_a_missing_certificate(
    install: tuple[Config, Database],
) -> None:
    config, db = install
    files = entries(backups.create_backup(config, db))
    saved = yaml.safe_load(files["config.yaml"])
    saved["engine"]["repo"] = "someone/else"
    saved["server"]["tls"] = {"mode": "cert", "cert_file": "/no/c.pem", "key_file": "/no/k.pem"}
    files["config.yaml"] = yaml.safe_dump(saved).encode()
    # Whose programs this server runs is decided on its own machine only (D98).
    with pytest.raises(backups.BackupError, match=r"engine\.repo"):
        backups.plan_restore(backups.read_backup(rezip(files)), config, db)
    plan = backups.plan_restore(backups.read_backup(rezip(files)), config, db, local_admin=True)
    notes = " ".join(plan.warnings)
    assert "engine.repo changes where programs are downloaded from: someone/else" in notes
    assert "server.tls.cert_file" in notes and "will not start" in notes


def test_a_restore_cannot_expose_an_open_install_to_the_network(tmp_path: Path) -> None:
    config = make_config(tmp_path / "data")
    db = make_db(config)
    files = entries(backups.create_backup(config, db))
    saved = yaml.safe_load(files["config.yaml"])
    saved["server"]["host"] = "0.0.0.0"
    files["config.yaml"] = yaml.safe_dump(saved).encode()
    with pytest.raises(backups.BackupError) as caught:
        backups.plan_restore(backups.read_backup(rezip(files)), config, db)
    assert caught.value.code == "auth_required_for_remote_bind"


# --- API -----------------------------------------------------------------------


@pytest.fixture()
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    child = StubChild().install(monkeypatch)
    return build_app(tmp_path, [record(CHAT)], [instance(CHAT)], child)


ZIP = {"Content-Type": "application/zip"}


def test_the_api_creates_inspects_and_restores(app: Any) -> None:
    db = app.state.db
    db.save_model_settings(CHAT, {"ctx_size": 4096})
    with TestClient(app, client=LOOPBACK) as client:
        made = client.post("/api/backup")
        assert made.status_code == 200 and made.headers["content-type"] == "application/zip"
        db.save_model_settings(CHAT, {"ctx_size": 8192})

        seen = client.post("/api/backup/inspect", content=made.content, headers=ZIP).json()
        assert seen["changes"]["model_settings"]["changed"] == [CHAT] and not seen["applied"]
        assert seen["needs_reload"] == [CHAT]  # it is loaded with the old settings

        dry = client.post("/api/backup/restore", content=made.content, headers=ZIP).json()
        assert not dry["applied"] and db.all_model_settings()[CHAT]["ctx_size"] == 8192

        done = client.post(
            "/api/backup/restore?confirm=true", content=made.content, headers=ZIP
        ).json()
        assert done["applied"] and db.all_model_settings()[CHAT]["ctx_size"] == 4096
        bad = client.post("/api/backup/restore?confirm=true", content=b"junk", headers=ZIP)
        assert bad.status_code == 400 and bad.json()["error"]["code"] == "invalid_backup"


def test_a_restore_waits_for_a_benchmark_and_warns_about_refused_flags(
    app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse(*_args: Any, **_kwargs: Any) -> list[str]:
        return ["--bogus is not a flag"]

    monkeypatch.setattr(app.state.engine_manager, "validate_extra_flags", refuse)
    db = app.state.db
    db.save_model_settings(CHAT, {"extra_flags": "--bogus"})
    with TestClient(app, client=LOOPBACK) as client:
        payload = client.post("/api/backup").content
        db.save_model_settings(CHAT, {"ctx_size": 8192})
        app.state.benchmarker = SimpleNamespace(benchmarking=CHAT)
        url = "/api/backup/restore?confirm=true"
        blocked = client.post(url, content=payload, headers=ZIP)
        assert blocked.status_code == 400
        assert blocked.json()["error"]["code"] == "model_benchmarking"
        app.state.benchmarker = None
        done = client.post(url, content=payload, headers=ZIP).json()
    assert done["applied"]
    assert any("--bogus is not a flag" in note for note in done["warnings"])


def test_the_api_needs_an_operator(app: Any) -> None:
    accounts = app.state.accounts
    paths = ("/api/backup", "/api/backup/inspect", "/api/backup/restore?confirm=true")
    with TestClient(app, client=LAN) as client:
        for path in paths:
            response = client.post(path, content=b"x", headers=ZIP)
            assert response.status_code == 403, path  # an open install, another machine
        inference = accounts.create_key("bot", "inference")[1]
        admin = accounts.create_key("boss", "admin")[1]
        headers = {"Authorization": f"Bearer {inference}"}
        assert client.post("/api/backup", headers=headers).status_code == 403
        headers = {"Authorization": f"Bearer {admin}"}
        assert client.post("/api/backup", headers=headers).status_code == 200


# --- CLI -----------------------------------------------------------------------


def test_the_cli_round_trip_with_no_server(
    install: tuple[Config, Database], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studioforge.cli_client import LocalClient

    monkeypatch.setattr(LocalClient, "is_up", lambda _self: False)
    config, db = install
    archive = tmp_path / "b.zip"
    runner = CliRunner()
    made = runner.invoke(entry.app, ["backup", "create", "--output", str(archive)])
    assert made.exit_code == 0, made.output
    refused_overwrite = runner.invoke(entry.app, ["backup", "create", "--output", str(archive)])
    assert refused_overwrite.exit_code == 1

    db.save_model_settings(CHAT, {"ctx_size": 8192})
    seen = runner.invoke(entry.app, ["backup", "inspect", str(archive)])
    assert seen.exit_code == 0 and f"changed: settings of {CHAT} (ctx_size)" in seen.output
    unasked = runner.invoke(entry.app, ["backup", "restore", str(archive)])
    assert unasked.exit_code == 3, unasked.output  # no terminal to ask on
    assert db.all_model_settings()[CHAT]["ctx_size"] == 8192
    done = runner.invoke(entry.app, ["backup", "restore", str(archive), "--yes"])
    assert done.exit_code == 0, done.output
    assert "Restored." in done.output and db.all_model_settings()[CHAT]["ctx_size"] == 4096
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"junk")
    failed = runner.invoke(entry.app, ["backup", "inspect", str(bad)])
    assert failed.exit_code == 1 and "not a readable zip" in failed.output


def test_a_secret_pasted_into_a_setting_is_not_replaced_by_the_placeholder(
    install: tuple[Config, Database], tmp_path: Path
) -> None:
    config, db = install
    payload = backups.create_backup(config, db)
    db.save_model_settings(GONE, {"ctx_size": 1, "extra_flags": f"--x {HF_TOKEN}"})
    restore(config, db, payload)
    assert db.all_model_settings()[GONE] == {"ctx_size": 2048, "extra_flags": f"--x {HF_TOKEN}"}

    fresh = make_config(tmp_path / "fresh")
    target = make_db(fresh)
    result = restore(fresh, target, payload)
    assert target.all_model_settings()[GONE] == {"ctx_size": 2048}
    assert any("extra_flags held a secret" in note for note in result["warnings"])


# --- panel ---------------------------------------------------------------------


def test_the_panel_makes_previews_and_restores(app: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from studioforge.gui.tabs import backup_panel

    for name in ("require_local_admin", "audit_panel"):
        monkeypatch.setattr(backup_panel, name, lambda *_a, **_k: None)
    monkeypatch.setattr(backup_panel, "viewer_is_local_admin", lambda _ctx: True)
    ctx = SimpleNamespace(config=app.state.config, api_state=app.state)
    db = app.state.db

    async def walk() -> None:
        db.save_model_settings(CHAT, {"ctx_size": 4096})
        name, payload = await backup_panel.make_backup(ctx)
        assert name.endswith(".zip")
        db.save_model_settings(CHAT, {"ctx_size": 8192})
        plan = await backup_panel.preview_restore(ctx, payload, replace=False)
        assert f"changed: settings of {CHAT} (ctx_size)" in backups.plan_to_text(plan.to_dict())
        assert (await backup_panel.apply_backup(ctx, payload, replace=False))["applied"]

    asyncio.run(walk())
    assert db.all_model_settings()[CHAT]["ctx_size"] == 4096
