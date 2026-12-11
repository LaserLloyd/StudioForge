"""D93 security hardening: what a download fetches, what a model file proves, what a load reads.

* the vision projector is fetched only when asked, and ``revision`` pins the
  commit every file comes from (validated strictly, carried on the row,
  surviving a restart, used for the file URL);
* ``GET /api/models`` reports ``file_integrity`` per model file from the
  completed download rows;
* a download queue must leave a free-space floor;
* an embedded chat template over the cap refuses the load (no child);
* the GGUF reader's caps are tighter and an over-cap file is a clean refusal;
* override templates are parsed in Jinja's immutable sandbox.

Nothing here touches huggingface.co: every HF call goes to the local fake server
from ``test_downloader``, or is refused before any request is made.
"""

from __future__ import annotations

import hashlib
import os
import struct
import threading
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from studioforge.config import Config
from studioforge.core.downloader import (
    Downloader,
    completed_download_index,
    download_floor_bytes,
    file_integrity,
)
from studioforge.core.hf_search import (
    GgufRepoInfo,
    HfSearch,
    LogicalDownload,
    _repo_from_payload,
    file_url,
    validate_revision,
)
from studioforge.db import Database
from studioforge.errors import BadRequestError
from tests.unit.test_downloader import (
    REPO,
    ServerState,
    blob,
    finfo,
    make_downloader,
    wait_group,
)

SHA = "0123456789abcdef0123456789abcdef01234567"
GIB = 1024**3


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config(
        data_dir=tmp_path / "data",
        models={"dir": tmp_path / "models"},
        hf={"max_concurrent_downloads": 4, "chunk_bytes": 16 * 1024},
    )


@pytest.fixture
def db(tmp_path: Path) -> Any:
    database = Database(tmp_path / "registry.sqlite3")
    database.migrate()
    try:
        yield database
    finally:
        database.close()


@pytest.fixture
def hf_server() -> Any:
    from tests.unit.test_downloader import _Handler, _Server

    state = ServerState()
    server = _Server(("127.0.0.1", 0), _Handler)
    server.state = state
    state.endpoint = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# ---------------------------------------------------------------------------
# revision: validation, listing, URL, row
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "expected"),
    [(None, None), ("", None), ("  ", None), ("main", "main"), (SHA, SHA), (SHA.upper(), SHA)],
)
def test_a_revision_is_a_full_commit_or_main(given: Any, expected: Any) -> None:
    assert validate_revision(given) == expected


@pytest.mark.parametrize(
    "given",
    ["dev", "v1.0", SHA[:7], SHA + "0", "../main", "refs/pr/1", "main/../x", 40, "g" * 40],
)
def test_anything_else_is_refused_as_invalid_revision(given: Any) -> None:
    with pytest.raises(BadRequestError) as excinfo:
        validate_revision(given)
    assert excinfo.value.code == "invalid_revision" and excinfo.value.param == "revision"


def test_the_file_url_carries_the_revision() -> None:
    url = file_url(REPO, "m-Q8_0.gguf", endpoint="http://hf.test", revision=SHA)
    assert f"/resolve/{SHA}/m-Q8_0.gguf" in url


def test_the_listing_commit_is_recorded_on_every_option() -> None:
    sibling = {"rfilename": "m-Q8_0.gguf", "lfs": {"size": 10, "oid": "a" * 64}}
    repo = _repo_from_payload({"id": REPO, "sha": SHA.upper(), "siblings": [sibling]})
    assert repo.sha == SHA
    assert [o.revision for o in repo.logical_models()] == [SHA]
    junk = _repo_from_payload({"id": REPO, "sha": "not-a-sha", "siblings": [sibling]})
    assert junk.sha is None and junk.logical_models()[0].revision is None


async def test_repo_info_reads_the_listing_at_the_pinned_commit(
    config: Config, hf_server: ServerState
) -> None:
    hf_server.json_routes[f"/api/models/{REPO}/revision/{SHA}"] = {
        "id": REPO,
        "siblings": [{"rfilename": "m-Q8_0.gguf", "lfs": {"size": 10, "oid": "a" * 64}}],
    }
    search = HfSearch(config, endpoint=hf_server.endpoint)
    try:
        repo = await search.repo_info(REPO, revision=SHA)
    finally:
        await search.aclose()
    # The listing named no commit; the one asked for is what the files come from.
    assert repo.sha == SHA and repo.logical_models()[0].revision == SHA
    assert hf_server.request_count(f"/api/models/{REPO}/revision/{SHA}") == 1


async def test_an_invalid_revision_is_refused_before_any_request(
    config: Config, hf_server: ServerState
) -> None:
    search = HfSearch(config, endpoint=hf_server.endpoint)
    try:
        with pytest.raises(BadRequestError):
            await search.repo_info(REPO, revision="feature-branch")
    finally:
        await search.aclose()
    assert hf_server.requests == []


async def test_a_pinned_download_fetches_from_its_commit_and_keeps_it_across_a_restart(
    config: Config, db: Database, hf_server: ServerState
) -> None:
    data = blob(8 * 1024, seed=93)
    name = "model-Q4_K_M.gguf"
    hf_server.files[f"/{REPO}/resolve/{SHA}/{name}"] = data
    info = finfo(name, len(data), sha256=hashlib.sha256(data).hexdigest())
    item = LogicalDownload(
        repo_id=REPO,
        quant=info.quant,
        files=[info],
        mmproj=None,
        total_bytes=len(data),
        revision=SHA,
    )
    downloader = make_downloader(config, db, hf_server.endpoint)
    group_id = await downloader.enqueue(item)
    await wait_group(downloader, group_id)
    assert hf_server.request_count(f"/{REPO}/resolve/main/{name}") == 0
    row = downloader.group(group_id)[0].to_dict()
    assert row["revision"] == SHA and row["verified"] == "sha256"
    await downloader.stop()

    stored = db.list_downloads()[0]
    assert stored["revision"] == SHA
    reloaded = Downloader(config, db, endpoint=hf_server.endpoint)
    reloaded._load_state()  # noqa: SLF001 - the restart path, without starting transfers
    assert reloaded.group(group_id)[0].revision == SHA


def test_migration_015_adds_the_revision_column(db: Database) -> None:
    columns = {row["name"] for row in db.query("PRAGMA table_info(downloads)")}
    assert "revision" in columns


# ---------------------------------------------------------------------------
# include_mmproj: opt-in on the API, explicit everywhere that wants vision
# ---------------------------------------------------------------------------


def test_the_api_fetches_the_projector_only_when_asked() -> None:
    import inspect

    from studioforge.api.mgmt_routes import start_download

    params = inspect.signature(start_download).parameters
    assert params["include_mmproj"].default.default is False
    assert params["revision"].default.default is None


def test_every_in_repo_caller_that_wants_vision_says_so() -> None:
    """D93: the default flipped, so callers that always fetched the projector must ask."""
    root = Path(__file__).resolve().parents[2]
    lmstudio = (root / "src/studioforge/api/lmstudio_routes.py").read_text(encoding="utf-8")
    wizard = (root / "src/studioforge/setup_wizard.py").read_text(encoding="utf-8")
    panel = (root / "src/studioforge/gui/tabs/setup_wizard_page.py").read_text(encoding="utf-8")
    assert "include_mmproj=True" in lmstudio
    assert '"include_mmproj": True' in wizard
    assert "include_mmproj=True" in panel


# ---------------------------------------------------------------------------
# file_integrity on the model listing
# ---------------------------------------------------------------------------


class _Record:
    def __init__(self, path: Path, mmproj: Path | None = None) -> None:
        self.path = path
        self.mmproj_path = mmproj
        self.all_files = [path] + ([mmproj] if mmproj is not None else [])


def _completed_row(db: Database, dest: Path, **extra: Any) -> None:
    db.upsert_download(
        {
            "id": f"g:{dest.name}",
            "repo_id": REPO,
            "filename": dest.name,
            "dest_path": str(dest),
            "status": "completed",
            "group_id": "g",
            **extra,
        }
    )


def test_file_integrity_reads_the_completed_row_of_each_file(db: Database, tmp_path: Path) -> None:
    model = tmp_path / "models" / "pub" / "repo" / "m-Q8_0.gguf"
    proj = tmp_path / "models" / "pub" / "repo" / "mmproj-F16.gguf"
    _completed_row(db, model, sha256="a" * 64, verified="sha256", revision=SHA)
    integrity = file_integrity(_Record(model, proj), completed_download_index(db))
    assert integrity == [
        {
            "file": "m-Q8_0.gguf",
            "role": "model",
            "sha256": "a" * 64,
            "verified": "sha256",
            "revision": SHA,
        },
        {
            "file": "mmproj-F16.gguf",
            "role": "mmproj",
            "sha256": None,
            "verified": None,
            "revision": None,
        },
    ]


def test_a_failed_row_says_nothing_about_a_file(db: Database, tmp_path: Path) -> None:
    model = tmp_path / "m.gguf"
    db.upsert_download(
        {
            "id": "g:m",
            "repo_id": REPO,
            "filename": "m.gguf",
            "dest_path": str(model),
            "status": "failed",
            "sha256": "a" * 64,
            "verified": "sha256",
        }
    )
    assert file_integrity(_Record(model), completed_download_index(db))[0]["verified"] is None


@pytest.fixture()
def model_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    from studioforge.api.app import create_app
    from studioforge.core.gpu import reset_probe
    from tests.unit.test_gguf import llm_kv, write_gguf

    for key in list(os.environ):
        if key.startswith("SF_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SF_GPU_PROBE", "null")
    reset_probe()
    folder = tmp_path / "models" / "pub" / "Tiny-GGUF"
    folder.mkdir(parents=True)
    write_gguf(folder / "Tiny-Q8_0.gguf", llm_kv(), [("blk.0.attn_q.weight", (64, 64), 8)])
    big = "{{ messages }}" + "x" * (256 * 1024)
    write_gguf(
        folder / "Huge-Q8_0.gguf",
        llm_kv(**{"tokenizer.chat_template": big}),
        [("blk.0.attn_q.weight", (64, 64), 8)],
    )
    # Claims a 17 MiB string: over the reader's cap, refused at the length prefix.
    liar = folder / "Liar-Q8_0.gguf"
    liar.write_bytes(
        b"GGUF"
        + struct.pack("<I", 3)
        + struct.pack("<Q", 0)
        + struct.pack("<Q", 1)
        + struct.pack("<Q", 17 << 20)
        + b"general.architecture"
    )
    config = Config(
        data_dir=tmp_path / "data",
        models={"dir": tmp_path / "models"},
        gui={"enabled": False},
        watchdog={"enabled": False},
        logging={"level": "ERROR"},
    )
    app = create_app(config, start_background=False)
    yield app, folder
    reset_probe()


def test_get_models_reports_file_integrity_and_survives_an_over_cap_file(model_app: Any) -> None:
    app, folder = model_app
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as client:
        client.get("/api/models")  # let the boot scan finish
        _completed_row(
            app.state.db,
            folder / "Tiny-Q8_0.gguf",
            sha256="b" * 64,
            verified="length-only",
            revision=SHA,
        )
        listing = client.get("/api/models")
        assert listing.status_code == 200, listing.text
        models = {m["id"]: m for m in listing.json()["models"]}
    tiny = next(m for mid, m in models.items() if mid.endswith("Tiny-Q8_0"))
    assert tiny["file_integrity"] == [
        {
            "file": "Tiny-Q8_0.gguf",
            "role": "model",
            "sha256": "b" * 64,
            "verified": "length-only",
            "revision": SHA,
        }
    ]
    huge = next(m for mid, m in models.items() if mid.endswith("Huge-Q8_0"))
    assert huge["file_integrity"][0]["verified"] is None
    assert not any(mid.endswith("Liar-Q8_0") for mid in models)


def test_an_oversized_embedded_template_refuses_the_load(model_app: Any) -> None:
    app, _folder = model_app
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000)) as client:
        models = client.get("/api/models").json()["models"]
        huge = next(m["id"] for m in models if m["id"].endswith("Huge-Q8_0"))
        refused = client.post(f"/api/models/{huge}/load", json={})
        assert refused.status_code == 400, refused.text
        error = refused.json()["error"]
        assert error["code"] == "chat_template_too_large"
        assert error["studioforge"]["template_bytes"] > error["studioforge"]["limit_bytes"]
        assert error["fix"]
        assert app.state.supervisor.list() == []  # nothing was launched
        assert client.get("/health").status_code == 200


def test_an_override_lifts_the_template_refusal(tmp_path: Path) -> None:
    from studioforge.core.chat_template import MAX_TEMPLATE_BYTES, oversized_embedded_template
    from studioforge.types import GgufMeta, ModelRecord, ModelSettings

    meta = GgufMeta.model_construct(chat_template="m" * (MAX_TEMPLATE_BYTES + 1))
    record = ModelRecord(id="a/b/c", name="c", path=tmp_path / "c.gguf")
    record.meta = meta
    assert oversized_embedded_template(record) == MAX_TEMPLATE_BYTES + 1
    record.settings = ModelSettings.model_construct(chat_template_file=tmp_path / "t.jinja")
    assert oversized_embedded_template(record) is None
    record.meta = GgufMeta.model_construct(chat_template="m" * MAX_TEMPLATE_BYTES)
    record.settings = ModelSettings()
    assert oversized_embedded_template(record) is None


# ---------------------------------------------------------------------------
# disk floor
# ---------------------------------------------------------------------------


def test_the_floor_is_never_below_ten_gib(config: Config) -> None:
    assert download_floor_bytes(config) == 10 * GIB
    config.models.download_min_free_gb = 2
    assert download_floor_bytes(config) == 10 * GIB
    config.models.download_min_free_gb = 50
    assert download_floor_bytes(config) == 50 * GIB


def test_the_config_key_defaults_to_ten_and_rejects_negatives() -> None:
    assert Config().models.download_min_free_gb == 10
    with pytest.raises(ValueError):
        Config(models={"download_min_free_gb": -1})


async def test_a_queue_that_would_leave_less_than_the_floor_is_refused(
    config: Config, db: Database, hf_server: ServerState, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studioforge.core import diskspace

    # 15 GiB free; a 6 GiB download fits, but leaves 9 GiB -- under the 10 GiB floor.
    monkeypatch.setattr(diskspace, "_usage", lambda path: (100 * GIB, 85 * GIB, 15 * GIB))
    diskspace.clear_cache()
    name = "model-Q4_K_M.gguf"
    info = finfo(name, 6 * GIB, sha256="c" * 64)
    item = LogicalDownload(
        repo_id=REPO, quant=info.quant, files=[info], mmproj=None, total_bytes=6 * GIB
    )
    downloader = make_downloader(config, db, hf_server.endpoint)
    with pytest.raises(BadRequestError) as excinfo:
        await downloader.enqueue(item)
    assert excinfo.value.code == "insufficient_disk"
    assert excinfo.value.details["min_free_bytes"] == 10 * GIB
    assert excinfo.value.details["short_bytes"] == 1 * GIB
    assert "keeping 10 GiB free" in excinfo.value.message
    assert downloader.active() == []
    await downloader.stop()


async def test_a_queue_that_keeps_the_floor_is_accepted(
    config: Config, db: Database, hf_server: ServerState, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studioforge.core import diskspace

    monkeypatch.setattr(diskspace, "_usage", lambda path: (100 * GIB, 80 * GIB, 20 * GIB))
    diskspace.clear_cache()
    data = blob(8 * 1024, seed=94)
    name = "model-Q4_K_M.gguf"
    hf_server.files[f"/{REPO}/resolve/main/{name}"] = data
    info = finfo(name, len(data), sha256=hashlib.sha256(data).hexdigest())
    item = LogicalDownload(
        repo_id=REPO, quant=info.quant, files=[info], mmproj=None, total_bytes=len(data)
    )
    downloader = make_downloader(config, db, hf_server.endpoint)
    group_id = await downloader.enqueue(item)
    await wait_group(downloader, group_id)
    await downloader.stop()


# ---------------------------------------------------------------------------
# GGUF reader caps, Jinja sandbox
# ---------------------------------------------------------------------------


def test_the_gguf_reader_caps_are_the_d93_values() -> None:
    from studioforge.core import gguf

    assert gguf._MAX_KV == 65536  # noqa: SLF001
    assert gguf._MAX_STRING_BYTES == 16 * 1024 * 1024  # noqa: SLF001


def test_an_over_cap_metadata_count_or_string_is_a_clean_gguf_error(tmp_path: Path) -> None:
    from studioforge.core.gguf import GgufError, read_gguf

    many = tmp_path / "many.gguf"
    many.write_bytes(b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, 65537))
    with pytest.raises(GgufError, match="implausible metadata count"):
        read_gguf(many)
    long = tmp_path / "long.gguf"
    long.write_bytes(
        b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, 1) + struct.pack("<Q", 17 << 20)
    )
    with pytest.raises(GgufError, match="implausible string length"):
        read_gguf(long)


def test_a_real_sized_tokenizer_is_still_read(tmp_path: Path) -> None:
    """Arrays count as one key and each entry is its own string: a 262k vocabulary passes."""
    from studioforge.core.gguf import STRING, read_gguf
    from tests.unit.test_gguf import Arr, llm_kv, write_gguf

    vocab = Arr(STRING, [f"tok{i}" for i in range(262_144)])
    path = write_gguf(
        tmp_path / "vocab.gguf",
        llm_kv(**{"tokenizer.ggml.tokens": vocab, "tokenizer.chat_template": "t" * 30_000}),
    )
    parsed = read_gguf(path, load_tensors=False)
    assert parsed.kv["tokenizer.ggml.tokens"]["len"] == 262_144


def test_override_templates_are_parsed_in_the_immutable_sandbox() -> None:
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    from studioforge.core.chat_template import _syntax_environment, validate_template_text

    assert isinstance(_syntax_environment(), ImmutableSandboxedEnvironment)
    text = (
        "{% for m in messages %}{% if m.role == 'x' %}{% break %}{% endif %}"
        "{% generation %}{{ m.content }}{% endgeneration %}{% endfor %}"
    )
    assert validate_template_text(text) == text
    with pytest.raises(ValueError, match="does not parse"):
        validate_template_text("{% for m in messages %}")


def test_repo_info_dataclass_keeps_its_keyword_construction() -> None:
    repo = GgufRepoInfo(
        repo_id=REPO,
        publisher="p",
        name="n",
        downloads=0,
        likes=0,
        gated=False,
        private=False,
        last_modified=None,
        files=[],
    )
    assert repo.sha is None
