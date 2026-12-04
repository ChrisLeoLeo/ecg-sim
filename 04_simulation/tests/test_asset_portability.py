"""Portability, cold-start asset verification, and setup_assets CLI tests."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
import sys
import urllib.request
import zipfile

import pytest

SIM_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SIM_ROOT.parent
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import setup_assets  # noqa: E402
from src.asset_manager import (  # noqa: E402
    DEFAULT_HTTP_USER_AGENT,
    TIER3_REQUIRED_ZIPS,
    _download_atomic,
    check_tier3_datasets,
    ensure_bodyparts3d_mesh,
    ensure_nstdb_files,
    format_missing_tier3_message,
)


def _make_mock_msh_zip(zip_path: Path) -> str:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("msh/Torso with organs.msh", b"MOCK_TORSO_MESH_CONTENT")
        zf.writestr("msh/Trachea.msh", b"MOCK_TRACHEA_MESH_CONTENT")
    return hashlib.md5(zip_path.read_bytes()).hexdigest()


def test_ensure_bodyparts3d_mesh_extracts_existing_zip_and_verifies_md5(tmp_path: Path) -> None:
    """Verify MD5 check, extraction of Torso with organs.msh + Trachea.msh, and zip preservation."""
    meshes_dir = tmp_path / "meshes"
    bp_dir = meshes_dir / "bodyparts3d_torso"
    msh_path = bp_dir / "msh" / "Torso with organs.msh"
    zip_path = meshes_dir / "msh.zip"

    good_md5 = _make_mock_msh_zip(zip_path)

    with pytest.raises(ValueError, match="MD5 verification"):
        ensure_bodyparts3d_mesh(msh_path, expected_md5="0" * 32)

    out_path = ensure_bodyparts3d_mesh(msh_path, expected_md5=good_md5)
    assert out_path == msh_path
    assert msh_path.read_bytes() == b"MOCK_TORSO_MESH_CONTENT"
    assert (msh_path.parent / "Trachea.msh").read_bytes() == b"MOCK_TRACHEA_MESH_CONTENT"
    assert zip_path.exists(), "Pre-existing msh.zip must not be deleted"


def test_ensure_bodyparts3d_mesh_offline_raises_helpful_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify offline mode raises actionable FileNotFoundError mentioning setup_assets.py."""
    monkeypatch.setenv("ECG_OFFLINE", "1")
    msh_path = tmp_path / "meshes" / "bodyparts3d_torso" / "msh" / "Torso with organs.msh"
    with pytest.raises(FileNotFoundError, match="setup_assets.py"):
        ensure_bodyparts3d_mesh(msh_path)


def test_ensure_nstdb_offline_raises_helpful_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify offline mode raises actionable FileNotFoundError for missing MIT-BIH nstdb."""
    monkeypatch.setenv("ECG_OFFLINE", "1")
    nstdb_dir = tmp_path / "nstdb"
    with pytest.raises(FileNotFoundError, match="setup_assets.py"):
        ensure_nstdb_files(nstdb_dir)


def test_check_tier3_datasets_missing_and_present(tmp_path: Path) -> None:
    """Verify Tier-3 EDGAR archive detection and user-facing missing message."""
    ok, missing = check_tier3_datasets(tmp_path)
    assert not ok
    assert len(missing) == len(TIER3_REQUIRED_ZIPS)
    msg = format_missing_tier3_message(missing, tmp_path)
    assert "setup_assets.py --pull-cloud" in msg
    assert "edgar.sci.utah.edu" in msg

    t3_root = tmp_path / "meshes" / "tier3_datasets"
    for rel in TIER3_REQUIRED_ZIPS:
        p = t3_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"PK\x03\x04mock")

    ok2, missing2 = check_tier3_datasets(tmp_path)
    assert ok2 and missing2 == []


def test_setup_assets_status_and_cloud_cmd_builder(tmp_path: Path) -> None:
    """Verify setup_assets --status succeeds and cloud sync builds safe gcloud commands."""
    assert setup_assets.main(["--status"]) == 0

    cmds = setup_assets.build_cloud_sync_commands(
        direction="pull",
        bucket="gs://team-ecg-bucket/ecg-sim/",
        scopes=["all", "caches"],
        repo_root=tmp_path,
        project="my-gcp-project",
        dry_run=True,
    )
    assert [sc for sc, _, _ in cmds] == ["runs", "tier3", "caches"]
    for sc, cmd, _ in cmds:
        assert cmd[:3] == ["gcloud", "storage", "rsync"]
        assert "--recursive" in cmd
        assert "--quiet" in cmd
        assert "--dry-run" in cmd
        assert "--project=my-gcp-project" in cmd
        assert "--delete-unmatched-destination-objects" not in cmd
        if sc == "caches":
            assert any(arg.startswith("--exclude=") for arg in cmd)

    with pytest.raises(ValueError, match="gs://"):
        setup_assets.build_cloud_sync_commands("pull", "s3://wrong-scheme", ["runs"])


def test_download_atomic_uses_identifying_user_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _download_atomic sends identifying User-Agent (not bare Mozilla/5.0) and writes atomically."""
    payload = b"PK\x03\x04mock_zenodo_zip_payload"
    expected_md5 = hashlib.md5(payload).hexdigest()
    captured_headers = {}

    class _MockResp(io.BytesIO):
        def __init__(self, data: bytes) -> None:
            super().__init__(data)
            self.headers = {"Content-Length": str(len(data))}

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            self.close()
            return False

    def _fake_urlopen(req, timeout=120):
        captured_headers.update(dict(req.header_items()))
        return _MockResp(payload)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    dest = tmp_path / "msh.zip"
    out = _download_atomic(
        "https://zenodo.org/api/records/11047831/files/msh.zip/content",
        dest,
        expected_md5=expected_md5,
        label="test",
    )
    assert out == dest
    assert dest.read_bytes() == payload
    assert not dest.with_name("msh.zip.tmp").exists()
    ua = captured_headers.get("User-agent", "")
    assert ua == DEFAULT_HTTP_USER_AGENT
    assert "Mozilla/5.0" not in ua
