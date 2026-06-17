"""Tests for `headroom wrap opencode` / `headroom unwrap opencode`.

opencode (sst/opencode) ignores OPENAI_BASE_URL when a provider pins its own
``options.baseURL`` (the Azure GCC High case), so wrap rewrites that field in
opencode's global config to the local proxy and points the proxy's upstream at
the provider's original base URL. These tests cover the env-var fan-out, the
config rewrite + upstream detection, the api-version handling, and the
unwrap restore.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from headroom.cli import wrap as wrap_mod
from headroom.cli.main import main


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture(autouse=True)
def isolated_opencode_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Point opencode's global config dir at a temp location for every test."""
    cfg_home = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_home))
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    return cfg_home / "opencode"


def _write_global_config(cfg_dir: Path, config: dict) -> Path:
    cfg_dir.mkdir(parents=True, exist_ok=True)
    path = cfg_dir / "opencode.json"
    path.write_text(json.dumps(config, indent=2))
    return path


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def test_opencode_upstream_url_appends_api_version() -> None:
    assert (
        wrap_mod._opencode_upstream_url("https://r.openai.azure.us/openai", "2024-10-21")
        == "https://r.openai.azure.us/openai?api-version=2024-10-21"
    )
    # Existing query → use & separator.
    assert (
        wrap_mod._opencode_upstream_url("https://r.azure.us/openai?foo=1", "2024-10-21")
        == "https://r.azure.us/openai?foo=1&api-version=2024-10-21"
    )
    # Already has api-version → unchanged.
    url = "https://r.azure.us/openai?api-version=2023-01"
    assert wrap_mod._opencode_upstream_url(url, "2024-10-21") == url
    # No api-version → unchanged base.
    assert wrap_mod._opencode_upstream_url("https://x/openai", None) == "https://x/openai"
    # No base → None.
    assert wrap_mod._opencode_upstream_url(None, "2024-10-21") is None


def test_provider_selection_prefers_model_then_sole_provider() -> None:
    cfg = {
        "model": "azure/gpt-4o",
        "provider": {
            "azure": {"options": {"baseURL": "https://azure.example/openai"}},
            "other": {"options": {"baseURL": "https://other.example/v1"}},
        },
    }
    assert wrap_mod._opencode_provider_with_base_url(cfg, None) == (
        "azure",
        "https://azure.example/openai",
    )
    # Explicit id wins.
    assert wrap_mod._opencode_provider_with_base_url(cfg, "other") == (
        "other",
        "https://other.example/v1",
    )
    # Ambiguous (two providers, no model hint) → None.
    cfg_ambiguous = {"provider": cfg["provider"]}
    assert wrap_mod._opencode_provider_with_base_url(cfg_ambiguous, None) is None


# ---------------------------------------------------------------------------
# Config injection / restore
# ---------------------------------------------------------------------------


def test_inject_redirects_provider_and_detects_upstream(
    isolated_opencode_config: Path,
) -> None:
    azure = "https://gcc.openai.azure.us/openai"
    config_path = _write_global_config(
        isolated_opencode_config,
        {
            "model": "azure/gpt-4o",
            "provider": {"azure": {"options": {"baseURL": azure, "apiKey": "k"}}},
        },
    )

    pid, upstream = wrap_mod._inject_opencode_proxy_config(8787, None)

    assert pid == "azure"
    assert upstream == azure
    # Config now points at the proxy; other options preserved.
    rewritten = json.loads(config_path.read_text())
    assert rewritten["provider"]["azure"]["options"]["baseURL"] == "http://127.0.0.1:8787/v1"
    assert rewritten["provider"]["azure"]["options"]["apiKey"] == "k"
    # Backup captured the original byte-for-byte.
    backup = config_path.with_name("opencode.json.headroom-backup")
    assert backup.exists()
    assert json.loads(backup.read_text())["provider"]["azure"]["options"]["baseURL"] == azure


def test_inject_then_restore_round_trips(isolated_opencode_config: Path) -> None:
    azure = "https://gcc.openai.azure.us/openai"
    config_path = _write_global_config(
        isolated_opencode_config,
        {"model": "azure/gpt-4o", "provider": {"azure": {"options": {"baseURL": azure}}}},
    )
    original = config_path.read_text()

    wrap_mod._inject_opencode_proxy_config(9000, None)
    status, restored_path = wrap_mod._restore_opencode_proxy_config()

    assert status == "restored"
    assert restored_path == config_path
    assert config_path.read_text() == original
    assert not config_path.with_name("opencode.json.headroom-backup").exists()


def test_inject_recovers_upstream_on_rerun(isolated_opencode_config: Path) -> None:
    """A second wrap (config already at proxy) recovers the real upstream from backup."""
    azure = "https://gcc.openai.azure.us/openai"
    _write_global_config(
        isolated_opencode_config,
        {"model": "azure/gpt-4o", "provider": {"azure": {"options": {"baseURL": azure}}}},
    )
    wrap_mod._inject_opencode_proxy_config(8787, None)
    # Second run: config baseURL is already the proxy URL.
    pid, upstream = wrap_mod._inject_opencode_proxy_config(8787, None)
    assert pid == "azure"
    assert upstream == azure


def test_inject_missing_config_is_noop(isolated_opencode_config: Path) -> None:
    pid, upstream = wrap_mod._inject_opencode_proxy_config(8787, None)
    assert pid is None
    assert upstream is None


# ---------------------------------------------------------------------------
# Command-level
# ---------------------------------------------------------------------------


def test_wrap_opencode_wires_detected_upstream(
    runner: CliRunner, isolated_opencode_config: Path, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    azure = "https://gcc.openai.azure.us/openai"
    _write_global_config(
        isolated_opencode_config,
        {"model": "azure/gpt-4o", "provider": {"azure": {"options": {"baseURL": azure}}}},
    )

    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value="opencode"):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            result = runner.invoke(
                main, ["wrap", "opencode", "--no-context-tool", "--", "run"]
            )

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    assert env["OPENAI_BASE_URL"] == "http://127.0.0.1:8787/v1"
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8787"
    assert captured["tool_label"] == "OPENCODE"
    assert captured["agent_type"] == "opencode"
    assert captured["args"] == ("run",)
    # Proxy upstream auto-detected from the opencode config.
    assert captured["openai_api_url"] == azure


def test_wrap_opencode_azure_override_and_api_version(
    runner: CliRunner, isolated_opencode_config: Path, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_global_config(
        isolated_opencode_config,
        {"model": "azure/gpt-4o", "provider": {"azure": {"options": {"baseURL": "https://old"}}}},
    )

    captured: dict[str, object] = {}

    with patch.object(wrap_mod.shutil, "which", return_value="opencode"):
        with patch.object(wrap_mod, "_launch_tool", side_effect=lambda **k: captured.update(k)):
            result = runner.invoke(
                main,
                [
                    "wrap",
                    "opencode",
                    "--no-context-tool",
                    "--azure-base-url",
                    "https://explicit.azure.us/openai",
                    "--api-version",
                    "2024-10-21",
                ],
            )

    assert result.exit_code == 0, result.output
    assert (
        captured["openai_api_url"]
        == "https://explicit.azure.us/openai?api-version=2024-10-21"
    )


def test_wrap_opencode_no_config_skips_rewrite(
    runner: CliRunner, isolated_opencode_config: Path, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    azure = "https://gcc.openai.azure.us/openai"
    config_path = _write_global_config(
        isolated_opencode_config,
        {"model": "azure/gpt-4o", "provider": {"azure": {"options": {"baseURL": azure}}}},
    )
    original = config_path.read_text()

    captured: dict[str, object] = {}

    with patch.object(wrap_mod.shutil, "which", return_value="opencode"):
        with patch.object(wrap_mod, "_launch_tool", side_effect=lambda **k: captured.update(k)):
            result = runner.invoke(main, ["wrap", "opencode", "--no-context-tool", "--no-config"])

    assert result.exit_code == 0, result.output
    assert captured["openai_api_url"] is None
    # Config untouched.
    assert config_path.read_text() == original


def test_wrap_opencode_missing_binary_errors_clearly(
    runner: CliRunner, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with patch.object(wrap_mod.shutil, "which", return_value=None):
        result = runner.invoke(main, ["wrap", "opencode", "--no-context-tool"])

    assert result.exit_code == 1
    assert "'opencode' not found in PATH" in result.output
