"""Unit tests for env_config.py — list/set env vars this service owns.

Uses tmp_path for the .env file so no real filesystem mutation of the repo's
own .env happens during the test run.
"""

import os

import pytest

import env_config


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    monkeypatch.setattr(env_config, "DEFAULT_ENV_PATH", tmp_path / "default.env")
    for spec in env_config.OWNED_VARS:
        monkeypatch.delenv(spec["key"], raising=False)


def test_list_env_vars_reports_not_configured_when_unset():
    rows = {row["key"]: row for row in env_config.list_env_vars()}
    assert rows["LLM_PROVIDER"]["configured"] is False
    assert "hint" not in rows["LLM_PROVIDER"]


def test_list_env_vars_masks_secret_hint(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-abcd1234")
    rows = {row["key"]: row for row in env_config.list_env_vars()}
    row = rows["OPENAI_API_KEY"]
    assert row["secret"] is True
    assert row["configured"] is True
    assert row["hint"] == "…1234"
    assert "sk-abcd1234" not in str(row)


def test_list_env_vars_shows_full_value_for_non_secret(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    rows = {row["key"]: row for row in env_config.list_env_vars()}
    assert rows["LLM_PROVIDER"]["hint"] == "ollama"


def test_list_env_vars_sees_the_env_file_but_the_environment_wins(monkeypatch):
    env_config.DEFAULT_ENV_PATH.write_text(
        "OLLAMA_BASE_URL=http://from-file:1\nOPENAI_API_KEY=xxxxxxxx1234\n"
    )
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://from-env:2")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    rows = {row["key"]: row for row in env_config.list_env_vars()}
    assert rows["OLLAMA_BASE_URL"]["hint"] == "http://from-env:2"
    assert rows["OPENAI_API_KEY"]["hint"] == "…1234"
    assert "xxxxxxxx1234" not in str(rows)


def test_search_settings_work_without_a_restart(tmp_path, monkeypatch):
    env_path = tmp_path / ".env"
    env_path.write_text("")
    # Set first, so that monkeypatch puts the old values back afterwards.
    for key in ("SEARCH_PROVIDER", "EXA_API_KEY"):
        monkeypatch.setenv(key, "")
    monkeypatch.setattr(env_config.settings, "search_provider", "searxng")
    monkeypatch.setattr(env_config.settings, "exa_api_key", "")

    env_config.set_env_var("EXA_API_KEY", "xxxxxxxx1234", env_path)
    env_config.set_env_var("SEARCH_PROVIDER", "exa", env_path)

    assert env_config.settings.search_provider == "exa"
    assert env_config.settings.exa_api_key == "xxxxxxxx1234"
    rows = {row["key"]: row for row in env_config.list_env_vars()}
    assert rows["SEARCH_PROVIDER"]["hint"] == "exa"
    assert rows["EXA_API_KEY"]["hint"] == "…1234"


def test_set_env_var_rejects_an_unknown_search_engine(tmp_path):
    with pytest.raises(ValueError, match="not a valid value"):
        env_config.set_env_var("SEARCH_PROVIDER", "bing", tmp_path / ".env")


def test_set_env_var_rejects_unknown_key(tmp_path):
    env_path = tmp_path / ".env"
    env_path.write_text("")
    with pytest.raises(ValueError):
        env_config.set_env_var("SOME_RANDOM_VAR", "x", env_path)


def test_set_env_var_rejects_invalid_llm_provider_value(tmp_path):
    env_path = tmp_path / ".env"
    env_path.write_text("")
    with pytest.raises(ValueError):
        env_config.set_env_var("LLM_PROVIDER", "definitely-not-a-real-provider", env_path)
    assert "LLM_PROVIDER" not in env_path.read_text()


def test_set_env_var_accepts_valid_llm_provider_values(tmp_path):
    env_path = tmp_path / ".env"
    env_path.write_text("")
    env_config.set_env_var("LLM_PROVIDER", "openai_compatible", env_path)
    assert os.environ["LLM_PROVIDER"] == "openai_compatible"


def test_set_env_var_persists_and_updates_process_env(tmp_path):
    env_path = tmp_path / ".env"
    env_path.write_text("LLM_PROVIDER=ollama\n")

    env_config.set_env_var("LLM_PROVIDER", "openai_compatible", env_path)

    assert os.environ["LLM_PROVIDER"] == "openai_compatible"
    assert "openai_compatible" in env_path.read_text()
