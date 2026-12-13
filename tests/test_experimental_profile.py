"""Explicit experiment activation and hostile ambient environment isolation."""

import io
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from brynse.experimental_profile import (
    ExperimentalProfile,
    experimental_settings,
    use_experimental_profile,
)
from brynse.integrations.radio.cli import _build_parser
from brynse.integrations.radio.runner import RippingRunConfig, RippingRunError, RippingRunner
from brynse.recurrence_authority import recurrence_authority_enabled
from brynse.source import BinaryIOStreamSource


def test_profile_file_and_cli(tmp_path):
    p = tmp_path / "profile.json"
    p.write_text(json.dumps({"version": 1, "ownership": "membership", "settings": {}}))
    profile = ExperimentalProfile.load(p)
    assert profile.ownership == "membership"
    config = RippingRunConfig(
        url="https://example.invalid/radio", output_directory=tmp_path, experimental_profile=profile
    )
    assert config.effective_ownership == "membership"
    args = _build_parser().parse_args(
        [config.url, "--output", str(tmp_path), "--experimental-profile", str(p)]
    )
    assert args.experimental_profile == p


@pytest.mark.parametrize(
    "settings",
    [
        {"BRYNSE_SPEECH_AUTHORITY": "1"},
        {"BRYNSE_SPEECH_PYTHON": "/bin/sh"},
        {"BRYNSE_SPEECH_WORKER": "/tmp/worker.py"},
        {"BRYNSE_BOUNDARY_SHADOW": "yes"},
        {"BRYNSE_STATION_SHADOW_DIR": "relative"},
        {"BRYNSE_RECURRENCE_DIGESTS": "../other"},
        {"BRYNSE_EXCLUSION_GATE": "unknown"},
    ],
)
def test_invalid_settings_rejected(settings):
    with pytest.raises(ValueError):
        ExperimentalProfile(settings=settings)


def test_duplicate_profile_key_rejected(tmp_path):
    p = tmp_path / "duplicate.json"
    p.write_text('{"version":1,"version":1,"ownership":"legacy","settings":{}}')
    with pytest.raises(ValueError, match="duplicate"):
        ExperimentalProfile.load(p)


def test_profile_immutable_and_session_local():
    data = {"BRYNSE_EXCLUSION_GATE": "pad"}
    profile = ExperimentalProfile(settings=data)
    data.clear()
    assert profile.settings["BRYNSE_EXCLUSION_GATE"] == "pad"
    with pytest.raises(RuntimeError, match="injected"), use_experimental_profile(profile):
        assert experimental_settings() == profile.settings
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert not pool.submit(experimental_settings).result()
        with use_experimental_profile(None):
            assert not experimental_settings()
        raise RuntimeError("injected")
    assert not experimental_settings()


def test_ambient_environment_does_not_activate_runner(monkeypatch, tmp_path, caplog):
    hostile = {
        "BRYNSE_EXCLUSION_GATE": "pad",
        "BRYNSE_UNCERTAIN_PAD": "1",
        "BRYNSE_BOUNDARY_SHADOW": "1",
        "BRYNSE_BOUNDARY_SETTLE": "42",
        "BRYNSE_STATION_PAIR_PUBLICATION": "1",
        "BRYNSE_STATION_SHADOW_DIR": "/not/a/profile",
        "BRYNSE_RECURRENCE_AUTHORITY": "1",
        "BRYNSE_RECURRENCE_SHADOW": "1",
        "BRYNSE_SPEECH_AUTHORITY": "1",
        "BRYNSE_SPEECH_PYTHON": "/bin/sh",
        "BRYNSE_SPEECH_WORKER": "/not/a/worker",
    }
    for key, value in hostile.items():
        monkeypatch.setenv(key, value)
    assert not recurrence_authority_enabled()
    seen = []

    def opener(_url):
        seen.append(dict(experimental_settings()))
        return BinaryIOStreamSource(
            io.BytesIO(b""), metadata={"Content-Type": "audio/mpeg", "icy-metaint": "1024"}
        )

    config = RippingRunConfig(
        url="https://example.invalid/radio", output_directory=tmp_path, codec="mp3"
    )
    # The former conflicting flags would have failed before opening a stream.
    result = RippingRunner(config, stream_opener=opener).run()
    assert result.codec == "mp3" and seen == [{}]
    assert "EXPERIMENTAL_PROFILE" not in caplog.text
    assert not experimental_settings()
    assert not recurrence_authority_enabled()


def test_explicit_runner_profile_is_scoped_on_failure(monkeypatch, tmp_path, caplog):
    p = ExperimentalProfile(settings={"BRYNSE_EXCLUSION_GATE": "pad"})
    config = RippingRunConfig(
        url="https://example.invalid/radio", output_directory=tmp_path, experimental_profile=p
    )

    def opener(_url):
        assert experimental_settings() == p.settings
        raise RippingRunError("injected")

    with pytest.raises(RippingRunError, match="injected"):
        RippingRunner(config, stream_opener=opener).run()
    assert not experimental_settings()
    assert "EXPERIMENTAL_PROFILE" in caplog.text
