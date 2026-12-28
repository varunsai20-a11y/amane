from amane.desktop.settings import CompanionSettings
from amane.voice.piper_runtime import PiperSpeechRuntime


def test_piper_voice_selection_roundtrip(tmp_path, monkeypatch):
    monkeypatch.delenv('AMANE_PIPER_MODEL', raising=False)
    path = tmp_path / 'settings.json'
    settings = CompanionSettings(custom_settings_path=path, piper_model_path=str(tmp_path / 'alternate.onnx'))
    settings.save()
    restored = CompanionSettings.load(path)
    assert restored.piper_model_path == settings.piper_model_path
    assert PiperSpeechRuntime(restored.piper_model_path).model == tmp_path / 'alternate.onnx'
    monkeypatch.setenv('AMANE_PIPER_MODEL', str(tmp_path / 'override.onnx'))
    assert PiperSpeechRuntime(restored.piper_model_path).model == tmp_path / 'override.onnx'


def test_default_approved_voice(tmp_path, monkeypatch):
    monkeypatch.delenv('AMANE_PIPER_MODEL', raising=False)
    monkeypatch.setenv('XDG_DATA_HOME', str(tmp_path))
    assert PiperSpeechRuntime().model == tmp_path / 'amane/piper/en_US-ljspeech-medium.onnx'
