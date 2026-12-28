"""Playback clock caption boundaries and persisted options."""
import numpy as np

from amane.desktop.settings import CompanionSettings, voice_preferences
from amane.voice.audio_output import AudioOutput
from amane.voice.speech_animation import SpeechPlayback, SpeechPosition
from amane.voice.subtitle_timeline import phrase_cue, speech_phrases


def test_captions_wait_for_pcm_onset_and_follow_phrase_boundaries():
    pcm = np.r_[np.zeros(1600), np.ones(14400) * .25]
    cues = (phrase_cue(pcm, 16000, 0, "First.", False),
            phrase_cue(pcm, 16000, 16000, "Second.", True))
    output = AudioOutput()
    playback = SpeechPlayback(16000, 32000, 320, np.zeros(100), cues=cues)
    output._speech = playback

    def position(frame, identity=playback.identity):
        return SpeechPosition(identity, frame, 16000, 0., "dac")

    assert output.subtitle_at(None) is None
    assert output.subtitle_at(position(1599)) is None
    assert output.subtitle_at(position(1600)) == cues[0]
    assert output.subtitle_at(position(16200)) is None
    assert output.subtitle_at(position(17600)) == cues[1]
    assert output.subtitle_at(position(17600), 50) is None
    assert output.subtitle_at(position(17600, playback.identity + 1)) is None


def test_source_phrase_boundaries():
    assert speech_phrases("One. Two!", False) == ["One.", "Two!"]
    assert speech_phrases("Intro.\n```py\nprint(1)\n```\nDone.", False) == ["Intro.", "Done."]
    assert len(speech_phrases("こんにちは。東京は晴れです。", True)) == 2
    assert speech_phrases("東京は晴れです。\n…\n---\n明日は雨です。", True) == ["東京は晴れです。", "明日は雨です。"]


def test_voice_preferences_and_private_atomic_save(tmp_path):
    path = tmp_path / "settings.json"
    settings = CompanionSettings(custom_settings_path=path)
    settings.voice = voice_preferences({
        "subtitle_offset_ms": 100, "subtitle_position": "top", "volume": .6,
        "input_device": "Example microphone",
    })
    settings.save()
    assert CompanionSettings.load(path).voice == settings.voice
    assert path.stat().st_mode & 0o077 == 0
