"""Built-in controls for local voices, audio routing and caption presentation."""
from pathlib import Path
import sys

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QHBoxLayout, QLineEdit, QMessageBox,
    QPushButton, QSpinBox,
)

from amane.desktop.settings import voice_preferences
from amane.voice.device_manager import AudioDeviceError, AudioDeviceManager
from amane.voice.tts_model_manager import TTSModelError, TTSModelManager
from amane.voice.tts_speaker_manager import KNOWN_CHARACTERS


class VoiceSettingsDialog(QDialog):
    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("Voice and subtitles")
        form = QFormLayout(self)
        values = settings.voice

        self.speed = QDoubleSpinBox()
        self.speed.setRange(.5, 2)
        self.speed.setSingleStep(.05)
        self.speed.setValue(values["speed"])
        form.addRow("Speech speed", self.speed)
        self.volume = QDoubleSpinBox()
        self.volume.setRange(.1, 2)
        self.volume.setSingleStep(.05)
        self.volume.setValue(values["volume"])
        form.addRow("Speech volume", self.volume)

        self.english = QLineEdit(settings.piper_model_path if sys.platform == "linux" else values["windows_voice"])
        if sys.platform == "linux":
            self.english.setPlaceholderText("Default Piper voice")
            browse = QPushButton("Browse…")
            browse.clicked.connect(self._browse)
            row = QHBoxLayout()
            row.addWidget(self.english)
            row.addWidget(browse)
            form.addRow("English voice", row)
        else:
            self.english.setPlaceholderText("Default system voice")
            form.addRow("English system voice name", self.english)

        self.japanese = QComboBox()
        self.japanese.addItem("Default (Meimei Himari)", None)
        manager = TTSModelManager()
        for filename, characters in (("1.vvm", KNOWN_CHARACTERS[:1]), ("0.vvm", KNOWN_CHARACTERS[1:])):
            try:
                manager.get_model_path(filename)
            except TTSModelError:
                continue
            for character in characters:
                for style in character.styles:
                    self.japanese.addItem(f"{character.name} · {style.name} ({style.id})", style.id)
        self._select(self.japanese, values["japanese_style"])
        form.addRow("Japanese voice", self.japanese)
        self.translation_fallback = QComboBox()
        for label, value in (("Speak a brief Japanese notice", "notice"),
                             ("Speak the English text", "english"), ("Display text only", "text")):
            self.translation_fallback.addItem(label, value)
        self._select(self.translation_fallback, values["translation_fallback"])
        form.addRow("If Japanese translation is unavailable", self.translation_fallback)

        self.visible = QCheckBox()
        self.visible.setChecked(values["subtitles_visible"])
        form.addRow("Show subtitles", self.visible)
        self.offset = QSpinBox()
        self.offset.setRange(-500, 500)
        self.offset.setSuffix(" ms")
        self.offset.setValue(values["subtitle_offset_ms"])
        form.addRow("Subtitle offset", self.offset)
        self.size = QSpinBox()
        self.size.setRange(8, 24)
        self.size.setValue(values["subtitle_size"])
        form.addRow("Subtitle size", self.size)
        self.position = QComboBox()
        self.position.addItem("Bottom of assistant", "bottom")
        self.position.addItem("Top of assistant", "top")
        self._select(self.position, values["subtitle_position"])
        form.addRow("Subtitle position", self.position)
        self.lip = QDoubleSpinBox()
        self.lip.setRange(0, 1)
        self.lip.setSingleStep(.05)
        self.lip.setValue(settings.mouth_intensity)
        form.addRow("Lip-sync intensity", self.lip)

        devices = AudioDeviceManager()
        try:
            available = devices.get_all_devices()
        except AudioDeviceError:
            available = []
        self.microphone = QComboBox()
        self.output = QComboBox()
        for combo, key, direction in (
            (self.microphone, "input_device", "is_input"),
            (self.output, "output_device", "is_output"),
        ):
            combo.addItem("System default", "")
            for name in dict.fromkeys(device.name for device in available if getattr(device, direction)):
                combo.addItem(name, name)
            self._select(combo, values[key])
        self.input_language = QComboBox()
        for label, value in (("Auto-detect", "auto"), ("English", "en"), ("Japanese", "ja")):
            self.input_language.addItem(label, value)
        self._select(self.input_language, settings.voice_language)
        form.addRow("Recognition language", self.input_language)
        form.addRow("Microphone", self.microphone)
        form.addRow("Audio output", self.output)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    @staticmethod
    def _select(combo, value):
        index = combo.findData(value)
        if index < 0 and value:
            combo.addItem(f"{value} (unavailable)", value)
            index = combo.count() - 1
        combo.setCurrentIndex(max(0, index))

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select a local Piper voice", self.english.text(), "ONNX voices (*.onnx)")
        if path:
            self.english.setText(path)

    def _save(self):
        english = self.english.text().strip()
        if sys.platform == "linux" and english:
            path = Path(english).expanduser()
            if not path.is_absolute() or path.suffix != ".onnx" or not path.is_file() or not path.with_suffix(".onnx.json").is_file():
                QMessageBox.warning(self, "Voice not found", "Select an installed ONNX voice with its matching JSON configuration.")
                return
            english = str(path)
        old = (self.settings.voice, self.settings.piper_model_path,
               self.settings.mouth_intensity, self.settings.voice_language)
        self.settings.voice = voice_preferences({
            "speed": self.speed.value(), "volume": self.volume.value(),
            "japanese_style": self.japanese.currentData(),
            "translation_fallback": self.translation_fallback.currentData(),
            "subtitles_visible": self.visible.isChecked(),
            "subtitle_offset_ms": self.offset.value(), "subtitle_size": self.size.value(),
            "subtitle_position": self.position.currentData(),
            "input_device": self.microphone.currentData(), "output_device": self.output.currentData(),
            "windows_voice": english if sys.platform != "linux" else "",
        })
        if sys.platform == "linux":
            self.settings.piper_model_path = english
        self.settings.mouth_intensity = self.lip.value()
        self.settings.voice_language = self.input_language.currentData()
        try:
            self.settings.save()
        except OSError as exc:
            (self.settings.voice, self.settings.piper_model_path,
             self.settings.mouth_intensity, self.settings.voice_language) = old
            QMessageBox.warning(self, "Settings could not be saved", str(exc))
            return
        self.accept()
