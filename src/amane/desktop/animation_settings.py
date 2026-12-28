"""Animation preferences and bounded previews on the active companion host."""
import json
from weakref import ref

from PySide6.QtCore import Qt, QSignalBlocker, QTimer
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QHBoxLayout, QLabel, QPushButton,
    QSlider, QVBoxLayout, QWidget,
)
from shiboken6 import isValid

from amane.desktop.appearance_dialog import ImagePreviewWidget


class AnimationSettings(QWidget):
    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.flags = {}
        for key, text in (
            ("idle", "Natural idle and gaze"), ("blink", "Automatic blinking"),
            ("expressions", "Facial expressions"), ("gestures", "Procedural gestures"),
        ):
            checkbox = self.flags[key] = QCheckBox(text)
            checkbox.clicked.connect(self._save)
            form.addRow(checkbox)
        self.reduced = QCheckBox("Reduced motion")
        self.reduced.clicked.connect(controller.set_reduced_motion)
        form.addRow(self.reduced)
        self.intensity = QSlider(Qt.Orientation.Horizontal)
        self.intensity.setRange(0, 100)
        self.intensity.setAccessibleName("Animation intensity")
        self.intensity.valueChanged.connect(self._save)
        self.intensity_value = QLabel()
        slider = QHBoxLayout()
        slider.addWidget(self.intensity, 1)
        slider.addWidget(self.intensity_value)
        form.addRow("Intensity", slider)
        self.lip_sync = QCheckBox("Speech mouth movement")
        self.lip_sync.setChecked(controller.settings.lip_sync)
        self.lip_sync.clicked.connect(self._save_speech)
        form.addRow(self.lip_sync)
        self.mouth_intensity = QSlider(Qt.Orientation.Horizontal)
        self.mouth_intensity.setRange(0, 100)
        self.mouth_intensity.setValue(round(controller.settings.mouth_intensity * 100))
        self.mouth_intensity.setAccessibleName("Mouth movement intensity")
        self.mouth_intensity.valueChanged.connect(self._save_speech)
        form.addRow("Mouth intensity", self.mouth_intensity)
        layout.addLayout(form)
        self.preview = ImagePreviewWidget()
        self.preview.setMinimumHeight(140)
        self.preview.set_pixmap(None, "Expression and gesture preview")
        layout.addWidget(self.preview, 1)

        self.choices = {}
        self.play = {}
        for kind, text in (("expression", "Expression"), ("gesture", "Gesture")):
            row = QHBoxLayout()
            combo = self.choices[kind] = QComboBox()
            combo.setAccessibleName(text)
            button = self.play[kind] = QPushButton(f"Preview {kind}")
            button.clicked.connect(lambda _checked=False, kind=kind: self._play(kind))
            row.addWidget(combo, 1)
            row.addWidget(button)
            layout.addLayout(row)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.speech_status = QLabel("Activate a VRM to check mouth support.")
        layout.addWidget(self.speech_status)
        speech_row = QHBoxLayout()
        for code, language in (("en", "English"), ("ja", "Japanese")):
            button = QPushButton(f"Test {language} speech")
            button.clicked.connect(lambda _=False, code=code: self._test_speech(code))
            speech_row.addWidget(button)
        layout.addLayout(speech_row)
        layout.addWidget(self.status)
        self.snapshot = QTimer(self)
        self.snapshot.setInterval(85)
        self.snapshot.timeout.connect(self._capture)
        self.end_preview = QTimer(self)
        self.end_preview.setSingleShot(True)
        self.end_preview.timeout.connect(self.snapshot.stop)
        controller.animation_preferences_changed.connect(self._refresh)
        controller.character_selection_changed.connect(self._refresh)
        self._refresh()

    def _save_speech(self, *_):
        self.controller.settings.lip_sync = self.lip_sync.isChecked()
        self.controller.settings.mouth_intensity = self.mouth_intensity.value() / 100
        self.controller.settings.save()
        self.controller._update_speech()

    def _test_speech(self, language):
        if self.controller.backend_bridge.preview_speech(language):
            self.snapshot.start()
            self.end_preview.start(10000)
        else:
            self.speech_status.setText("Finish or stop the active voice session first.")

    def _save(self, *_):
        options = {name: check.isChecked() for name, check in self.flags.items()}
        options["intensity"] = self.intensity.value() / 100
        self.controller.set_animation_preferences(options)

    def _refresh(self):
        settings = self.controller.settings
        for name, checkbox in self.flags.items():
            checkbox.setChecked(settings.animation[name])
        self.reduced.setChecked(settings.reduced_motion)
        with QSignalBlocker(self.intensity):
            self.intensity.setValue(round(settings.animation["intensity"] * 100))
        self.intensity_value.setText(f"{self.intensity.value()}%")
        for button in self.play.values():
            button.setEnabled(False)
        renderer = self.controller._test_renderer
        if not self.controller.active_character_id or renderer is None:
            self.status.setText("Activate a VRM character to preview its supported animation.")
            return
        if settings.reduced_motion or not settings.animation["intensity"]:
            self.status.setText("Procedural animation is paused by the current preferences.")
            self.snapshot.stop()
            return
        if not self.isVisible():
            return
        panel = ref(self)
        character_id = self.controller.active_character_id

        def update_choices(result):
            target = panel()
            if (target is None or not isValid(target) or target.controller._test_renderer is not renderer
                    or target.controller.active_character_id != character_id):
                return
            capability = json.loads(result) if isinstance(result, str) else None
            if not capability:
                return
            names = capability.get("mouth", [])
            target.speech_status.setText(f"Audio-driven mouth: {names[0]}" if names
                                         else "This model has no compatible mouth expression.")
            active = target.controller.settings
            can_play = not active.reduced_motion and active.animation["intensity"] > 0
            expressions = [name for name in ("neutral", "happy", "sad", "angry", "relaxed", "surprised")
                           if name == "neutral" or name in capability["supported"]]
            gestures = (["nod", "tilt", "acknowledge"] if capability["head"] is not None else [])
            if capability["wave"]:
                gestures.append("wave")
            for kind, values, flag in (("expression", expressions, "expressions"),
                                        ("gesture", gestures, "gestures")):
                combo = target.choices[kind]
                previous = combo.currentText()
                combo.clear()
                combo.addItems(values)
                if previous in values:
                    combo.setCurrentText(previous)
                target.play[kind].setEnabled(bool(values and active.animation[flag] and can_play))
            target.status.clear()

        renderer.animation_capabilities(update_choices)

    def showEvent(self, event):
        super().showEvent(event)
        self._refresh()

    def hideEvent(self, event):
        self.snapshot.stop()
        self.end_preview.stop()
        super().hideEvent(event)

    def _capture(self):
        if self.isVisible() and self.controller.active_character_id and self.controller.companion.isVisible():
            renderer = self.controller._test_renderer
            if renderer is not None and hasattr(renderer, "request_snapshot"):
                panel = ref(self)
                def update(image):
                    target = panel()
                    if target is not None and isValid(target) and target.isVisible() and not image.isNull():
                        target.preview.set_pixmap(image)
                renderer.request_snapshot(update)
            else:
                self.preview.set_pixmap(self.controller.companion.grab())
        else:
            self.snapshot.stop()

    def _play(self, kind):
        renderer = self.controller._test_renderer
        if renderer is None:
            return
        panel = ref(self)

        def started(ok):
            target = panel()
            if (target is None or not isValid(target) or not target.isVisible()
                    or renderer is not target.controller._test_renderer):
                return
            if ok:
                target.status.clear()
                target.snapshot.start()
                target.end_preview.start(2450)
            else:
                target.status.setText("This preview is unavailable for the active character.")

        renderer.preview_animation(kind, self.choices[kind].currentText(), started)
