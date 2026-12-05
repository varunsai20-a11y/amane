"""Manual Vivi face editor backed by the existing companion preview host."""
import math

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QColorDialog, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QSlider, QTabWidget, QVBoxLayout, QWidget,
)

from amane.avatar.vivi_appearance import (
    ACCESSORIES, BODY_CONTROLS, CONTROLS, EYE_CONTROLS, MAKEUP, MATERIAL_TARGETS, STYLES, deform_vivi, parameters,
)
from amane.avatar.vrm_model import validate_model


class ViviCreator(QDialog):
    def __init__(self, controller, store, source, parent, *, estimates=None):
        super().__init__(parent)
        self.setWindowTitle("Create a character")
        self.controller = controller
        self.store = store
        self.source = source
        self.saved_id = None
        self.previewed = False
        self.preview_values = None
        self.preview_checksum = None
        self.angle, self.zoom, self.face_view = 0.0, 1.0, True
        self.previous = (controller._active_renderer_mode, controller.active_character_id)
        self.estimates = parameters(estimates) if estimates is not None else None
        self.history = [parameters({})]
        self.cursor = 0
        self.sliders = {}
        self.slider_values = {}
        self.colours = {}
        self.styles = {}
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.name = QLineEdit("Custom Vivi")
        self.name.setMaxLength(100)
        form.addRow("Name", self.name)
        layout.addLayout(form)
        tabs = QTabWidget()
        layout.addWidget(tabs)
        categories = (
            ("Face", tuple(key for key in CONTROLS if key not in EYE_CONTROLS), ()),
            ("Eyes and brows", EYE_CONTROLS, ("iris_colour", "eyebrow_colour")),
            ("Hair", (), ("hair_colour",)),
            ("Skin and makeup", tuple(MAKEUP), ("skin_tone",)),
            ("Body", tuple(BODY_CONTROLS), ()),
            ("Clothing", (), ("clothing_colour",)),
        )
        for label, geometry, materials in categories:
            page = QWidget()
            section = QFormLayout(page)
            tabs.addTab(page, label)
            for key in geometry:
                self.add_slider(section, key)
            for key in materials:
                button = QPushButton(MATERIAL_TARGETS[key][0])
                button.clicked.connect(lambda _checked, name=key: self.choose_colour(name))
                section.addRow(button)
            style_key = {"Hair": "hair_style", "Clothing": "outfit"}.get(label)
            if style_key:
                selector = QComboBox()
                selector.addItem("Original Vivi")
                identifier, style_label = STYLES[style_key]
                selector.addItem(style_label, identifier)
                selector.currentIndexChanged.connect(self.record_edit)
                self.styles[style_key] = selector
                section.addRow("Style", selector)
                materials += (style_key,)
            reset = QPushButton("Reset category")
            reset.clicked.connect(lambda _checked, keys=geometry + materials: self.apply(
                {key: value for key, value in self.values().items() if key not in keys}))
            section.addRow(reset)
        accessories = QWidget()
        section = QFormLayout(accessories)
        tabs.addTab(accessories, "Accessories")
        self.hair_pin = QComboBox()
        self.hair_pin.addItem("None")
        for key, label in ACCESSORIES.items():
            self.hair_pin.addItem(label, key)
        self.hair_pin.currentIndexChanged.connect(self.record_edit)
        section.addRow("Hair clip", self.hair_pin)
        pin_reset = QPushButton("Reset category")
        pin_reset.clicked.connect(lambda: self.hair_pin.setCurrentIndex(0))
        section.addRow(pin_reset)
        self.add_commands(layout, controller)

    def add_slider(self, form, key):
        label = MAKEUP.get(key) or BODY_CONTROLS.get(key) or CONTROLS[key].label
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(0 if key in MAKEUP else -100, 100)
        slider.setAccessibleName(label)
        self.sliders[key] = slider
        row = QHBoxLayout()
        value = QLabel("0")
        self.slider_values[key] = value
        value.setMinimumWidth(30)
        slider.valueChanged.connect(lambda number, label=value: label.setText(str(number)))
        row.addWidget(slider)
        row.addWidget(value)
        form.addRow(label, row)
        slider.valueChanged.connect(lambda _value, current=slider: self.record_edit()
                                    if not current.isSliderDown() else None)
        slider.sliderReleased.connect(self.record_edit)

    def add_commands(self, layout, controller):
        commands = QHBoxLayout()
        for label, action in (
            ("Undo", lambda: self.move(-1)), ("Redo", lambda: self.move(1)),
            ("Reset", lambda: self.apply({})),
            ("Soft jaw", lambda: self.apply({**self.values(), "jaw_width": -0.45, "chin_shape": -0.25})),
            ("Angular jaw", lambda: self.apply({**self.values(), "jaw_width": 0.45, "chin_shape": 0.25})),
            ("Preview on desktop", self.preview),
        ):
            button = QPushButton(label)
            button.clicked.connect(action)
            commands.addWidget(button)
        layout.addLayout(commands)
        resets = QHBoxLayout()
        for label, keys in (("Reset shape", MATERIAL_TARGETS), ("Reset colours", CONTROLS.keys() | BODY_CONTROLS.keys())):
            button = QPushButton(label)
            button.clicked.connect(lambda _checked, retained=keys: self.apply(
                {key: value for key, value in self.values().items()
                 if key in retained or key in ACCESSORIES or key in MAKEUP or key in STYLES}))
            resets.addWidget(button)
        layout.addLayout(resets)
        if self.estimates is not None:
            restore_estimate = QPushButton("Restore portrait estimates")
            restore_estimate.clicked.connect(lambda: self.apply(self.estimates))
            layout.addWidget(restore_estimate)
            self.apply(self.estimates)
        camera = QHBoxLayout()
        for label, action in (
            ("Face close-up", lambda: self.set_camera(True)),
            ("Full body", lambda: self.set_camera(False)),
            ("Rotate left", lambda: self.adjust_camera(-0.3, 1)),
            ("Rotate right", lambda: self.adjust_camera(0.3, 1)),
            ("Zoom in", lambda: self.adjust_camera(0, 1.15)),
            ("Zoom out", lambda: self.adjust_camera(0, 1 / 1.15)),
        ):
            button = QPushButton(label)
            button.clicked.connect(action)
            camera.addWidget(button)
        layout.addLayout(camera)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.finished.connect(self.restore)
        controller.character_activation_failed.connect(self.status.setText)
        controller.character_selection_changed.connect(self.update_camera)

    def values(self):
        values = parameters({**self.colours, **{key: slider.value() / 100 for key, slider in self.sliders.items()}})
        accessory = self.hair_pin.currentData()
        if accessory is not None:
            values[accessory] = True
        for key, selector in self.styles.items():
            if selector.currentData() is not None:
                values[key] = selector.currentData()
        return values

    def choose_colour(self, key):
        result = QColorDialog.getColor(QColor(self.colours.get(key, "#ffffff")), self, MATERIAL_TARGETS[key][0])
        if result.isValid():
            self.apply({**self.values(), key: result.name()})

    def record_edit(self):
        values = self.values()
        if values != self.history[self.cursor]:
            self.history = (self.history[:self.cursor + 1] + [values])[-100:]
            self.cursor = len(self.history) - 1

    def display(self, values):
        self.colours = {key: values[key] for key in MATERIAL_TARGETS if key in values}
        previous = self.hair_pin.blockSignals(True)
        accessory = next((key for key in ACCESSORIES if values.get(key)), None)
        self.hair_pin.setCurrentIndex(0 if accessory is None else self.hair_pin.findData(accessory))
        self.hair_pin.blockSignals(previous)
        for key, selector in self.styles.items():
            previous = selector.blockSignals(True)
            selector.setCurrentIndex(0 if key not in values else selector.findData(values[key]))
            selector.blockSignals(previous)
        for key, slider in self.sliders.items():
            number = round(values.get(key, 0) * 100)
            previous = slider.blockSignals(True)
            slider.setValue(number)
            slider.blockSignals(previous)
            self.slider_values[key].setText(str(number))

    def apply(self, values):
        self.display(parameters(values))
        self.record_edit()

    def move(self, offset):
        index = self.cursor + offset
        if 0 <= index < len(self.history):
            self.cursor = index
            self.display(self.history[index])

    def preview(self):
        values = self.values()
        if (values == self.preview_values
                and self.controller.active_character_id == "creator-preview"
                and self.controller._requested_character_id == "creator-preview"
                and self.controller._loaded_character_checksum == self.preview_checksum):
            return
        try:
            model = validate_model(deform_vivi(self.source, values))
            if self.controller.preview_creator_model(model):
                self.previewed = True
                self.preview_values = values
                self.preview_checksum = model.sha256
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))

    def update_camera(self):
        if self.controller.active_character_id == "creator-preview":
            self.controller._test_renderer.set_character_view(self.angle, self.zoom, face=self.face_view)

    def set_camera(self, face):
        self.face_view = face
        self.angle, self.zoom = 0, 1
        self.update_camera()

    def adjust_camera(self, angle, zoom):
        self.angle = (self.angle + angle + math.pi) % (2 * math.pi) - math.pi
        self.zoom = min(1.8, max(0.65, self.zoom * zoom))
        self.update_camera()

    def save(self):
        try:
            record = self.store.add_vivi(self.source, self.values(), self.name.text(),
                                         from_portrait=self.estimates is not None)
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))
            return
        self.saved_id = record["id"]
        self.accept()

    def restore(self):
        if (not self.previewed or self.controller._shutting_down
                or "creator-preview" not in (self.controller.active_character_id,
                                             self.controller._requested_character_id)):
            return
        mode, character = self.previous
        if mode == "vrm" and character is not None:
            self.controller.activate_character(character)
        else:
            self.controller.set_test_renderer(mode == "mesh")
