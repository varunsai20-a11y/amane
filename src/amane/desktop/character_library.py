"""Managed VRM library embedded in Appearance Settings."""
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFileDialog, QGridLayout, QHBoxLayout, QInputDialog, QLabel, QListWidget,
    QListWidgetItem, QMessageBox, QPlainTextEdit, QPushButton, QSplitter,
    QVBoxLayout, QWidget,
)

from amane.desktop.appearance_dialog import ImagePreviewWidget


def describe(record):
    license_info = record.get("license", {})
    complexity = record.get("complexity", {})
    capabilities = record.get("capabilities", {})
    dimensions = complexity.get("image_dimensions", [])
    largest = max(dimensions, key=lambda shape: shape[0] * shape[1], default=None)
    return "\n".join((
        record.get("display_name", ""),
        f"VRM 1.0 · {record.get('compatibility', 'Validated VRM 1.0')}",
        "",
        f"Creator: {', '.join(record.get('creator_attribution', []))}",
        f"License: {license_info.get('licenseUrl', 'Unspecified')}",
        f"Avatar use: {license_info.get('avatarPermission', 'Unspecified')}",
        f"Commercial use: {license_info.get('commercialUsage', 'Unspecified')}",
        f"Modification: {license_info.get('modification', 'Unspecified')}",
        f"Redistribution: {license_info.get('allowRedistribution', 'Unspecified')}",
        f"Credit: {license_info.get('creditNotation', 'Unspecified')}",
        *[f"{label}: {license_info.get(key, 'Unspecified')}" for key, label in (
            ("allowExcessivelyViolentUsage", "Violent use"),
            ("allowExcessivelySexualUsage", "Sexual use"),
            ("allowPoliticalOrReligiousUsage", "Political or religious use"),
            ("allowAntisocialOrHateUsage", "Antisocial or hate use"),
        )],
        "",
        f"{complexity.get('vertices', 0):,} vertices · {complexity.get('triangles', 0):,} triangles",
        f"{complexity.get('materials', 0)} materials · {complexity.get('textures', 0)} textures",
        f"Image dimensions: {f'{largest[0]} × {largest[1]} maximum by area' if largest else 'none'}",
        f"{len(capabilities.get('humanoid_bones', []))} humanoid bones · {len(capabilities.get('expression_presets', []))} expression presets",
        "Source: " + record.get("provenance", {}).get("source_filename", "Managed character"),
    ))


class CharacterLibrary(QWidget):
    """Uses the desktop renderer for a temporary preview and its camera controls."""

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.store = controller.avatar_manager.characters
        self._records = {}
        self._preview = None
        self._previous = None
        self._angle = 0.0
        self._zoom = 1.0
        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(180)
        self._preview_timer.timeout.connect(self._capture_preview)

        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        title = QLabel("Character Library")
        title.setObjectName("dialogTitle")
        top.addWidget(title)
        top.addStretch()
        self._button(top, "Create from scratch…", self.create_vivi)
        self._button(top, "Create from portrait…", self.create_from_portrait)
        self._button(top, "Import VRM…", self.import_vrm)
        layout.addLayout(top)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        layout.addWidget(split, 1)
        self.gallery = QListWidget()
        self.gallery.setAccessibleName("Character gallery")
        split.addWidget(self.gallery)
        detail_panel = QWidget()
        detail_layout = QVBoxLayout(detail_panel)
        self.thumbnail = ImagePreviewWidget()
        self.thumbnail.setMinimumSize(QSize(180, 135))
        self.thumbnail.setMaximumHeight(190)
        detail_layout.addWidget(self.thumbnail)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setAccessibleName("Character details")
        detail_layout.addWidget(self.details, 1)
        split.addWidget(detail_panel)
        split.setSizes([235, 420])

        commands = QGridLayout()
        self.activate = self._button(commands, "Activate", self.activate_selected, (0, 0))
        self.preview = self._button(commands, "Preview on desktop", self.preview_selected, (0, 1))
        self.default = self._button(commands, "Set as Startup Default", self.set_default, (0, 2))
        self.rename = self._button(commands, "Rename…", self.rename_selected, (1, 0))
        self.duplicate = self._button(commands, "Duplicate", self.duplicate_selected, (1, 1))
        self.remove = self._button(commands, "Remove…", self.remove_selected, (1, 2))
        self._button(commands, "Restore Default Amane", self.restore_default, (1, 3))
        layout.addLayout(commands)

        view = QHBoxLayout()
        self.view_buttons = [
            self._button(view, "Rotate left", lambda: self.adjust_view(-0.35, 1)),
            self._button(view, "Rotate right", lambda: self.adjust_view(0.35, 1)),
            self._button(view, "Zoom in", lambda: self.adjust_view(0, 1.15)),
            self._button(view, "Zoom out", lambda: self.adjust_view(0, 1 / 1.15)),
            self._button(view, "Reset view", self.reset_view),
        ]
        layout.addLayout(view)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        self.gallery.currentItemChanged.connect(self.selection_changed)
        controller.character_selection_changed.connect(self.sync_state)
        controller.character_activation_failed.connect(self.status.setText)
        controller.avatar_manager.profiles_updated.connect(self.refresh)
        self.refresh()

    def create_from_portrait(self):
        from amane.avatar.anime_landmarks import load_portrait
        from amane.desktop.portrait_alignment import PortraitAlignment

        filename, _ = QFileDialog.getOpenFileName(self, "Select a local anime portrait", "", "Images (*.png *.jpg *.jpeg)")
        if not filename:
            return
        try:
            rgb = load_portrait(filename)
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))
            return
        alignment = PortraitAlignment(rgb, self)
        del rgb
        alignment.exec()
        estimates = alignment.parameters
        alignment.release_image()
        alignment.deleteLater()
        if estimates is not None:
            self._open_vivi(estimates)

    def create_vivi(self):
        self._open_vivi()

    def _open_vivi(self, estimates=None):
        from amane.avatar.vivi_appearance import deform_vivi
        from amane.desktop.vivi_creator import ViviCreator

        try:
            try:
                source = self.store.read_vivi_base()
            except FileNotFoundError:
                filename, _ = QFileDialog.getOpenFileName(self, "Select the migrated Vivi base", "", "VRM (*.vrm)")
                if not filename:
                    return
                source = self.store.read_vivi_base(filename)
            deform_vivi(source, {})
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))
            return
        self.finish_preview()
        creator = ViviCreator(self.controller, self.store, source, self, estimates=estimates)
        creator.exec()
        if creator.saved_id:
            self.refresh(creator.saved_id)
        creator.deleteLater()

    def _button(self, layout, caption, callback, position=()):
        button = QPushButton(caption)
        button.clicked.connect(callback)
        layout.addWidget(button, *position)
        return button

    def selected_id(self):
        current = self.gallery.currentItem()
        return current.data(Qt.ItemDataRole.UserRole) if current else None

    def refresh(self, preferred=None):
        selected = preferred or self.selected_id() or "2d:"
        self._records = {}
        self.gallery.blockSignals(True)
        self.gallery.clear()
        self._add("2d:", "Default Amane", "Procedural 2D")
        for profile in self.controller.avatar_manager.list_profiles():
            self._add("2d:" + profile.profile_id, profile.name, "Imported 2D")
        try:
            for record in self.store.list_records():
                self._records[record["id"]] = record
                self._add(record["id"], record["display_name"], "VRM 1.0")
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))
        for row in range(self.gallery.count()):
            if self.gallery.item(row).data(Qt.ItemDataRole.UserRole) == selected:
                self.gallery.setCurrentRow(row)
                break
        if self.gallery.currentRow() < 0:
            self.gallery.setCurrentRow(0)
        self.gallery.blockSignals(False)
        self.selection_changed()

    def _add(self, key, name, kind):
        item = QListWidgetItem()
        item.setData(Qt.ItemDataRole.UserRole, key)
        item.setData(Qt.ItemDataRole.UserRole + 1, f"{name}\n{kind}")
        self.gallery.addItem(item)

    def sync_state(self):
        active = self.controller.active_character_id
        mode = self.controller._active_renderer_mode
        current_2d = self.controller.avatar_manager.get_active_profile()
        profile_id = current_2d.profile_id if current_2d else ""
        configured = self.controller.settings.default_character_id or ("2d:" + profile_id)
        active_key = active if mode else ("2d:" + profile_id)
        pending = self.controller._requested_character_id
        for row in range(self.gallery.count()):
            item = self.gallery.item(row)
            key = item.data(Qt.ItemDataRole.UserRole)
            caption = item.data(Qt.ItemDataRole.UserRole + 1)
            badges = []
            if key == active_key:
                badges.append("Active")
            elif key == pending:
                badges.append("Loading")
            if key == configured:
                badges.append("Startup default")
            if badges:
                caption += " · " + " · ".join(badges)
            item.setText(caption)
        for button in self.view_buttons:
            button.setEnabled(active is not None and active == self.selected_id())

    def selection_changed(self, *_):
        key = self.selected_id()
        record = self._records.get(key, {})
        is_vrm = bool(record.get("model_location"))
        is_2d = bool(key and key.startswith("2d:"))
        self.activate.setEnabled(is_vrm or is_2d)
        self.preview.setEnabled(is_vrm)
        self.default.setEnabled(is_vrm or is_2d)
        self.rename.setEnabled(is_vrm)
        self.duplicate.setEnabled(is_vrm and record.get("license", {}).get("allowRedistribution") is True)
        self.remove.setEnabled(is_vrm)
        self.thumbnail.set_pixmap(None, "No embedded thumbnail")
        if is_vrm:
            self.details.setPlainText(describe(record))
            if record.get("thumbnail") or record.get("license", {}).get("thumbnailImage") is not None:
                try:
                    image = self.store.load(key).thumbnail()
                    pixmap = QPixmap()
                    if image and pixmap.loadFromData(image):
                        self.thumbnail.set_pixmap(pixmap)
                except (OSError, ValueError) as exc:
                    self.status.setText(str(exc))
        elif is_2d:
            profile = self.controller.avatar_manager.get_profile(key[3:]) if key[3:] else None
            self.details.setPlainText(
                "Imported 2D artwork. Use the 2D Artwork tab to edit this profile."
                if profile else "Amane’s built-in procedural avatar."
            )
            if profile:
                self.thumbnail.set_image_path(profile.get_effective_asset_path())
        else:
            self.details.setPlainText(record.get("compatibility", "Select a character."))
        self.sync_state()

    def import_vrm(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Import a local VRM 1.0 model", "", "VRM model (*.vrm)")
        if not filename:
            return
        try:
            model = self.store.inspect(Path(filename))
            message = describe({"display_name": model.metadata["name"], "license": model.metadata,
                                "creator_attribution": model.metadata["authors"],
                                "capabilities": model.capabilities, "complexity": model.complexity})
            dialog = QMessageBox(QMessageBox.Icon.Question, "Confirm VRM import",
                                  "Copy this original model into your local library?",
                                  QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, self)
            dialog.setDefaultButton(QMessageBox.StandardButton.No)
            dialog.setTextFormat(Qt.TextFormat.PlainText)
            dialog.setDetailedText(message)
            dialog.setInformativeText(
                f"{model.metadata['name']} · {', '.join(model.metadata['authors'])}\n"
                f"{model.complexity['triangles']:,} triangles · VRM Public License 1.0\n"
                "Review the embedded permissions in Show Details before confirming."
            )
            if dialog.exec() != QMessageBox.StandardButton.Yes:
                return
            record = self.store.add(model, source_name=Path(filename).name)
            self.refresh(record["id"])
            self.status.setText("Model imported. Select Activate or Preview on desktop to display it.")
        except (OSError, ValueError) as exc:
            self.status.setText(f"VRM import rejected. {exc}")

    def activate_selected(self):
        key = self.selected_id()
        if not key:
            return
        if key.startswith("2d:"):
            self.controller.set_test_renderer(False)
            self.controller.avatar_manager.set_active_profile(key[3:] or None)
        elif not self.controller.activate_character(key):
            return
        self._preview = self._previous = None
        self._preview_timer.stop()
        self.reset_view()

    def preview_selected(self):
        key = self.selected_id()
        if key not in self._records:
            return
        if not self._preview:
            self._previous = (self.controller._active_renderer_mode, self.controller.active_character_id)
        self._preview = key
        self._angle, self._zoom = 0, 1
        if self.controller.activate_character(key):
            self.status.setText("Preview appears in the companion. Activate to keep it when you close this dialog.")
            self._preview_timer.start()

    def finish_preview(self):
        self._preview_timer.stop()
        if self._preview and not self.controller._shutting_down:
            mode, previous = self._previous
            self._preview = self._previous = None
            if mode == "vrm" and previous is not None:
                self.controller.activate_character(previous)
                self.reset_view()
            else:
                self.controller.set_test_renderer(mode == "mesh")

    def _capture_preview(self):
        if (self.isVisible() and self._preview == self.selected_id() == self.controller.active_character_id
                and self.controller.companion.isVisible()):
            renderer = self.controller._test_renderer
            if renderer is not None and hasattr(renderer, "request_snapshot"):
                from weakref import ref
                from shiboken6 import isValid
                panel = ref(self)
                def update(image):
                    target = panel()
                    if target is not None and isValid(target) and target.isVisible() and not image.isNull():
                        target.thumbnail.set_pixmap(image)
                renderer.request_snapshot(update)
            else:
                self.thumbnail.set_pixmap(self.controller.companion.grab())

    def adjust_view(self, angle, zoom):
        import math

        self._angle = (self._angle + angle + math.pi) % (2 * math.pi) - math.pi
        self._zoom = min(1.8, max(0.65, self._zoom * zoom))
        if self.controller.active_character_id == self.selected_id() and self.controller._test_renderer:
            self.controller._test_renderer.set_character_view(self._angle, self._zoom)

    def reset_view(self):
        self._angle, self._zoom = 0, 1
        if self.controller.active_character_id and self.controller._test_renderer:
            self.controller._test_renderer.set_character_view(0, 1)

    def set_default(self):
        key = self.selected_id()
        if not key:
            return
        if key.startswith("2d:"):
            self.activate_selected()
            key = None
        else:
            try:
                self.store.load(key)
            except (OSError, ValueError) as exc:
                self.status.setText(str(exc))
                return
        self.controller.settings.default_character_id = key
        self.controller.settings.save()
        self.sync_state()
        self.status.setText("Startup default saved.")

    def rename_selected(self):
        key = self.selected_id()
        name, accepted = QInputDialog.getText(self, "Rename character", "Display name",
                                               text=self._records[key]["display_name"])
        if accepted:
            try:
                self.store.rename(key, name)
                self.refresh(key)
                self.status.setText("Character renamed.")
            except (OSError, ValueError) as exc:
                self.status.setText(str(exc))

    def duplicate_selected(self):
        try:
            record = self.store.duplicate(self.selected_id())
            self.refresh(record["id"])
            self.status.setText("Independent character profile created.")
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))

    def remove_selected(self):
        key = self.selected_id()
        decision = QMessageBox.question(
            self, "Remove local character", "Remove this managed profile and its stored model copy?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if decision != QMessageBox.StandardButton.Yes:
            return
        if key in (self.controller.active_character_id, self.controller._requested_character_id):
            self.restore_default(clear_default=False)
        if key == self.controller.settings.default_character_id:
            self.controller.settings.default_character_id = None
            self.controller.settings.save()
        try:
            self.store.remove(key)
            self.controller.evict_character(key)
            self.refresh()
            self.status.setText("Managed character removed.")
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))

    def restore_default(self, *, clear_default=True):
        self._preview = self._previous = None
        self.controller.set_test_renderer(False)
        if clear_default:
            self.controller.settings.default_character_id = None
        self.controller.avatar_manager.restore_default_avatar()
        if clear_default:
            self.controller.settings.save()
        self.refresh("2d:")
        self.status.clear()
