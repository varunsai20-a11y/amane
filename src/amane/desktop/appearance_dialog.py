"""Appearance Settings Dialog for Amane Desktop Companion.

Enables full customization of character appearance with absolute byte fidelity:
- Native Windows file picker for PNG, JPG/JPEG, and WebP import.
- Live preview showing the exact imported artwork or processed transparent silhouette.
- Optional non-destructive background removal preserving white clothing and lineart.
- Seamless switching between Original and Transparent display modes.
- Profile library management (activation, renaming, safe deletion).
- Default procedural avatar restoration.
- Modern dark/light theme integration matching Amane aesthetics.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QPainter,
    QPixmap,
    QStandardItem,
    QStandardItemModel,
)
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListView,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpacerItem,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from amane.avatar.character_profile import CharacterProfile
from amane.avatar.importer import (
    AvatarImportError,
    CorruptedImageError,
    UnsupportedFormatError,
)
from amane.avatar.manager import AvatarManager
from amane.avatar.renderers.base import CharacterState
from amane.avatar.renderers.original_image_renderer import OriginalImageRenderer
from amane.desktop.themes import DARK_PALETTE, ThemePalette

logger = logging.getLogger(__name__)


class ImagePreviewWidget(QWidget):
    """Widget for previewing character artwork preserving aspect ratio and transparency."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setMinimumSize(220, 260)
        self._pixmap: QPixmap | None = None
        self._empty_message: str = "Select a character to preview"
        self._show_checkerboard: bool = True

    def set_pixmap(self, pixmap: QPixmap | None, empty_message: str = "") -> None:
        """Set preview pixmap or empty placeholder text."""
        self._pixmap = pixmap
        self._empty_message = empty_message or "No image selected"
        self.update()

    def set_image_path(self, path: Path | str | None) -> None:
        """Load image directly from path for preview."""
        if path and Path(path).is_file():
            self._pixmap = QPixmap(str(path))
            self._empty_message = ""
        else:
            self._pixmap = None
            self._empty_message = "Image not found"
        self.update()

    def paintEvent(self, event: Any) -> None:
        """Render preview with transparent checkerboard and soft rounded card."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)

        w = self.width()
        h = self.height()

        # Rounded card background
        card_rect = QRect(0, 0, w, h)
        painter.setBrush(QColor(11, 19, 43, 200))
        painter.setPen(QColor(72, 202, 228, 60))
        painter.drawRoundedRect(card_rect, 10, 10)

        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor(148, 163, 184))
            font = QFont("Segoe UI", 10)
            painter.setFont(font)
            painter.drawText(card_rect, Qt.AlignCenter | Qt.TextWordWrap, self._empty_message)
            return

        # Aspect-ratio preserved scale
        orig_w = self._pixmap.width()
        orig_h = self._pixmap.height()
        if orig_w <= 0 or orig_h <= 0:
            return

        margin = 12
        avail_w = max(10, w - margin * 2)
        avail_h = max(10, h - margin * 2)

        scale = min(avail_w / orig_w, avail_h / orig_h)
        dest_w = int(orig_w * scale)
        dest_h = int(orig_h * scale)
        dest_x = (w - dest_w) // 2
        dest_y = (h - dest_h) // 2

        target_rect = QRect(dest_x, dest_y, dest_w, dest_h)

        # Draw subtle checkerboard pattern inside the artwork box to reveal transparency
        if self._show_checkerboard:
            tile_size = 14
            painter.save()
            painter.setClipRect(target_rect)
            c1 = QColor(22, 33, 62)
            c2 = QColor(15, 23, 42)
            for ty in range(dest_y, dest_y + dest_h, tile_size):
                for tx in range(dest_x, dest_x + dest_w, tile_size):
                    use_c1 = ((tx - dest_x) // tile_size + (ty - dest_y) // tile_size) % 2 == 0
                    painter.fillRect(tx, ty, tile_size, tile_size, c1 if use_c1 else c2)
            painter.restore()

        painter.drawPixmap(target_rect, self._pixmap)


class AppearanceDialog(QDialog):
    """Appearance and Character Avatar Settings Dialog."""

    avatar_changed = Signal(object)  # Emits new active CharacterProfile or None
    restore_default_requested = Signal()

    def __init__(
        self,
        manager: AvatarManager,
        palette: ThemePalette | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.manager: AvatarManager = manager
        self.palette: ThemePalette = palette or DARK_PALETTE

        self.setWindowTitle("Amane — Character Appearance Settings")
        self.setMinimumSize(740, 580)
        self.resize(780, 620)
        self.setModal(True)

        self._selected_profile_id: str | None = None
        self._preview_mode: str = "CURRENT"  # "CURRENT", "ORIGINAL", "TRANSPARENT"
        self._init_ui()
        self._apply_stylesheet()
        self.refresh_profile_list()

    def _init_ui(self) -> None:
        """Construct the appearance dialog layout."""
        shell = QVBoxLayout(self)
        self._tabs = QTabWidget(self)
        shell.addWidget(self._tabs)
        artwork = QWidget()
        self._tabs.addTab(artwork, "2D Artwork")
        main_layout = QVBoxLayout(artwork)
        main_layout.setContentsMargins(18, 18, 18, 18)
        main_layout.setSpacing(14)

        # Header title
        header_layout = QHBoxLayout()
        title_label = QLabel("Character Appearance")
        title_label.setObjectName("dialogTitle")
        font_title = QFont("Segoe UI", 14)
        font_title.setBold(True)
        title_label.setFont(font_title)
        header_layout.addWidget(title_label)

        header_layout.addStretch()

        import_btn = QPushButton("+ Import Character Image")
        import_btn.setObjectName("importButton")
        import_btn.clicked.connect(self._on_import_clicked)
        header_layout.addWidget(import_btn)

        main_layout.addLayout(header_layout)

        # Body splitter: Left list vs Right preview & metadata
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left panel: Profile selection list
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 8, 0)
        left_layout.setSpacing(8)

        list_label = QLabel("Available Profiles:")
        font_sub = QFont("Segoe UI", 9)
        font_sub.setBold(True)
        list_label.setFont(font_sub)
        left_layout.addWidget(list_label)

        self.profile_list = QListView()
        self.profile_list.setObjectName("profileList")
        self.profile_model = QStandardItemModel(self.profile_list)
        self.profile_list.setModel(self.profile_model)
        self.profile_list.clicked.connect(self._on_profile_selected)
        left_layout.addWidget(self.profile_list)

        splitter.addWidget(left_widget)

        # Right panel: Preview & details
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(8, 0, 0, 0)
        right_layout.setSpacing(8)

        # Preview header bar with view toggles
        preview_bar = QHBoxLayout()
        preview_label = QLabel("Artwork Preview:")
        preview_label.setFont(font_sub)
        preview_bar.addWidget(preview_label)

        preview_bar.addStretch()

        self.btn_view_current = QPushButton("Active")
        self.btn_view_current.setObjectName("previewToggleBtn")
        self.btn_view_current.clicked.connect(lambda: self._set_preview_view("CURRENT"))
        preview_bar.addWidget(self.btn_view_current)

        self.btn_view_orig = QPushButton("Original")
        self.btn_view_orig.setObjectName("previewToggleBtn")
        self.btn_view_orig.clicked.connect(lambda: self._set_preview_view("ORIGINAL"))
        preview_bar.addWidget(self.btn_view_orig)

        self.btn_view_trans = QPushButton("Transparent")
        self.btn_view_trans.setObjectName("previewToggleBtn")
        self.btn_view_trans.clicked.connect(lambda: self._set_preview_view("TRANSPARENT"))
        preview_bar.addWidget(self.btn_view_trans)

        right_layout.addLayout(preview_bar)

        self.preview_widget = ImagePreviewWidget()
        right_layout.addWidget(self.preview_widget, stretch=1)

        # Metadata panel
        self.meta_frame = QFrame()
        self.meta_frame.setObjectName("metaFrame")
        meta_layout = QVBoxLayout(self.meta_frame)
        meta_layout.setContentsMargins(12, 8, 12, 8)
        meta_layout.setSpacing(4)

        self.meta_name_label = QLabel("Name: Default Procedural Avatar")
        font_mname = QFont("Segoe UI", 10)
        font_mname.setBold(True)
        self.meta_name_label.setFont(font_mname)
        meta_layout.addWidget(self.meta_name_label)

        self.meta_info_label = QLabel("Dimensions: Vector Dynamic | Format: Procedural")
        font_minfo = QFont("Segoe UI", 9)
        self.meta_info_label.setFont(font_minfo)
        meta_layout.addWidget(self.meta_info_label)

        self.meta_status_label = QLabel("Status: ● Active")
        font_mstatus = QFont("Segoe UI", 9)
        font_mstatus.setBold(True)
        self.meta_status_label.setFont(font_mstatus)
        meta_layout.addWidget(self.meta_status_label)

        right_layout.addWidget(self.meta_frame)

        # Background Removal Control Panel
        self.bg_frame = QFrame()
        self.bg_frame.setObjectName("bgFrame")
        bg_layout = QVBoxLayout(self.bg_frame)
        bg_layout.setContentsMargins(12, 8, 12, 8)
        bg_layout.setSpacing(6)

        bg_header = QHBoxLayout()
        bg_title = QLabel("Floating Transparency:")
        font_bg = QFont("Segoe UI", 9)
        font_bg.setBold(True)
        bg_title.setFont(font_bg)
        bg_header.addWidget(bg_title)

        self.bg_state_badge = QLabel("Original Unprocessed")
        self.bg_state_badge.setObjectName("badgeState")
        bg_header.addWidget(self.bg_state_badge)
        bg_header.addStretch()
        bg_layout.addLayout(bg_header)

        bg_btn_row = QHBoxLayout()
        bg_btn_row.setSpacing(8)

        self.remove_bg_btn = QPushButton("✨ Remove Background")
        self.remove_bg_btn.setObjectName("accentActionBtn")
        self.remove_bg_btn.clicked.connect(self._on_remove_bg_clicked)
        bg_btn_row.addWidget(self.remove_bg_btn)

        self.apply_trans_btn = QPushButton("Use Transparent")
        self.apply_trans_btn.setObjectName("secondaryButton")
        self.apply_trans_btn.clicked.connect(self._on_apply_transparent_clicked)
        bg_btn_row.addWidget(self.apply_trans_btn)

        self.restore_orig_btn = QPushButton("Use Original")
        self.restore_orig_btn.setObjectName("secondaryButton")
        self.restore_orig_btn.clicked.connect(self._on_restore_original_clicked)
        bg_btn_row.addWidget(self.restore_orig_btn)

        bg_btn_row.addStretch()
        bg_layout.addLayout(bg_btn_row)
        right_layout.addWidget(self.bg_frame)

        # Profile actions toolbar
        actions_layout = QHBoxLayout()
        actions_layout.setSpacing(8)

        self.apply_btn = QPushButton("Set Active")
        self.apply_btn.setObjectName("applyButton")
        self.apply_btn.clicked.connect(self._on_apply_clicked)
        actions_layout.addWidget(self.apply_btn)

        self.rename_btn = QPushButton("Rename")
        self.rename_btn.setObjectName("secondaryButton")
        self.rename_btn.clicked.connect(self._on_rename_clicked)
        actions_layout.addWidget(self.rename_btn)

        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setObjectName("dangerButton")
        self.delete_btn.clicked.connect(self._on_delete_clicked)
        actions_layout.addWidget(self.delete_btn)

        actions_layout.addStretch()

        self.default_btn = QPushButton("Restore Default Amane")
        self.default_btn.setObjectName("secondaryButton")
        self.default_btn.clicked.connect(self._on_restore_default_clicked)
        actions_layout.addWidget(self.default_btn)

        right_layout.addLayout(actions_layout)

        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)

        main_layout.addWidget(splitter, stretch=1)

        # Dialog bottom close button
        bottom_layout = QHBoxLayout()
        bottom_layout.addStretch()
        close_btn = QPushButton("Close")
        close_btn.setObjectName("closeButton")
        close_btn.clicked.connect(self.accept)
        bottom_layout.addWidget(close_btn)
        main_layout.addLayout(bottom_layout)

    def add_character_library(self, library: QWidget) -> None:
        self._tabs.insertTab(0, library, "Character Library")
        self._tabs.setCurrentWidget(library)
        self._tabs.currentChanged.connect(
            lambda index: library.finish_preview() if self._tabs.widget(index) is not library else None
        )

    def add_animation_settings(self, animation: QWidget) -> None:
        self._tabs.addTab(animation, "Animation")

    def _apply_stylesheet(self) -> None:
        """Apply modern dark theme to appearance dialog."""
        self.setStyleSheet(f"""
            QDialog {{
                background-color: {self.palette.bg_card};
                color: {self.palette.text_primary};
                font-family: 'Segoe UI', sans-serif;
            }}
            #dialogTitle {{
                color: {self.palette.accent_secondary};
            }}
            #profileList {{
                background-color: {self.palette.bg_secondary};
                color: {self.palette.text_primary};
                border: 1px solid rgba(72, 202, 228, 0.3);
                border-radius: 8px;
                padding: 6px;
                font-size: 13px;
            }}
            #profileList::item {{
                padding: 8px 12px;
                border-radius: 6px;
                margin-bottom: 3px;
            }}
            #profileList::item:selected {{
                background-color: {self.palette.accent_subtle};
                color: {self.palette.accent_secondary};
                border: 1px solid {self.palette.accent_secondary};
            }}
            #metaFrame, #bgFrame {{
                background-color: {self.palette.bg_secondary};
                border: 1px solid rgba(72, 202, 228, 0.25);
                border-radius: 8px;
            }}
            #badgeState {{
                color: {self.palette.accent_primary};
                font-weight: 600;
                font-size: 11px;
                padding: 2px 6px;
                border-radius: 4px;
                background-color: {self.palette.accent_subtle};
            }}
            QPushButton {{
                background-color: {self.palette.bg_secondary};
                color: {self.palette.text_primary};
                border: 1px solid rgba(72, 202, 228, 0.35);
                border-radius: 6px;
                padding: 7px 14px;
                font-size: 12px;
                font-weight: 500;
            }}
            QPushButton:hover {{
                background-color: {self.palette.accent_subtle};
                border-color: {self.palette.accent_primary};
            }}
            #previewToggleBtn {{
                padding: 3px 10px;
                font-size: 11px;
            }}
            #accentActionBtn {{
                background-color: {self.palette.accent_subtle};
                color: {self.palette.accent_secondary};
                border: 1px solid {self.palette.accent_secondary};
                font-weight: 600;
            }}
            #accentActionBtn:hover {{
                background-color: {self.palette.accent_primary};
                color: #FFFFFF;
            }}
            #importButton, #applyButton {{
                background-color: {self.palette.accent_primary};
                color: #FFFFFF;
                font-weight: 600;
                border: none;
            }}
            #importButton:hover, #applyButton:hover {{
                background-color: {self.palette.accent_secondary};
            }}
            #dangerButton {{
                color: {self.palette.status_error};
                border-color: rgba(230, 57, 70, 0.4);
            }}
            #dangerButton:hover {{
                background-color: rgba(230, 57, 70, 0.2);
                border-color: {self.palette.status_error};
            }}
        """)

    def refresh_profile_list(self) -> None:
        """Populate profile list from library."""
        self.profile_model.clear()

        active_prof = self.manager.get_active_profile()
        active_id = active_prof.profile_id if active_prof else None

        # 1. Default Procedural Amane entry
        default_item = QStandardItem("Default Amane (Procedural Avatar)")
        default_item.setData("__default__", Qt.UserRole)
        if active_id is None:
            default_item.setText("Default Amane (Procedural Avatar)  ★ Active")
            default_item.setForeground(QColor(0, 180, 216))
        self.profile_model.appendRow(default_item)

        # 2. User imported profiles
        profiles = self.manager.list_profiles()
        selected_index = 0

        for idx, prof in enumerate(profiles, start=1):
            title = prof.name
            if prof.is_active:
                mode_str = "Transparent" if prof.active_display_mode == "TRANSPARENT" else "Original"
                title += f"  ★ Active ({mode_str})"
            item = QStandardItem(title)
            item.setData(prof.profile_id, Qt.UserRole)
            if prof.is_active:
                item.setForeground(QColor(0, 180, 216))
            self.profile_model.appendRow(item)

            if prof.profile_id == self._selected_profile_id:
                selected_index = idx

        # Select target index
        index = self.profile_model.index(selected_index, 0)
        self.profile_list.setCurrentIndex(index)
        self._update_selection_details(index.data(Qt.UserRole))

    def _on_profile_selected(self, index: Any) -> None:
        """Handle selection change in profile list."""
        pid = index.data(Qt.UserRole)
        self._selected_profile_id = pid
        self._update_selection_details(pid)

    def _set_preview_view(self, mode: str) -> None:
        """Switch preview display mode: CURRENT, ORIGINAL, or TRANSPARENT."""
        self._preview_mode = mode
        self._update_selection_details(self._selected_profile_id)

    def _update_selection_details(self, pid: str | None) -> None:
        """Update right-side preview, metadata, and transparency controls."""
        active_prof = self.manager.get_active_profile()
        active_id = active_prof.profile_id if active_prof else None

        if pid == "__default__" or pid is None:
            self.preview_widget.set_pixmap(
                None,
                empty_message="[Default Procedural Amane Avatar]\nVector rendered with state expressions & breathing.",
            )
            self.meta_name_label.setText("Name: Default Procedural Avatar")
            self.meta_info_label.setText("Format: Vector Graphic (Procedural) | Scale: Dynamic")
            is_active = (active_id is None)
            self.meta_status_label.setText("Status: " + ("● ACTIVE" if is_active else "○ Inactive"))
            self.meta_status_label.setStyleSheet(
                f"color: {self.palette.status_idle if is_active else self.palette.text_secondary};"
            )
            self.rename_btn.setEnabled(False)
            self.delete_btn.setEnabled(False)
            self.apply_btn.setEnabled(not is_active)

            self.bg_frame.setEnabled(False)
            self.bg_state_badge.setText("N/A")
            self.btn_view_current.setEnabled(False)
            self.btn_view_orig.setEnabled(False)
            self.btn_view_trans.setEnabled(False)
            return

        profile = self.manager.get_profile(pid)
        if not profile:
            return

        self.bg_frame.setEnabled(True)
        self.btn_view_current.setEnabled(True)
        self.btn_view_orig.setEnabled(True)
        self.btn_view_trans.setEnabled(profile.has_processed_asset())

        # Select target preview image based on preview_mode
        if self._preview_mode == "TRANSPARENT" and profile.has_processed_asset():
            preview_path = profile.processed_asset_path
        elif self._preview_mode == "ORIGINAL":
            preview_path = profile.asset_path
        else:
            # CURRENT effective path
            preview_path = profile.get_effective_asset_path()

        self.preview_widget.set_image_path(preview_path)

        self.meta_name_label.setText(f"Name: {profile.name}")
        kb_size = max(1, profile.file_size // 1024)
        has_trans = profile.has_processed_asset()
        mode_text = "Transparent Silhouette" if profile.active_display_mode == "TRANSPARENT" else "Original Image"

        self.meta_info_label.setText(
            f"Dimensions: {profile.width} x {profile.height} px | "
            f"Format: {profile.format.upper()} ({kb_size} KB) | Mode: {mode_text}"
        )
        is_active = (profile.profile_id == active_id)
        self.meta_status_label.setText("Status: " + ("● ACTIVE" if is_active else "○ Inactive"))
        self.meta_status_label.setStyleSheet(
            f"color: {self.palette.status_idle if is_active else self.palette.text_secondary};"
        )

        # Update Transparency controls
        if has_trans:
            if profile.active_display_mode == "TRANSPARENT":
                self.bg_state_badge.setText("Active: Transparent")
                self.bg_state_badge.setStyleSheet(f"color: {self.palette.accent_secondary}; font-weight: bold;")
                self.apply_trans_btn.setEnabled(False)
                self.restore_orig_btn.setEnabled(True)
            else:
                self.bg_state_badge.setText("Processed (Inactive)")
                self.bg_state_badge.setStyleSheet(f"color: {self.palette.text_secondary};")
                self.apply_trans_btn.setEnabled(True)
                self.restore_orig_btn.setEnabled(False)
            self.remove_bg_btn.setText("✨ Re-process Background")
        else:
            self.bg_state_badge.setText("Original Unprocessed")
            self.bg_state_badge.setStyleSheet(f"color: {self.palette.text_secondary};")
            self.apply_trans_btn.setEnabled(False)
            self.restore_orig_btn.setEnabled(False)
            self.remove_bg_btn.setText("✨ Remove Background")

        self.rename_btn.setEnabled(True)
        self.delete_btn.setEnabled(True)
        self.apply_btn.setEnabled(not is_active)

    def _on_remove_bg_clicked(self) -> None:
        """Execute background removal non-destructively and update preview."""
        if not self._selected_profile_id or self._selected_profile_id == "__default__":
            return

        profile = self.manager.get_profile(self._selected_profile_id)
        if not profile:
            return

        try:
            # Process background and persist to profile
            dst = self.manager.process_character_background(self._selected_profile_id, save_to_profile=True)
            # Switch to transparent display mode automatically on user request
            self.manager.apply_processed_background(self._selected_profile_id)
            self._preview_mode = "TRANSPARENT"
            self.refresh_profile_list()

            active = self.manager.get_active_profile()
            if active and active.profile_id == profile.profile_id:
                self.avatar_changed.emit(active)

            QMessageBox.information(
                self,
                "Background Removed",
                f"Successfully extracted transparent silhouette for '{profile.name}'!\n"
                "The original image remains byte-for-byte untouched.",
            )
        except Exception as exc:
            logger.error("Failed to remove background: %s", exc)
            QMessageBox.critical(self, "Processing Error", f"Could not remove background:\n{exc}")

    def _on_apply_transparent_clicked(self) -> None:
        """Switch active display mode to TRANSPARENT."""
        if not self._selected_profile_id or self._selected_profile_id == "__default__":
            return

        self.manager.apply_processed_background(self._selected_profile_id)
        self._preview_mode = "TRANSPARENT"
        self.refresh_profile_list()
        active = self.manager.get_active_profile()
        if active and active.profile_id == self._selected_profile_id:
            self.avatar_changed.emit(active)

    def _on_restore_original_clicked(self) -> None:
        """Switch active display mode back to ORIGINAL untouched artwork."""
        if not self._selected_profile_id or self._selected_profile_id == "__default__":
            return

        self.manager.restore_original_background(self._selected_profile_id)
        self._preview_mode = "ORIGINAL"
        self.refresh_profile_list()
        active = self.manager.get_active_profile()
        if active and active.profile_id == self._selected_profile_id:
            self.avatar_changed.emit(active)

    def _on_import_clicked(self) -> None:
        """Prompt file picker, preview, name input, and import character."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Character Artwork",
            "",
            "Supported Images (*.png *.jpg *.jpeg *.webp);;PNG (*.png);;JPEG (*.jpg *.jpeg);;WebP (*.webp)",
        )
        if not file_path:
            return

        src_path = Path(file_path)
        default_name = src_path.stem.replace("_", " ").title()

        name, ok = QInputDialog.getText(
            self,
            "Character Name",
            "Enter a name for this character appearance:",
            text=default_name,
        )
        if not ok or not name.strip():
            return

        try:
            profile = self.manager.import_character(
                source_path=src_path,
                name=name.strip(),
                make_active=True,
            )
            self._selected_profile_id = profile.profile_id
            self.refresh_profile_list()
            self.avatar_changed.emit(profile)
            QMessageBox.information(
                self,
                "Import Successful",
                f"Successfully imported and activated character:\n'{profile.name}' ({profile.width}x{profile.height})",
            )
        except (UnsupportedFormatError, CorruptedImageError, AvatarImportError) as exc:
            logger.error("Import failed: %s", exc)
            QMessageBox.critical(self, "Import Error", f"Could not import character:\n{exc}")
        except Exception as exc:
            logger.error("Unexpected import failure: %s", exc)
            QMessageBox.critical(self, "Unexpected Error", f"An error occurred during import:\n{exc}")

    def _on_apply_clicked(self) -> None:
        """Activate the currently selected profile."""
        if self._selected_profile_id == "__default__":
            self.manager.restore_default_avatar()
            self.refresh_profile_list()
            self.avatar_changed.emit(None)
        elif self._selected_profile_id:
            self.manager.set_active_profile(self._selected_profile_id)
            self.refresh_profile_list()
            active = self.manager.get_active_profile()
            self.avatar_changed.emit(active)

    def _on_rename_clicked(self) -> None:
        """Prompt user for new character name."""
        if not self._selected_profile_id or self._selected_profile_id == "__default__":
            return

        profile = self.manager.get_profile(self._selected_profile_id)
        if not profile:
            return

        new_name, ok = QInputDialog.getText(
            self,
            "Rename Character",
            "Enter new name:",
            text=profile.name,
        )
        if ok and new_name.strip():
            self.manager.rename_profile(self._selected_profile_id, new_name.strip())
            self.refresh_profile_list()

    def _on_delete_clicked(self) -> None:
        """Delete character profile with confirmation dialog."""
        if not self._selected_profile_id or self._selected_profile_id == "__default__":
            return

        profile = self.manager.get_profile(self._selected_profile_id)
        if not profile:
            return

        reply = QMessageBox.question(
            self,
            "Confirm Delete",
            f"Are you sure you want to remove '{profile.name}'?\n"
            "This will unlink the profile and delete its imported and processed asset files.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            was_active = profile.is_active
            self.manager.delete_profile(self._selected_profile_id)
            self._selected_profile_id = "__default__"
            self.refresh_profile_list()
            if was_active:
                self.avatar_changed.emit(None)

    def _on_restore_default_clicked(self) -> None:
        """Restore default procedural avatar."""
        self.manager.restore_default_avatar()
        self._selected_profile_id = "__default__"
        self.refresh_profile_list()
        self.avatar_changed.emit(None)
        self.restore_default_requested.emit()
