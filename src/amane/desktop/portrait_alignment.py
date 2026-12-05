"""Editable image-space alignment and landmarks for the Vivi creator."""
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QGraphicsItem, QGraphicsScene, QGraphicsView, QHBoxLayout,
    QLabel, QPushButton, QVBoxLayout,
)

from amane.avatar.anime_landmarks import appearance_from_points, estimate, sample_portrait_tints
from amane.avatar.vivi_appearance import CONTROLS


class PortraitView(QGraphicsView):
    def __init__(self, scene, align):
        super().__init__(scene)
        self.align = align
        self.start = None

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.start = self.mapToScene(event.position().toPoint())
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if self.start is not None:
            end = self.mapToScene(event.position().toPoint())
            self.align(QRectF(self.start, end).normalized())
            self.start = None
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)


class PortraitAlignment(QDialog):
    def __init__(self, rgb, parent):
        super().__init__(parent)
        self.setWindowTitle("Align anime portrait")
        self.resize(580, 620)
        self.rgb = rgb
        self.parameters = None
        self.points = []
        self.result = None
        self.reviewed = None
        h, w = rgb.shape[:2]
        self.scene = QGraphicsScene(self)
        image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888)
        self.scene.addPixmap(QPixmap.fromImage(image))
        self.scene.setSceneRect(0, 0, w, h)
        self.box = self.scene.addRect(QRectF(w*.18, h*.36, w*.64, h*.55), QPen(QColor("cyan"), max(1, w/350)))
        self.view = PortraitView(self.scene, self.set_box)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Shift-drag around the face. Analyse, then drag any misplaced landmarks."))
        layout.addWidget(self.view, 1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.estimates = QLabel()
        self.estimates.setWordWrap(True)
        self.estimates.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.estimates)
        choices = QHBoxLayout()
        self.selected = {}
        for key, control in CONTROLS.items():
            checkbox = QCheckBox(control.label)
            checkbox.setChecked(True)
            choices.addWidget(checkbox)
            self.selected[key] = checkbox
        layout.addLayout(choices)
        self.use_colours = QCheckBox("Suggest hair, iris and skin tints")
        layout.addWidget(self.use_colours)
        buttons = QHBoxLayout()
        for label, action in (("Analyse portrait", self.analyse), ("Review values", self.review),
                              ("Apply facial estimates", self.apply),
                              ("Cancel", self.reject)):
            button = QPushButton(label)
            button.clicked.connect(action)
            buttons.addWidget(button)
        layout.addLayout(buttons)

    def clear_points(self):
        for item in self.points:
            self.scene.removeItem(item)
        self.points.clear()
        self.result = None
        self.reviewed = None
        self.estimates.clear()

    def release_image(self):
        self.clear_points()
        self.scene.clear()
        self.rgb = None

    def set_box(self, box):
        box = box.intersected(self.scene.sceneRect())
        if min(box.width(), box.height()) >= 24:
            self.box.setRect(box)
            self.clear_points()

    def analyse(self):
        self.clear_points()
        rect = self.box.rect()
        try:
            self.result = estimate(self.rgb, (rect.x(), rect.y(), rect.width(), rect.height()))
        except (OSError, ValueError, RuntimeError) as exc:
            self.status.setText(str(exc))
            return
        radius = max(2, self.scene.width() / 150)
        for x, y in self.result.points:
            item = self.scene.addEllipse(-radius, -radius, radius*2, radius*2, QPen(QColor("cyan")))
            item.setPos(QPointF(x, y))
            item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable)
            self.points.append(item)
        self.status.setText(self.result.warning or "Check the face outline and eyes before applying.")

    def apply(self):
        if self.result is None:
            self.status.setText("Analyse a face crop first.")
            return
        points = self.landmarks()
        if not self.result.reliable and np.max(abs(points - self.result.points)) < 1:
            self.status.setText("Correct the landmarks or align a new crop before applying uncertain estimates.")
            return
        if (self.reviewed is None or not np.array_equal(points, self.reviewed[0])
                or self.use_colours.isChecked() != self.reviewed[1]):
            self.status.setText("Review the current values before applying them.")
            return
        self.parameters = {key: value for key, value in self.reviewed[2].items()
                           if key not in self.selected or self.selected[key].isChecked()}
        self.accept()

    def landmarks(self):
        return np.array([(item.pos().x(), item.pos().y()) for item in self.points])

    def review(self):
        if not self.points:
            self.status.setText("Analyse a face crop first.")
            return None
        try:
            points = self.landmarks()
            values = appearance_from_points(points)
            if self.use_colours.isChecked():
                values.update(sample_portrait_tints(self.rgb, points))
        except ValueError as exc:
            self.reviewed = None
            self.status.setText(str(exc))
            return None
        self.estimates.setText(" · ".join(
            f"{CONTROLS[key].label} {value * 100:+.0f}" if key in CONTROLS else f"{key.replace('_', ' ')} {value}"
            for key, value in values.items()))
        self.reviewed = (points, self.use_colours.isChecked(), values)
        return values
