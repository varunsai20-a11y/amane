import sys
import os
import ctypes

try:
    ctypes.WinDLL(r"C:\Windows\System32\icuuc.dll")
except Exception as e:
    print(f"ICU preload note: {e}")

from PySide6.QtCore import Qt, QRect
from PySide6.QtGui import QColor, QPainter, QPixmap, QFont
from PySide6.QtWidgets import QApplication

from amane.desktop.settings import CompanionSettings
from amane.desktop.themes import DARK_PALETTE, LIGHT_PALETTE
from amane.desktop.character_renderer import CharacterState
from amane.desktop.companion_window import CompanionWindow
from amane.desktop.interaction_overlay import InteractionOverlay

def capture_screenshots():
    app = QApplication.instance()
    if not app:
        app = QApplication(sys.argv)

    out_dir = r"C:\Users\varun\.gemini\antigravity-acp\brain\e5aa077d-1898-493d-97cc-87a73a067259"
    os.makedirs(out_dir, exist_ok=True)

    settings = CompanionSettings()
    screen_rect = app.primaryScreen().availableGeometry()
    
    # 1. Idle Companion Window
    comp = CompanionWindow(settings=settings)
    comp.show()
    app.processEvents()
    pix_idle = comp.grab()
    pix_idle.save(os.path.join(out_dir, "amane_companion_idle.png"))
    print("Saved amane_companion_idle.png")

    # 2. Thinking Companion Window
    comp.renderer.set_state(CharacterState.THINKING)
    comp.update()
    app.processEvents()
    pix_thinking = comp.grab()
    pix_thinking.save(os.path.join(out_dir, "amane_companion_thinking.png"))
    print("Saved amane_companion_thinking.png")

    # 3. Listening Companion Window
    comp.renderer.set_state(CharacterState.LISTENING)
    comp.update()
    app.processEvents()
    pix_listening = comp.grab()
    pix_listening.save(os.path.join(out_dir, "amane_companion_listening.png"))
    print("Saved amane_companion_listening.png")

    # 4. Speaking Companion Window
    comp.renderer.set_state(CharacterState.SPEAKING)
    comp.update()
    app.processEvents()
    pix_speaking = comp.grab()
    pix_speaking.save(os.path.join(out_dir, "amane_companion_speaking.png"))
    print("Saved amane_companion_speaking.png")

    # 5. Expanded Interaction Overlay (Dark Theme)
    overlay = InteractionOverlay()
    overlay.expand_from(comp.geometry(), screen_rect, animate=False)
    overlay.update_state_badge(CharacterState.IDLE)
    overlay.append_message(
        "assistant",
        "Konnichiwa! I am Amane (天音), your personal desktop companion. "
        "Press Alt+A anytime to activate me, or click on my floating avatar to interact."
    )
    app.processEvents()
    pix_overlay = overlay.grab()
    pix_overlay.save(os.path.join(out_dir, "amane_interaction_overlay_expanded.png"))
    print("Saved amane_interaction_overlay_expanded.png")

    # 6. Expanded Interaction Overlay (Light Theme)
    overlay_light = InteractionOverlay()
    overlay_light.apply_theme(LIGHT_PALETTE)
    overlay_light.expand_from(comp.geometry(), screen_rect, animate=False)
    overlay_light.update_state_badge(CharacterState.HAPPY)
    overlay_light.append_message(
        "assistant",
        "Light theme activated! How can I assist you with your desktop tasks today?"
    )
    app.processEvents()
    pix_overlay_light = overlay_light.grab()
    pix_overlay_light.save(os.path.join(out_dir, "amane_interaction_overlay_light.png"))
    print("Saved amane_interaction_overlay_light.png")

    # 7. Desktop Composite Showcase
    composite_w, composite_h = 760, 520
    comp_pix = QPixmap(composite_w, composite_h)
    comp_pix.fill(QColor(15, 23, 42))  # Deep slate background
    
    painter = QPainter(comp_pix)
    painter.setRenderHint(QPainter.Antialiasing)
    
    # Soft radial accent
    grad_color = QColor(0, 180, 216, 30)
    painter.setBrush(grad_color)
    painter.setPen(Qt.NoPen)
    painter.drawEllipse(350, 120, 380, 380)
    
    # Title watermark on desktop
    painter.setPen(QColor(255, 255, 255, 230))
    font = QFont("Segoe UI", 12)
    font.setBold(True)
    painter.setFont(font)
    painter.drawText(24, 34, "Amane Desktop Companion — Native PySide6 Foundation")
    
    font2 = QFont("Segoe UI", 9)
    painter.setFont(font2)
    painter.setPen(QColor(148, 163, 184, 200))
    painter.drawText(24, 54, "Global Shortcut: Alt+A | Adaptive Theme | Win32 System Tray")

    # Draw Overlay on the left
    painter.drawPixmap(30, 70, pix_overlay)

    # Reset companion to IDLE for composite
    comp.renderer.set_state(CharacterState.IDLE)
    comp.update()
    app.processEvents()
    pix_comp_idle = comp.grab()
    # Draw Companion on the right
    painter.drawPixmap(430, 120, pix_comp_idle)

    # Draw label under companion
    painter.setPen(QColor(0, 180, 216, 240))
    painter.setFont(font2)
    painter.drawText(440, 400, "Always-on-top Floating Avatar")
    painter.setPen(QColor(148, 163, 184, 180))
    painter.drawText(440, 418, "(Click to Expand / Drag to Move)")

    painter.end()
    comp_pix.save(os.path.join(out_dir, "amane_desktop_showcase.png"))
    print("Saved amane_desktop_showcase.png")

    comp.close()
    overlay.close()
    overlay_light.close()
    print("All screenshots generated successfully.")

if __name__ == "__main__":
    capture_screenshots()
