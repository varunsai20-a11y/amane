"""Native provider settings. Key fields never display existing credentials."""

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QMessageBox

from amane.browser.configuration import BrowserConfiguration
from amane.research.keyring import PROVIDERS, SearchKeyringError, search_key


class ProviderSettings(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Amane — Browser and Search Settings")
        self.resize(650, 240)
        layout = QFormLayout(self)
        existing = BrowserConfiguration.load()
        self.obscura = QLineEdit(existing.obscura)
        self.chromium = QLineEdit(existing.chromium)
        self.hosts = QLineEdit(existing.public_hosts)
        layout.addRow("Obscura executable", self.obscura)
        layout.addRow("Chromium executable", self.chromium)
        layout.addRow("Allowed public hosts", self.hosts)
        self.keys = {}
        for provider in PROVIDERS:
            field = self.keys[provider] = QLineEdit()
            field.setEchoMode(QLineEdit.EchoMode.Password)
            field.setPlaceholderText("Leave blank to keep the key unchanged")
            layout.addRow(f"{provider.title()} API key", field)
        note = QLabel("Keys go to the unlocked KDE wallet. Tavily is preferred when both keys are configured. "
                      "Separate allowed hostnames with semicolons.")
        note.setWordWrap(True)
        layout.addRow(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def save(self):
        try:
            BrowserConfiguration(
                self.obscura.text().strip(), self.chromium.text().strip(), self.hosts.text().strip(),
            ).save()
            for provider, field in self.keys.items():
                key = field.text().strip()
                if key:
                    search_key(provider, store=key)
                    field.clear()
        except (OSError, ValueError, SearchKeyringError) as exc:
            QMessageBox.warning(self, "Could not save all provider settings", str(exc))
            return
        self.accept()
