import os
from unittest.mock import patch

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Tests never reach the statistics service: an explicitly empty address disables
# delivery, whatever telemetry_config.json says.
os.environ["XRD_TELEMETRY_URL"] = ""


@pytest.fixture(scope="session", autouse=True)
def desktop_test_session(tmp_path_factory):
    """Keep one Qt application alive and keep UI tests off the user's settings."""
    from PyQt5.QtCore import QSettings, QStandardPaths
    from PyQt5.QtWidgets import QApplication
    from xrd_analyzer.ui.app_window import XRDApp

    QStandardPaths.setTestModeEnabled(True)
    app = QApplication.instance() or QApplication([])
    settings_path = str(tmp_path_factory.mktemp("qt") / "settings.ini")
    with patch.object(XRDApp, "_auto_check_for_updates", lambda self: None), patch.object(
        XRDApp, "_initialize_telemetry", lambda self: None
    ), patch(
        "xrd_analyzer.ui.app_window.QSettings",
        lambda *args: QSettings(settings_path, QSettings.IniFormat),
    ):
        yield app
