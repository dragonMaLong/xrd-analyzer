"""Exercise the real window hooks with temporary consent and mocked transport."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PyQt5 import QtCore, QtWidgets

from xrd_analyzer import telemetry
from xrd_analyzer.ui import telemetry_ui
from xrd_analyzer.ui.app_window import XRDApp
from xrd_analyzer.ui.telemetry_settings import TelemetryDetailsDialog, TelemetrySettingsDialog, startup_environment
from xrd_analyzer.ui.telemetry_ui import TelemetryUiMixin, telemetry_error_code, telemetry_format
from xrd_analyzer.ui.usage_timer import UsageTimer
from xrd_telemetry.schema import APP_ID, validate_batch, validate_event


def event(name, **data):
    return {"event_id": "6f1c1a4e-8d4b-4a8e-9b2a-3c2d1e0f9a7b", "occurred_at": "2026-12-17T08:00:00Z",
            "name": name, "data": data}


@pytest.fixture
def telemetry_window(tmp_path, monkeypatch):
    monkeypatch.setattr(telemetry_ui, "configured_endpoint", lambda: "https://telemetry.example.test/api/v1/events")
    monkeypatch.setattr(QtCore.QStandardPaths, "writableLocation", lambda _kind: str(tmp_path))
    monkeypatch.setattr(telemetry.TelemetryClient, "_start_worker_locked", lambda self: None)
    network = Mock(side_effect=AssertionError("Tests must not use network"))
    monkeypatch.setattr(telemetry, "_send_batch", network)
    window = XRDApp()
    # The session fixture disables the scheduled hook; call the original explicitly.
    TelemetryUiMixin._initialize_telemetry(window)
    yield window
    window.close()
    window.deleteLater()
    network.assert_not_called()


def test_window_defaults_on_and_records_tabs_import_export_close(telemetry_window, tmp_path):
    window = telemetry_window
    client = window._telemetry
    assert client is not None and client.available and client.enabled
    assert [entry["event"]["name"] for entry in client._queue] == ["startup"]
    assert window._usage_timer is not None
    assert window.privacy_button.isHidden()
    window.right_tabs.setCurrentIndex(1)
    window.sample_detail_tabs.setCurrentIndex(1)
    window.sample_detail_tabs.setCurrentIndex(2)
    sample = SimpleNamespace(x_data=[1.0, 2.0], metadata={"format": "Rigaku_Ultima", "sample_name": "PRIVATE-NAME"})
    window._record_import_telemetry(tmp_path / "PRIVATE-SAMPLE.raw", False, sample, None, 0.25)
    window._record_import_telemetry(tmp_path / "PRIVATE-PROJECT.xrdproj", True, sample, None, 0.5)
    window._record_export_telemetry(tmp_path / "PRIVATE-RESULT.csv", 0.0)
    window._record_export_telemetry(tmp_path / "PRIVATE-PLOT.JPEG", 0.0, OSError("PRIVATE reason"))
    window._record_export_telemetry(tmp_path / "PRIVATE.bmp", 0.0)  # no category: not recorded
    window._usage_timer.finish = lambda: (125, 40)
    window.close()
    window.close()
    events = [entry["event"] for entry in client._queue]
    assert [record["name"] for record in events] == [
        "startup", "feature_view", "feature_view", "feature_view", "import_file", "import_file",
        "export", "export", "session_end"]
    assert [record["data"]["feature"] for record in events[1:4]] == ["comparison", "size_results", "size_statistics"]
    assert events[4]["data"] == {"extension": "raw", "parser": "rigaku", "instrument": "rigaku_binary",
                                 "status": "success", "error_code": "none", "duration_ms": 250}
    assert events[5]["data"]["parser"] == "project" and events[5]["data"]["extension"] == "xrdproj"
    assert events[6]["data"]["format"] == "csv" and events[6]["data"]["status"] == "success"
    assert events[7]["data"]["format"] == "jpg" and events[7]["data"]["error_code"] == "write_error"
    assert events[-1]["data"] == {"duration_s": 125, "active_s": 40}
    for record in events:
        validate_event(record)
    assert "PRIVATE" not in json.dumps(events)


def test_failed_import_uses_fixed_error_code_without_exception_text(telemetry_window):
    window = telemetry_window
    window._record_import_telemetry("PRIVATE-PATH.raw", False, None, ValueError("PRIVATE FILE CONTENTS"), 0.01)
    window._record_import_telemetry("PRIVATE-PATH.dat", False, None, PermissionError("PRIVATE"), 0.01)
    window._record_import_telemetry("PRIVATE-PATH.txt", False, None, RuntimeError("PRIVATE"), 0.01)
    records = [entry["event"]["data"] for entry in window._telemetry._queue[-3:]]
    assert [record["error_code"] for record in records] == ["parse_error", "io_error", "unexpected_error"]
    assert [record["extension"] for record in records] == ["raw", "other", "txt"]
    assert all(record["status"] == "failure" and "instrument" not in record for record in records)
    assert "PRIVATE" not in json.dumps(records)


def test_disabling_clears_queue_timer_and_install_identity(telemetry_window):
    window = telemetry_window
    first_id = window._telemetry._install_id
    window._apply_telemetry_consent(False)
    assert not window._telemetry.enabled
    assert window._telemetry.pending_count == 0
    assert window._telemetry._install_id is None
    assert window._usage_timer is None
    window._apply_telemetry_consent(True)
    assert window._telemetry._install_id != first_id
    assert window._telemetry.pending_count == 1


def test_settings_exposes_consent_and_service_address(telemetry_window):
    client = telemetry_window._telemetry
    dialog = TelemetrySettingsDialog(client, telemetry_window)
    assert dialog.enable_check.isChecked()
    assert dialog.enable_check.isEnabled()
    details = TelemetryDetailsDialog(client, dialog)
    text = "\n".join(label.text() for label in details.findChildren(QtWidgets.QLabel))
    assert client.endpoint in text
    assert "默认勾选" in text and "文件名或路径" in text and "XRD" in text
    dialog.deleteLater()


def test_application_protocol_rejects_other_or_unidentified_batches():
    batch = {"schema_version": 1, "app_id": APP_ID,
             "install_id": "0c9650d2-a02f-437b-96a1-5bfbbed88180",
             "session_id": "1c9650d2-a02f-437b-96a1-5bfbbed88180", "app_version": "2.1.1",
             "events": [event("export", format="csv", status="success", duration_ms=1, error_code="none")]}
    assert validate_batch(batch)["app_id"] == "xrd"
    with pytest.raises(ValueError):
        validate_batch({**batch, "app_id": "bet"})
    batch.pop("app_id")
    with pytest.raises(ValueError):
        validate_batch(batch)


def test_format_error_and_startup_categories_are_bounded():
    for name, expected in (("TXT", ("text", "text")), ("Bruker_RAW_v4", ("bruker", "bruker_raw_v4")),
                           ("Rigaku_RAW", ("rigaku", "rigaku_ascii")), ("PRIVATE text", ("unknown", "other"))):
        assert telemetry_format(SimpleNamespace(metadata={"format": name}), False) == expected
    assert telemetry_format(None, False) == ("unknown", None)
    assert telemetry_error_code(None, SimpleNamespace(x_data=[])) == "no_points"
    validate_event(event("startup", **startup_environment(None)))


def test_usage_timer_excludes_background_idle_and_sleep():
    clock = SimpleNamespace(now=1000.0)
    timer = UsageTimer(clock=lambda: clock.now)
    for _ in range(12):
        clock.now += 5
        timer.tick(foreground=True)
    clock.now += 10
    timer.tick(foreground=False)
    clock.now += 3600
    timer.tick(foreground=True)
    assert timer._active == 60
    timer._foreground = lambda: False
    open_s, active_s = timer.finish()
    assert (open_s, active_s) == (3670, 60)
    assert timer.finish() == (open_s, active_s)
    timer.deleteLater()
