"""Import-failure dialog (same as BET) and the upload that only its button starts."""
import json
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest
from PyQt5 import QtWidgets

from xrd_analyzer import failed_file_upload as upload
from xrd_analyzer.ui import telemetry_ui
from xrd_analyzer.ui.app_window import XRDApp
from xrd_telemetry.upload import upload_extension, validate_upload_fields

ENDPOINT = "https://telemetry.example.test/bet-telemetry/api/v1/events"


@pytest.fixture
def window():
    win = XRDApp()
    yield win
    win.close()
    win.deleteLater()


@pytest.fixture
def boxes(monkeypatch):
    """Record every dialog instead of showing it; ``press`` chooses the button."""
    seen = {"warnings": [], "dialogs": [], "press": "close"}
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda _parent, title, text, *args: seen["warnings"].append((title, text)))

    def fake_exec(box):
        buttons = {button.text(): button for button in box.buttons()}
        seen["dialogs"].append({"title": box.windowTitle(), "text": box.text(), "info": box.informativeText(),
                                "buttons": sorted(text for text, button in buttons.items() if not button.isHidden()),
                                "escape_hidden": box.escapeButton().isHidden()})
        chosen = buttons["OK"] if seen["press"] == "ok" else box.escapeButton()
        box.clickedButton = lambda: chosen
        return 0

    monkeypatch.setattr(QtWidgets.QMessageBox, "exec_", fake_exec)
    return seen


def test_upload_address_sits_beside_the_statistics_address():
    assert upload.upload_endpoint(ENDPOINT) == "https://telemetry.example.test/bet-telemetry/api/v1/failed-files"
    assert upload.upload_endpoint("") == ""
    assert upload.upload_endpoint("https://example.test/other") == ""


def test_fields_use_the_xrd_vocabulary():
    assert [upload_extension(name) for name in ("a.RAW", "b.txt", "c.xrdproj", "d.exe")] == ["raw", "txt", "xrdproj", "other"]
    good = {"app_id": "xrd", "app_version": "2.1.1", "extension": "raw", "error_code": "parse_error"}
    assert validate_upload_fields(good)["app_id"] == "xrd"
    for change in ({"app_id": "bet"}, {"extension": "smp"}, {"error_code": "none"}, {"comment": "free text"}):
        with pytest.raises(ValueError):
            validate_upload_fields({**good, **change})


def test_without_a_service_the_plain_warning_is_shown(window, boxes, tmp_path, monkeypatch):
    monkeypatch.setattr(telemetry_ui, "configured_endpoint", lambda: "")
    path = tmp_path / "broken.raw"
    path.write_bytes(b"FI\x00\x00")
    window._queue_import_failure(path, "扫描参数异常", False)
    assert boxes["dialogs"] == []
    assert boxes["warnings"] == [("读取文件失败", "broken.raw: 扫描参数异常\n\n" + telemetry_ui.IMPORT_FAILURE_CONTACT)]


def test_failures_of_one_import_share_one_dialog_and_closing_sends_nothing(window, boxes, tmp_path, monkeypatch):
    monkeypatch.setattr(telemetry_ui, "configured_endpoint", lambda: ENDPOINT)
    sent = []
    monkeypatch.setattr(window, "_send_failed_files", lambda endpoint, files: sent.append((endpoint, files)))
    first, second = tmp_path / "a.raw", tmp_path / "b.txt"
    first.write_bytes(b"x")
    second.write_bytes(b"y")
    window._import_failure_codes()[str(second)] = "io_error"
    window._queue_import_failure(first, "格式无法识别", True)  # another file is still loading
    assert boxes["dialogs"] == [] and boxes["warnings"] == []
    window._queue_import_failure(second, "无法打开文件", False)
    assert len(boxes["dialogs"]) == 1
    dialog = boxes["dialogs"][0]
    assert dialog["title"] == "读取文件失败"
    assert dialog["text"] == "a.raw: 格式无法识别\nb.txt: 无法打开文件\n\n" + telemetry_ui.IMPORT_FAILURE_CONTACT
    assert dialog["info"] == "同意把未加载的 2 个文件上传到软件开发者的服务器"
    assert dialog["buttons"] == ["OK"] and dialog["escape_hidden"]
    assert sent == []  # closed with × / Esc

    boxes["press"] = "ok"
    window._queue_import_failure(first, "格式无法识别", False)
    assert sent == [("https://telemetry.example.test/bet-telemetry/api/v1/failed-files", [(str(first), "parse_error")])]


def test_real_import_failure_reaches_the_dialog_with_its_error_code(window, boxes, tmp_path, monkeypatch, desktop_test_session):
    import time
    monkeypatch.setattr(telemetry_ui, "configured_endpoint", lambda: ENDPOINT)
    sent = []
    monkeypatch.setattr(window, "_send_failed_files", lambda endpoint, files: sent.append(files))
    boxes["press"] = "ok"
    path = tmp_path / "PRIVATE-broken.raw"
    path.write_bytes(b"FI\x00\x00" + b"\x00" * 40)
    window.load_files([str(path)])
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not sent:
        desktop_test_session.processEvents()
        time.sleep(0.01)
    assert sent == [[(str(path.resolve()), "parse_error")]]
    assert boxes["dialogs"][0]["text"].startswith("PRIVATE-broken.raw: ")
    assert window.samples == []


def test_sender_posts_the_file_and_reports_refusals(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "*")
    received = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            fields = {key: values[0] for key, values in parse_qs(urlsplit(self.path).query).items()}
            received.append((fields, body, self.headers["Content-Type"], self.headers["User-Agent"]))
            status = 400 if fields.get("name") == "refused.raw" else 200
            reply = json.dumps({"stored": True, "duplicate": False}).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        endpoint = f"http://127.0.0.1:{httpd.server_address[1]}/api/v1/failed-files"
        good, refused, empty = tmp_path / "样品 1.raw", tmp_path / "refused.raw", tmp_path / "empty.txt"
        good.write_bytes(b"2theta counts\n" * 500)
        refused.write_bytes(b"x")
        empty.write_bytes(b"")
        failed = upload.send_failed_files(
            endpoint, [(str(good), "parse_error"), (str(refused), "io_error"), (str(empty), "no_points"),
                       (str(tmp_path / "missing.raw"), "io_error")],
            app_version="2.1.1", install_id="0c9650d2-a02f-437b-96a1-5bfbbed88180")
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert failed == [(str(refused), upload.REFUSED), (str(empty), upload.EMPTY),
                      (str(tmp_path / "missing.raw"), upload.UNREADABLE)]
    fields, body, content_type, agent = received[0]
    assert fields == {"app_id": "xrd", "app_version": "2.1.1", "extension": "raw", "error_code": "parse_error",
                      "encoding": "deflate", "name": "样品 1.raw", "install_id": "0c9650d2-a02f-437b-96a1-5bfbbed88180"}
    assert zlib.decompress(body) == good.read_bytes()
    assert content_type == "application/octet-stream" and agent == "XRD-Telemetry/2.1.1"
