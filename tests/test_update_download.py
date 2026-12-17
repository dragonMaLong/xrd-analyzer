"""Update download: cancelling, mirror fallback, and the window flow around it."""
import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PyQt5.QtWidgets import QMessageBox

from xrd_analyzer import updater
from xrd_analyzer.update_checker import UpdateInfo, _info_from_manifest
from xrd_analyzer.ui import app_window
from xrd_analyzer.ui.app_window import XRDApp

PAYLOAD = bytes(range(256)) * 2048  # 512 KiB
SHA256 = hashlib.sha256(PAYLOAD).hexdigest()


def make_info(download_url="", parts=(), fallbacks=(), sha256=SHA256, version="9.9.9"):
    return UpdateInfo(
        current_version="2.1.0", latest_version=version, update_available=True, release_url="",
        download_url=download_url, asset_name="XRD-Analyzer.exe", release_name="", release_notes="",
        published_at="", sha256=sha256, download_parts=tuple(parts), fallback_download_urls=tuple(fallbacks),
    )


@pytest.fixture
def server(tmp_path, monkeypatch):
    """Local file server; ``gate`` holds the slow file back until a test releases it."""
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setattr(updater, "_download_dir", lambda: tmp_path / "updates")
    gate = threading.Event()
    half = len(PAYLOAD) // 2

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            body = {"/whole.exe": PAYLOAD, "/slow.exe": PAYLOAD, "/short.exe": PAYLOAD,
                    "/app.exe.part1": PAYLOAD[:half], "/app.exe.part2": PAYLOAD[half:]}.get(self.path)
            if body is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                if self.path == "/slow.exe":
                    self.wfile.write(body[:70000])
                    self.wfile.flush()
                    gate.wait(10)
                    self.wfile.write(body[70000:])
                elif self.path == "/short.exe":
                    self.wfile.write(body[:1000])  # connection dropped mid-file
                else:
                    self.wfile.write(body)
            except OSError:
                pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield base, gate, tmp_path / "updates"
    gate.set()
    httpd.shutdown()
    httpd.server_close()


def test_single_file_is_downloaded_verified_and_reused(server):
    base, _gate, folder = server
    reports = []
    path = updater.download_update(make_info(base + "/whole.exe"), progress_callback=lambda *a: reports.append(a))
    assert path.read_bytes() == PAYLOAD
    assert reports[-1] == (len(PAYLOAD), len(PAYLOAD))
    assert not list(folder.glob("*.part"))
    # A verified file from an earlier run is used without contacting any server.
    assert updater.download_update(make_info(base + "/missing.exe")) == path


def test_split_parts_are_joined_in_order(server):
    base, _gate, folder = server
    info = make_info(parts=(base + "/app.exe.part1", base + "/app.exe.part2"))
    assert updater.download_update(info).read_bytes() == PAYLOAD
    with pytest.raises(updater.UpdateDownloadError):
        updater.download_update(make_info(parts=(base + "/app.exe.part2", base + "/app.exe.part1"), version="9.9.8"))
    assert not list(folder.glob("*.part"))


def test_failed_source_falls_back_to_the_next_one(server):
    base, _gate, folder = server
    info = make_info(base + "/whole.exe", parts=(base + "/app.exe.part1", base + "/gone.part2"),
                     fallbacks=(base + "/whole.exe",))
    assert updater.download_update(info).read_bytes() == PAYLOAD
    broken = make_info(base + "/short.exe", fallbacks=(base + "/missing.exe",), version="9.9.7")
    with pytest.raises(updater.UpdateDownloadError) as failure:
        updater.download_update(broken)
    assert not isinstance(failure.value, updater.UpdateDownloadCancelled)
    assert "127.0.0.1" in str(failure.value)  # both sources are named
    assert not list(folder.glob("*.part"))


def test_wrong_checksum_is_rejected_and_nothing_is_kept(server):
    base, _gate, folder = server
    with pytest.raises(updater.UpdateDownloadError):
        updater.download_update(make_info(base + "/whole.exe", sha256="0" * 64))
    assert not list(folder.glob("*"))


def test_cancel_stops_the_transfer_and_removes_the_partial_file(server):
    base, gate, folder = server
    cancel = threading.Event()
    result = {}

    def run():
        try:
            result["path"] = updater.download_update(make_info(base + "/slow.exe"), cancel_event=cancel)
        except Exception as exc:
            result["error"] = exc

    worker = threading.Thread(target=run)
    worker.start()
    deadline = threading.Event()
    for _ in range(200):  # wait until the first bytes are on disk
        if any(item.stat().st_size > 0 for item in folder.glob("*.part")):
            break
        deadline.wait(0.02)
    cancel.set()
    gate.set()
    worker.join(10)
    assert not worker.is_alive()
    assert isinstance(result.get("error"), updater.UpdateDownloadCancelled)
    assert not list(folder.glob("*"))


def test_manifest_lists_the_other_mirror_as_fallback():
    payload = {"version": "9.9.9", "github_download_url": "https://github.example/app.exe",
               "download_url": "https://github.example/app.exe",
               "gitee_download_parts": ["https://gitee.example/app.exe.part1"], "sha256": SHA256}
    gitee = _info_from_manifest(payload, "2.1.0", "https://gitee.com/x/raw/master/updates/latest.json")
    assert gitee.download_parts == ("https://gitee.example/app.exe.part1",)
    assert updater._download_sources(gitee) == [("https://gitee.example/app.exe.part1",),
                                                ("https://github.example/app.exe",)]
    both = _info_from_manifest({**payload, "gitee_download_url": "https://gitee.example/app.exe"}, "2.1.0",
                               "https://gitee.com/x/raw/master/updates/latest.json")
    assert both.download_url == "https://gitee.example/app.exe"
    assert both.fallback_download_urls == ("https://github.example/app.exe",)


# ---- window flow -----------------------------------------------------------------

@pytest.fixture
def window(monkeypatch):
    win = XRDApp()
    win.show()
    yield win
    monkeypatch.setattr(win, "_confirm_close_with_unsaved_samples", lambda: True)
    win.close()
    win.deleteLater()


class _BlockedDownload:
    """Stands in for download_update: blocks until cancelled or released."""

    def __init__(self):
        self.release = threading.Event()
        self.calls = 0

    def __call__(self, info, *, progress_callback=None, cancel_event=None):
        self.calls += 1
        progress_callback(1024 * 1024, 4 * 1024 * 1024)
        while not self.release.wait(0.01):
            if cancel_event.is_set():
                raise updater.UpdateDownloadCancelled("已取消下载更新。")
        return "C:/nowhere/XRD-Analyzer-v9.9.9.exe"


def _pump(app, condition, timeout=5.0):
    import time
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return False


def test_closing_progress_window_cancels_and_never_installs(window, monkeypatch, desktop_test_session):
    app = desktop_test_session
    download = _BlockedDownload()
    launched = []
    warnings = []
    monkeypatch.setattr(app_window, "download_update", download)
    monkeypatch.setattr(app_window, "launch_update_and_exit", lambda path: launched.append(path))
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **kwargs: warnings.append(args))
    info = make_info("https://example.test/app.exe")
    window._set_update_available_indicator(info)

    window._download_and_install_update(info)
    dialog = window._update_progress_dialog
    assert _pump(app, lambda: "1.0 / 4.0 MB" in dialog.labelText())
    assert not window.update_button.isEnabled()
    first_thread = window._update_download_thread

    dialog.close()  # the title-bar ×
    assert window._update_progress_dialog is None
    assert window._update_download_thread is None
    assert window.update_button.isEnabled() and window.update_available_button.isEnabled()
    assert _pump(app, lambda: not window._update_download_threads)  # the worker really stopped
    assert first_thread is not None
    # Nothing comes back, nothing is installed and no error is shown.
    _pump(app, lambda: False, timeout=1.0)
    assert window._update_progress_dialog is None
    assert launched == [] and warnings == []

    # The same update can be started again straight away; closing it again stops it too.
    window._download_and_install_update(info)
    assert _pump(app, lambda: download.calls == 2)
    assert window._update_progress_dialog is not None
    window._update_progress_dialog.close()
    assert _pump(app, lambda: not window._update_download_threads)
    assert launched == [] and warnings == []


def test_cancel_during_the_pause_before_installing_does_not_install(window, monkeypatch):
    launched = []
    monkeypatch.setattr(app_window, "launch_update_and_exit", lambda path: launched.append(path))
    cancel = threading.Event()
    window._update_download_cancel = cancel
    window._show_update_progress(make_info("https://example.test/app.exe"))
    window._update_progress_dialog.close()
    assert cancel.is_set()
    window._launch_downloaded_update("C:/nowhere/app.exe", cancel)
    assert launched == []


def test_startup_check_asks_once_per_version(window, monkeypatch):
    shown = []
    choice = {"accept": False}

    def fake_exec(box):
        shown.append((box.text(), box.informativeText()))
        buttons = {button.text(): button for button in box.buttons()}
        box.clickedButton = lambda: buttons["升级" if choice["accept"] else "稍后"]
        return 0

    started = []
    monkeypatch.setattr(QMessageBox, "exec_", fake_exec)
    monkeypatch.setattr(window, "_download_and_install_update", lambda info: started.append(info.latest_version))
    window.settings.remove("update_prompt_declined_version")
    info = make_info("https://example.test/app.exe")

    window._on_update_check_finished(info, False)
    assert shown == [("发现新版本！", "当前版本 v2.1.0\n最新版本 v9.9.9")]
    assert started == [] and not window.update_available_button.isHidden()
    window._on_update_check_finished(info, False)  # declined: the same version is not offered again
    assert len(shown) == 1
    choice["accept"] = True
    window._on_update_check_finished(make_info("https://example.test/app.exe", version="9.9.10"), False)
    assert len(shown) == 2 and started == ["9.9.10"]
    window.settings.remove("update_prompt_declined_version")
