"""Optional usage statistics hooks of the main window (same service as BET and MIP).

Only fixed categories, counts and durations are recorded: never a sample name,
a file name, a path or a measured value.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

from PyQt5 import QtCore, QtWidgets

from .. import failed_file_upload
from ..telemetry import TelemetryClient, configured_endpoint, storage_directory
from ..version import __version__
from .telemetry_settings import TelemetrySettingsDialog, startup_environment
from .usage_timer import UsageTimer

_EXTENSIONS = {".txt": "txt", ".raw": "raw", ".xrdproj": "xrdproj"}
# Reader format name -> (parser, data format category).
_FORMATS = {
    "TXT": ("text", "text"),
    "Bruker_RAW_v1": ("bruker", "bruker_raw_v1"),
    "Bruker_RAW_v3": ("bruker", "bruker_raw_v3"),
    "Bruker_RAW_v4": ("bruker", "bruker_raw_v4"),
    "Rigaku_Ultima": ("rigaku", "rigaku_binary"),
    "Rigaku_RAW": ("rigaku", "rigaku_ascii"),
}
_PLOT_FEATURES = ("single_analysis", "comparison")
_RESULT_FEATURES = ("sample_info", "size_results", "size_statistics")
_IMAGE_FORMATS = {".png": "png", ".jpg": "jpg", ".jpeg": "jpg"}
IMPORT_FAILURE_CONTACT = "导入失败请联系软件开发者：kuailelong101@163.com"


def telemetry_extension(path) -> str:
    return _EXTENSIONS.get(Path(str(path)).suffix.lower(), "other")


def telemetry_format(sample, is_project: bool) -> tuple[str, str | None]:
    """(parser, data format) as fixed categories; never text taken from the file."""
    if is_project:
        return "project", ("project" if sample is not None else None)
    if sample is None:
        return "unknown", None
    name = str((getattr(sample, "metadata", None) or {}).get("format", ""))
    return _FORMATS.get(name, ("unknown", "other"))


def telemetry_error_code(error: BaseException | None, sample) -> str:
    if error is None:
        if sample is None or len(getattr(sample, "x_data", ())) == 0:
            return "no_points"
        return "none"
    if isinstance(error, ValueError):  # includes ProjectFormatError and reader format errors
        return "parse_error"
    if isinstance(error, OSError):
        return "io_error"
    return "unexpected_error"


class TelemetryUiMixin:
    def _init_telemetry(self) -> None:
        """Call once after the window's tabs and status bar have been built."""
        if hasattr(self, "_telemetry_initialized"):
            return
        self._telemetry = None
        self._telemetry_initialized = False
        self._telemetry_closed = False
        self._telemetry_startup_sent = False
        self._usage_timer = None
        self.privacy_button = QtWidgets.QToolButton(self)
        self.privacy_button.setText("隐私设置")
        self.privacy_button.setAutoRaise(True)
        self.privacy_button.setToolTip("管理可选的 XRD 软件使用统计")
        self.privacy_button.clicked.connect(self.show_telemetry_settings)
        self.statusBar().addPermanentWidget(self.privacy_button)
        # Keep the entry point available for a future release, but hide it for now
        # (the same as BET and MIP).
        self.privacy_button.hide()
        right_tabs = getattr(self, "right_tabs", None)
        if right_tabs is not None:
            right_tabs.currentChanged.connect(lambda index: self._record_feature_view(index, "plot"))
        detail_tabs = getattr(self, "sample_detail_tabs", None)
        if detail_tabs is not None:
            detail_tabs.currentChanged.connect(lambda index: self._record_feature_view(index, "results"))
        QtCore.QTimer.singleShot(800, self._initialize_telemetry)

    def _initialize_telemetry(self) -> None:
        if getattr(self, "_telemetry_closed", False) or getattr(self, "_telemetry_initialized", False):
            return
        self._telemetry_initialized = True
        try:
            storage = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.GenericDataLocation)
            # Explicit application directory keeps IDs/preferences separate from BET and MIP.
            directory = storage_directory(storage)
            if directory is None:
                return
            self._telemetry = TelemetryClient(directory, __version__, configured_endpoint())
            self._record_telemetry_startup()
        except Exception:
            # Optional telemetry can never prevent analysis or window startup.
            return

    def show_telemetry_settings(self) -> None:
        client = getattr(self, "_telemetry", None)
        if client is not None and client.storage_busy:
            client.close()
            self._telemetry = None
            self._telemetry_initialized = False
        self._initialize_telemetry()
        client = getattr(self, "_telemetry", None)
        if client is None:
            QtWidgets.QMessageBox.information(self, "隐私设置", "无法访问统计设置存储，使用统计保持关闭。")
            return
        if client.storage_busy:
            QtWidgets.QMessageBox.information(
                self, "隐私设置", "使用统计由另一个 XRD 软件窗口管理，本窗口不会记录或发送统计。\n"
                "请关闭其他 XRD 软件窗口后，再打开这里管理统计设置。",
            )
            return
        dialog = TelemetrySettingsDialog(client, self)
        if dialog.exec_() == QtWidgets.QDialog.Accepted:
            self._apply_telemetry_consent(dialog.enable_check.isChecked())

    def _apply_telemetry_consent(self, enabled: bool) -> None:
        client = getattr(self, "_telemetry", None)
        if client is None:
            return
        if not client.set_enabled(enabled):
            QtWidgets.QMessageBox.warning(self, "隐私设置", "无法保存统计设置，统计已保持关闭。")
        if client.enabled:
            self._record_telemetry_startup()
        else:
            self._telemetry_startup_sent = False
            if self._usage_timer is not None:
                self._usage_timer.finish()
                self._usage_timer.deleteLater()
                self._usage_timer = None

    def _record_telemetry(self, name: str, **data) -> None:
        client = getattr(self, "_telemetry", None)
        if client is not None:
            try:
                client.record(name, **data)
            except Exception:
                pass

    def _record_telemetry_startup(self) -> None:
        client = getattr(self, "_telemetry", None)
        if client is None or not client.enabled or self._telemetry_startup_sent:
            return
        self._telemetry_startup_sent = True
        self._usage_timer = UsageTimer(self)
        try:
            self._record_telemetry("startup", **startup_environment(self.screen()))
        except Exception:
            pass

    def _record_feature_view(self, index: int, surface: str) -> None:
        features = _PLOT_FEATURES if surface == "plot" else _RESULT_FEATURES
        if 0 <= index < len(features):
            self._record_telemetry("feature_view", feature=features[index], surface=surface)

    def _record_import_telemetry(self, path, is_project: bool, sample, error, duration_s: float) -> None:
        """One imported (or rejected) file: its kind, the outcome and how long it took."""
        try:
            error_code = telemetry_error_code(error, sample)
            if error_code != "none":
                self._import_failure_codes()[str(path)] = error_code
            parser, data_format = telemetry_format(sample, is_project)
            fields = {"instrument": data_format} if data_format else {}
            self._record_telemetry(
                "import_file", extension=telemetry_extension(path), parser=parser,
                status="success" if error_code == "none" else "failure", error_code=error_code,
                duration_ms=min(86400000, max(0, int(duration_s * 1000))), **fields,
            )
        except Exception:
            pass

    def _import_failure_codes(self) -> dict:
        codes = getattr(self, "_import_failure_code_by_path", None)
        if codes is None:
            codes = self._import_failure_code_by_path = {}
        return codes

    def _queue_import_failure(self, path, message: str, more_pending: bool) -> None:
        """Collect files that were not loaded; report them together once the queue is empty."""
        pending = getattr(self, "_pending_import_failures", None)
        if pending is None:
            pending = self._pending_import_failures = []
        code = self._import_failure_codes().pop(str(path), "parse_error")
        pending.append((str(path), f"{Path(str(path)).name}: {message}", code))
        if more_pending:
            return
        self._pending_import_failures = []
        self._show_import_failures([text for _path, text, _code in pending],
                                   [(item_path, item_code) for item_path, _text, item_code in pending])

    def _show_import_failures(self, errors: list[str], failed: list[tuple[str, str]]) -> None:
        """Report files that were not loaded and offer to send them to the developer.

        Nothing is uploaded unless the user presses the button, and the dialog says
        what that sends and where (the same dialog as BET).
        """
        text = "\n".join(errors) + "\n\n" + IMPORT_FAILURE_CONTACT
        try:
            endpoint = failed_file_upload.upload_endpoint(configured_endpoint())
        except Exception:
            endpoint = ""
        files = [(path, code) for path, code in failed if Path(path).is_file()]
        files = files[:failed_file_upload.MAX_FILES_PER_SEND]
        if not endpoint or not files:
            QtWidgets.QMessageBox.warning(self, "读取文件失败", text)
            return
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning, "读取文件失败", text,
                                    QtWidgets.QMessageBox.NoButton, self)
        box.setInformativeText(f"同意把未加载的 {len(files)} 个文件上传到软件开发者的服务器")
        send_button = box.addButton("OK", QtWidgets.QMessageBox.AcceptRole)
        # A hidden reject button keeps the title-bar × (and Esc) enabled and makes
        # them close without sending; with one button they would trigger it instead.
        close_button = box.addButton(QtWidgets.QMessageBox.Cancel)
        close_button.hide()
        box.setEscapeButton(close_button)
        box.setDefaultButton(send_button)
        box.exec_()
        if box.clickedButton() is send_button:
            self._send_failed_files(endpoint, files)

    def _send_failed_files(self, endpoint: str, files: list[tuple[str, str]]) -> None:
        """Upload in the background and stay silent: no progress and no result dialog,
        whether or not the files arrive.  A daemon thread, so closing the window never waits."""
        try:
            client = getattr(self, "_telemetry", None)
            install_id, session_id = client.identity if client is not None else (None, None)
        except Exception:
            install_id = session_id = None
        threading.Thread(
            target=failed_file_upload.send_failed_files, args=(endpoint, files),
            kwargs={"app_version": __version__, "install_id": install_id, "session_id": session_id},
            name="xrd-failed-file-upload", daemon=True,
        ).start()

    def _record_export_telemetry(self, path, started: float, error: BaseException | None = None) -> None:
        """A finished export; ``path`` only selects the format category."""
        suffix = Path(str(path)).suffix.lower()
        export_format = "csv" if suffix == ".csv" else _IMAGE_FORMATS.get(suffix)
        if export_format is None:
            return
        error_code = "none" if error is None else "write_error" if isinstance(error, OSError) else "unexpected_error"
        self._record_telemetry(
            "export", format=export_format, status="success" if error is None else "failure", error_code=error_code,
            duration_ms=min(86400000, max(0, int((time.monotonic() - started) * 1000))),
        )

    def _close_telemetry(self) -> None:
        if getattr(self, "_telemetry_closed", False):
            return
        usage_timer = getattr(self, "_usage_timer", None)
        if usage_timer is not None:
            open_s, active_s = usage_timer.finish()
            self._record_telemetry("session_end", duration_s=open_s, active_s=active_s)
        self._telemetry_closed = True
        client = getattr(self, "_telemetry", None)
        if client is not None:
            client.close()
