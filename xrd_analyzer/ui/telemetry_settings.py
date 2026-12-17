"""User-facing consent and privacy controls for optional usage statistics."""
from __future__ import annotations

import platform
import re
import sys

from PyQt5 import QtCore, QtWidgets


class TelemetryDetailsDialog(QtWidgets.QDialog):
    def __init__(self, client, parent=None):
        super().__init__(parent)
        self.setWindowTitle("使用统计详情")
        self.setWindowFlag(QtCore.Qt.WindowContextHelpButtonHint, False)
        self.setMinimumWidth(480)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(14)
        description = QtWidgets.QLabel(
            "DragonScience 使用这些 XRD 软件统计判断版本覆盖、文件兼容性和界面使用情况。"
            "新安装默认勾选“启用使用统计”，配置有效统计服务后才会记录和发送；你可随时取消勾选并保存，关闭选择会保留。\n\n"
            "包含：软件版本、随机安装标识、操作系统、系统语言环境（如 zh_CN）、屏幕分辨率与缩放；"
            "导入文件的格式（如 TXT、Bruker RAW、Rigaku RAW、工程文件）、成功或失败及耗时；分析页面访问、导出结果和标准错误码；"
            "每次使用的打开时长和活跃时长（窗口在前台且 2 分钟内有操作的累计时间，只记录秒数，"
            "不记录任何按键或操作内容）。\n\n"
            "不包含：实验内容、计算数值、样品名称、文件名或路径。\n\n"
            "服务器会收到连接 IP。统计记录和 IP 目前长期保存，仅用于版本覆盖和兼容性统计。"
            "随机安装标识用于估算活跃安装量，不代表真实人数。\n\n"
            "关闭统计会清空本机待发记录和安装标识，"
            "停止后续发送；已发出的请求无法撤回。是否启用都不影响分析功能。"
        )
        description.setWordWrap(True)
        description.setTextFormat(QtCore.Qt.PlainText)
        layout.addWidget(description)
        if client.available:
            service_text = "接收地址：" + client.endpoint
        elif client.endpoint:
            service_text = "当前无法使用本机统计设置存储，使用统计保持关闭。"
        else:
            service_text = "统计服务尚未配置或地址无效，当前不会收集或发送使用统计。"
        service = QtWidgets.QLabel(service_text)
        service.setWordWrap(True)
        service.setTextFormat(QtCore.Qt.PlainText)
        service.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(service)
        buttons = QtWidgets.QDialogButtonBox(self)
        buttons.addButton("关闭", QtWidgets.QDialogButtonBox.RejectRole)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


def _add_telemetry_summary(layout, client, parent):
    row = QtWidgets.QHBoxLayout()
    description = QtWidgets.QLabel("帮助 DragonScience 改进兼容性和使用体验")
    description.setWordWrap(True)
    row.addWidget(description, 1)
    details = QtWidgets.QPushButton("详情", parent)
    details.setAutoDefault(False)
    details.clicked.connect(lambda: TelemetryDetailsDialog(client, parent).exec_())
    row.addWidget(details)
    layout.addLayout(row)


class TelemetrySettingsDialog(QtWidgets.QDialog):
    def __init__(self, client, parent=None):
        super().__init__(parent)
        self.setWindowTitle("隐私设置")
        self.setWindowFlag(QtCore.Qt.WindowContextHelpButtonHint, False)
        self.setMinimumWidth(440)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(14)
        _add_telemetry_summary(layout, client, self)
        self.enable_check = QtWidgets.QCheckBox("启用使用统计")
        self.enable_check.setChecked(bool(client.preference_enabled))
        self.enable_check.setEnabled(bool(client.preference_editable))
        layout.addWidget(self.enable_check)
        endpoint = QtWidgets.QLabel("接收地址：" + (client.endpoint or "尚未配置"))
        endpoint.setWordWrap(True)
        endpoint.setTextFormat(QtCore.Qt.PlainText)
        endpoint.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(endpoint)
        pending = QtWidgets.QLabel(f"本机待发送记录：{client.pending_count} 条（最多保留 7 天）")
        layout.addWidget(pending)
        if not client.available:
            status = QtWidgets.QLabel("当前统计服务不可用，不会记录或发送使用统计。")
            status.setWordWrap(True)
            layout.addWidget(status)
        buttons = QtWidgets.QDialogButtonBox(self)
        buttons.addButton("保存", QtWidgets.QDialogButtonBox.AcceptRole)
        buttons.addButton("取消", QtWidgets.QDialogButtonBox.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


def startup_environment(screen) -> dict:
    """Only bounded system categories, never a host name or user name."""
    system = platform.system()
    if system == "Windows":
        version = sys.getwindowsversion()
        release = f"{version.major}.{version.minor}.{version.build}"
    else:
        match = re.match(r"[0-9.]{1,32}", platform.release())
        release = match.group() if match else "unknown"
    machine = platform.machine().lower()
    architecture = {
        "amd64": "x86_64", "x86_64": "x86_64", "x86": "x86", "i386": "x86",
        "i686": "x86", "arm64": "arm64", "aarch64": "arm64",
    }.get(machine, "other")
    size = screen.size() if screen is not None else QtCore.QSize(0, 0)
    environment = {
        "os": system if system in {"Windows", "Linux", "Darwin"} else "other",
        "os_version": release,
        "architecture": architecture,
        "screen_width": max(0, min(size.width(), 32768)),
        "screen_height": max(0, min(size.height(), 32768)),
        "scale": max(0.5, min(float(screen.devicePixelRatio()) if screen is not None else 1.0, 8.0)),
    }
    locale = system_locale()
    if locale:
        environment["locale"] = locale
    return environment


def system_locale() -> str:
    """System language/region code such as "zh_CN" (bounded format, no free text)."""
    try:
        name = QtCore.QLocale.system().name()
    except Exception:
        return ""
    return name if re.fullmatch(r"[a-z]{2,3}(?:[-_][A-Za-z0-9]{2,8}){0,2}", name or "") else ""
