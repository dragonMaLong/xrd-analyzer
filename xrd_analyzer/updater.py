from __future__ import annotations

import hashlib
import http.client
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from .update_checker import UpdateInfo


ProgressCallback = Callable[[int, int], None]

# Small reads keep the progress display moving on a slow line and let a cancel take
# effect at once; a full 256 KiB block can take many seconds to arrive.
_READ_BYTES = 64 * 1024
_PROGRESS_INTERVAL_S = 0.1


class UpdateDownloadError(RuntimeError):
    """Raised when an update package cannot be downloaded or verified."""


class UpdateDownloadCancelled(UpdateDownloadError):
    """Raised when the user stops a download that is under way."""


def download_update(
    info: UpdateInfo,
    *,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Download the installer named by ``info`` and return its verified path.

    Every source in ``info`` (the split Gitee assets, then each whole-file link) is
    tried in turn until one delivers the file.  Setting ``cancel_event`` (from any
    thread) stops the transfer and raises ``UpdateDownloadCancelled``.
    """
    sources = _download_sources(info)
    if not sources:
        raise UpdateDownloadError("更新信息中没有可下载的安装包链接。")

    download_dir = _download_dir()
    target = download_dir / _download_filename(info)
    expected_sha256 = (info.sha256 or "").strip().lower()

    try:
        download_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise UpdateDownloadError(f"下载安装包失败：{exc}") from exc
    try:
        ready = bool(expected_sha256) and target.exists() and _sha256_file(target) == expected_sha256
        size = target.stat().st_size if ready else 0
    except OSError:
        ready = False  # an unreadable earlier download is simply fetched again
    if ready:
        if progress_callback is not None:
            progress_callback(size, size)
        return target

    # A run that was killed or cancelled leaves its partial file behind, and a process
    # that is still alive keeps it locked.  Each run therefore writes to a file of its
    # own: a leftover is removed when it can be and is otherwise simply left alone.
    _remove_stale_partials(download_dir)
    partial = download_dir / f"{target.name}.{uuid.uuid4().hex[:8]}.part"

    failures: list[tuple[str, UpdateDownloadError]] = []
    for urls in sources:
        try:
            _download_source(urls, partial, info, expected_sha256, progress_callback, cancel_event)
        except UpdateDownloadCancelled:
            _remove_quietly(partial)
            raise
        except UpdateDownloadError as exc:
            _remove_quietly(partial)
            failures.append((urls[0], exc))
            continue
        try:
            partial.replace(target)
        except OSError as exc:  # a problem on this computer; another source would not help
            _remove_quietly(partial)
            raise UpdateDownloadError(f"下载安装包失败：{exc}") from exc
        return target

    if len(failures) == 1:
        raise failures[0][1]
    raise UpdateDownloadError(
        "\n".join(f"{urlsplit(url).hostname or url}: {error}" for url, error in failures)
    ) from failures[-1][1]


def _download_source(
    urls: tuple[str, ...],
    partial: Path,
    info: UpdateInfo,
    expected_sha256: str,
    progress_callback: ProgressCallback | None,
    cancel_event: threading.Event | None,
) -> None:
    """Fetch ``urls`` (one file, or its parts in order) into ``partial``.

    Raises ``UpdateDownloadError`` unless the result is complete and verified.
    """
    digest = hashlib.sha256()
    downloaded = 0
    total = 0
    last_report = 0.0
    single = len(urls) == 1
    try:
        with partial.open("wb") as handle:
            for index, url in enumerate(urls, start=1):
                _raise_if_cancelled(cancel_event)
                expected_part = _part_index_from_url(url)
                if not single and expected_part is not None and expected_part != index:
                    raise UpdateDownloadError("更新分片顺序不正确，请重新检查更新清单。")
                request = urllib.request.Request(
                    url,
                    headers={
                        "Accept": "application/octet-stream, */*",
                        "User-Agent": f"XRD-Analyzer-Updater/{info.current_version}",
                    },
                )
                with urllib.request.urlopen(request, timeout=60) as response:
                    try:
                        part_total = max(0, int(response.headers.get("Content-Length") or 0))
                    except ValueError:
                        part_total = 0
                    # The size of a split installer is unknown until its last part.
                    total = part_total if single else 0
                    part_downloaded = 0
                    read = getattr(response, "read1", None) or response.read
                    while True:
                        _raise_if_cancelled(cancel_event)
                        chunk = read(_READ_BYTES)
                        if not chunk:
                            break
                        handle.write(chunk)
                        digest.update(chunk)
                        downloaded += len(chunk)
                        part_downloaded += len(chunk)
                        now = time.monotonic()
                        if progress_callback is not None and now - last_report >= _PROGRESS_INTERVAL_S:
                            last_report = now
                            progress_callback(downloaded, total)
                    if part_total and part_downloaded != part_total:
                        raise UpdateDownloadError("下载安装包失败：连接中断，文件不完整。")
    except UpdateDownloadError:
        raise
    except urllib.error.HTTPError as exc:
        raise UpdateDownloadError(f"下载安装包失败：服务器返回 HTTP {exc.code}。") from exc
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", exc)
        raise UpdateDownloadError(f"下载安装包失败：无法连接更新源：{reason}") from exc
    except TimeoutError as exc:
        raise UpdateDownloadError("下载安装包失败：连接超时。") from exc
    except (OSError, http.client.HTTPException) as exc:
        raise UpdateDownloadError(f"下载安装包失败：{exc}") from exc

    if expected_sha256 and digest.hexdigest() != expected_sha256:
        raise UpdateDownloadError("安装包校验失败：下载文件的 SHA256 与更新清单不一致。")
    if progress_callback is not None:
        progress_callback(downloaded, downloaded)


def _download_sources(info: UpdateInfo) -> list[tuple[str, ...]]:
    """Each entry is one way to get the installer: a single link, or its parts in order."""
    sources: list[tuple[str, ...]] = []
    parts = tuple(str(part).strip() for part in (getattr(info, "download_parts", None) or ()) if str(part).strip())
    if parts:
        sources.append(parts)
    for url in (info.download_url, *(getattr(info, "fallback_download_urls", None) or ())):
        url = str(url or "").strip()
        if url and (url,) not in sources:
            sources.append((url,))
    return sources


def _raise_if_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise UpdateDownloadCancelled("已取消下载更新。")


def _remove_stale_partials(download_dir: Path) -> None:
    try:
        leftovers = list(download_dir.glob("*.part"))
    except OSError:
        return
    for leftover in leftovers:
        _remove_quietly(leftover)


def launch_update_and_exit(downloaded_exe: Path) -> None:
    exe_path = Path(downloaded_exe).resolve()
    if not exe_path.exists():
        raise UpdateDownloadError(f"找不到已下载的安装包：{exe_path}")

    if getattr(sys, "frozen", False):
        _launch_replacement_script(exe_path)
    else:
        subprocess.Popen(
            [str(exe_path)],
            cwd=str(exe_path.parent),
            close_fds=True,
            creationflags=_windows_detached_flags(),
        )


def _download_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "XRDAnalyzer" / "updates"
    return Path.home() / ".xrd_analyzer" / "updates"


def _download_filename(info: UpdateInfo) -> str:
    raw_name = (info.asset_name or "").strip() or "XRD-Analyzer.exe"
    suffix = Path(raw_name).suffix or ".exe"
    version = re.sub(r"[^0-9A-Za-z._-]+", "_", info.latest_version or "update")
    return f"XRD-Analyzer-v{version}{suffix}"


def _part_index_from_url(url: str) -> int | None:
    match = re.search(r"\.part(\d+)(?:$|[?#])", str(url), flags=re.IGNORECASE)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _remove_quietly(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def _append_update_log(path: Path, message: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")
    except OSError:
        pass


def _launch_replacement_script(downloaded_exe: Path) -> None:
    current_exe = Path(sys.executable).resolve()
    current_pid = os.getpid()
    script_dir = _download_dir()
    script_dir.mkdir(parents=True, exist_ok=True)
    script_path = script_dir / "apply_update.ps1"
    log_path = script_dir / "apply_update.log"
    backup_path = current_exe.with_name(current_exe.name + ".old")
    script_path.write_text(
        _replacement_script_text(current_exe, downloaded_exe, backup_path, log_path, current_pid),
        encoding="utf-8-sig",
    )
    _append_update_log(
        log_path,
        f"launcher prepared update script; old={current_exe} new={downloaded_exe} pid={current_pid}",
    )
    try:
        subprocess.Popen(
            [
                _powershell_executable(),
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script_path),
            ],
            cwd=str(script_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            creationflags=_windows_update_script_flags(),
        )
    except OSError as exc:
        _append_update_log(log_path, f"launcher failed to start update script: {exc}")
        raise UpdateDownloadError(f"Failed to launch update replacement script: {exc}") from exc


def _replacement_script_text(
    current_exe: Path,
    downloaded_exe: Path,
    backup_path: Path,
    log_path: Path,
    current_pid: int,
) -> str:
    return f"""$ErrorActionPreference = 'Stop'
$OldPath = {_ps_single_quoted(str(current_exe))}
$NewPath = {_ps_single_quoted(str(downloaded_exe))}
$BackupPath = {_ps_single_quoted(str(backup_path))}
$LogPath = {_ps_single_quoted(str(log_path))}
$OldProcessId = {int(current_pid)}
$TargetDir = Split-Path -Parent $OldPath

function Write-UpdateLog($Message) {{
    try {{
        $stamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss.fff'
        Add-Content -LiteralPath $LogPath -Value "$stamp $Message" -Encoding UTF8
    }} catch {{}}
}}

function Try-UnblockFile($Path) {{
    try {{
        if (Test-Path -LiteralPath $Path) {{
            Unblock-File -LiteralPath $Path -ErrorAction SilentlyContinue
            Write-UpdateLog ("unblocked " + $Path)
        }}
    }} catch {{
        Write-UpdateLog ("unblock failed for " + $Path + ": " + $_.Exception.Message)
    }}
}}

function Show-UpdateMessage($Message, $Title, $IconName) {{
    try {{
        Add-Type -AssemblyName System.Windows.Forms -ErrorAction SilentlyContinue
        $icon = [System.Windows.Forms.MessageBoxIcon]::Information
        if ($IconName -eq "Warning") {{
            $icon = [System.Windows.Forms.MessageBoxIcon]::Warning
        }} elseif ($IconName -eq "Error") {{
            $icon = [System.Windows.Forms.MessageBoxIcon]::Error
        }}
        [System.Windows.Forms.MessageBox]::Show(
            $Message,
            $Title,
            [System.Windows.Forms.MessageBoxButtons]::OK,
            $icon
        ) | Out-Null
    }} catch {{
        Write-UpdateLog "message box failed: $($_.Exception.Message)"
        try {{ msg * $Message 2>$null }} catch {{}}
    }}
}}

function Set-PyInstallerRestartEnvironment() {{
    try {{
        $env:PYINSTALLER_RESET_ENVIRONMENT = "1"
        Get-ChildItem Env: | Where-Object {{ $_.Name -like "_PYI_*" }} | ForEach-Object {{
            try {{
                Remove-Item -LiteralPath ("Env:" + $_.Name) -ErrorAction SilentlyContinue
            }} catch {{}}
        }}
        Write-UpdateLog "prepared clean PyInstaller restart environment"
    }} catch {{
        Write-UpdateLog "prepare PyInstaller restart environment failed: $($_.Exception.Message)"
    }}
}}

function Start-UpdatedExecutable($Path, $WorkingDir) {{
    Set-PyInstallerRestartEnvironment
    Start-Sleep -Milliseconds 1200
    Start-Process -FilePath $Path -WorkingDirectory $WorkingDir
}}

Write-UpdateLog "apply update started; old=$OldPath new=$NewPath pid=$OldProcessId"

try {{
    $process = Get-Process -Id $OldProcessId -ErrorAction SilentlyContinue
    if ($process) {{
        Write-UpdateLog "waiting for old process to exit"
        Wait-Process -Id $OldProcessId -Timeout 60 -ErrorAction SilentlyContinue
    }}
}} catch {{
    Write-UpdateLog "wait failed: $($_.Exception.Message)"
}}

for ($i = 0; $i -lt 120; $i++) {{
    Start-Sleep -Milliseconds 500
    try {{
        if (-not (Test-Path -LiteralPath $NewPath)) {{
            throw "downloaded update is missing: $NewPath"
        }}
        Try-UnblockFile $NewPath
        if (Test-Path -LiteralPath $BackupPath) {{
            Remove-Item -LiteralPath $BackupPath -Force -ErrorAction SilentlyContinue
        }}
        if (Test-Path -LiteralPath $OldPath) {{
            Move-Item -LiteralPath $OldPath -Destination $BackupPath -Force
        }}
        Copy-Item -LiteralPath $NewPath -Destination $OldPath -Force
        Try-UnblockFile $OldPath
        Write-UpdateLog "replacement succeeded"
        try {{
            Show-UpdateMessage "更新成功！即将重启软件。" "软件更新" "Information"
            Write-UpdateLog "success restart message confirmed"
            Start-UpdatedExecutable $OldPath $TargetDir
            Write-UpdateLog "replacement launch started after confirmation"
        }} catch {{
            Write-UpdateLog "confirmed launch failed: $($_.Exception.Message)"
            throw
        }}
        Remove-Item -LiteralPath $BackupPath -Force -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $NewPath -Force -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $MyInvocation.MyCommand.Path -Force -ErrorAction SilentlyContinue
        exit 0
    }} catch {{
        Write-UpdateLog "attempt $i failed: $($_.Exception.Message)"
        if ((-not (Test-Path -LiteralPath $OldPath)) -and (Test-Path -LiteralPath $BackupPath)) {{
            try {{
                Move-Item -LiteralPath $BackupPath -Destination $OldPath -Force
            }} catch {{}}
        }}
    }}
}}

Write-UpdateLog "replacement failed; asking user to run downloaded exe manually"
Try-UnblockFile $NewPath
try {{
    Show-UpdateMessage "自动更新失败，请手动运行已下载的更新文件：`n$NewPath" "软件更新失败" "Warning"
    Write-UpdateLog "fallback message shown"
    try {{
        Start-Process -FilePath explorer.exe -ArgumentList "/select,`"$NewPath`""
    }} catch {{}}
}} catch {{
    Write-UpdateLog "fallback message failed: $($_.Exception.Message)"
    try {{
        Start-Process -FilePath explorer.exe -ArgumentList "/select,`"$NewPath`""
    }} catch {{}}
    try {{ msg * "Update failed. Please manually run: $NewPath" 2>$null }} catch {{}}
}}
"""


def _ps_single_quoted(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def _windows_detached_flags() -> int:
    if os.name != "nt":
        return 0
    return getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
        subprocess, "DETACHED_PROCESS", 0
    )


def _windows_update_script_flags() -> int:
    if os.name != "nt":
        return 0
    return getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
        subprocess, "CREATE_NO_WINDOW", 0
    )


def _powershell_executable() -> str:
    if os.name != "nt":
        return "powershell"
    system_root = os.environ.get("SystemRoot") or r"C:\Windows"
    path = Path(system_root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    if path.exists():
        return str(path)
    return "powershell.exe"
