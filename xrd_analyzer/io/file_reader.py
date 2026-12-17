"""
io/file_reader.py
-----------------
XRD 数据文件统一读取接口。

支持格式
--------
  TXT  : 两列文本格式（第一行样品名称，后续为 2θ 与强度）
  RAW  : Bruker DIFFRAC 二进制格式（v1 / v3 RAW1.01 / v4 RAW4.00）
  RAW  : Rigaku ASCII 格式（.raw，以 "*" 开头的注释行）

公开接口
--------
  load_file(file_path)  → (x, y, sample_name, metadata)
    统一入口，自动识别格式，无需用户关心具体格式。

返回的 metadata 字典结构
-------------------------
  {
    "format":           str,          # "TXT" / "Bruker_RAW_v3" / "Bruker_RAW_v4" / "Rigaku_RAW"
    "sample_name":      str,
    "wavelength_Ka1":   float|None,   # nm（已从 Å 换算）
    "wavelength_Ka2":   float|None,
    "date":             str|None,
    "scan_mode":        str|None,
    "anode_material":   str|None,     # 如 "CU" "CO" "MO"
    "ranges": [                       # 各扫描段
        {"start": float, "step": float, "n_steps": int, "count_time": float|None}
    ]
  }
"""
import os
import struct
import numpy as np


# ===========================================================================
# 统一入口
# ===========================================================================

def load_file(file_path: str) -> tuple:
    """
    自动识别格式并读取 XRD 数据。

    Returns (x_data, y_data, sample_name, metadata)

    Raises ValueError 当格式无法识别或解析失败。
    """
    try:
        with open(file_path, "rb") as fh:
            magic = fh.read(8)
    except OSError as e:
        raise ValueError(f"无法打开文件: {e}")

    # Rigaku Ultima IV / RINT 二进制格式
    if magic[:4] == b"FI\x00\x00":
        return load_rigaku_ultima(file_path)

    # Bruker v1 ("RAW " + space, 老式格式)
    if magic[:4] == b"RAW ":
        return load_bruker_raw_v1(file_path)

    # Bruker v3
    if magic[:7] == b"RAW1.01":
        return load_bruker_raw_v3(file_path)

    # Bruker v4
    if magic[:7] == b"RAW4.00":
        return load_bruker_raw_v4(file_path)

    # Rigaku ASCII（以 '*' 开头，或 .raw 扩展名但非二进制）
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".raw" or magic[:1] == b"*":
        try:
            return load_rigaku_raw(file_path)
        except Exception:
            pass

    # 默认: TXT 两列格式
    x, y, name = load_txt_file(file_path)
    meta = _empty_meta("TXT", name)
    return x, y, name, meta


# ===========================================================================
# Rigaku Ultima IV / RINT 二进制格式  (magic = b"FI\x00\x00")
# ===========================================================================
#
# 仪器：Rigaku Ultima IV、D/Max 等系列
# 通过逆向工程自实际数据文件确认的字段位置：
#
#   [0:4]    magic = b"FI\x00\x00"
#   [104:128] char24 — 任务/样品名称（ASCII，可能为空）
#   [228:260] char32 — 仪器型号（ASCII）
#   [2958:2962] float32 LE — 扫描速度（°/min）。注意：不是起始角！
#   [2962:2966] float32 LE — 2θ 起始角（度）
#   [2966:2970] float32 LE — 2θ 终止角（度）
#   [2970:2974] float32 LE — 2θ 步长（度）
#   [3154:3158] uint32  LE — 数据点数 n
#   [3158:]  float32 × n — 强度数据（连续存放，直到文件末尾）
#
#   n = (end - start) / step + 1，且 3158 + 4n = file_size
#   2θ_array = start + [0, 1, ..., n-1] × step
#
# 以上布局经 119 个实测文件（DteX250(H) / D/teX Ultra / DteX100）与
# Jade 导出的 TXT 逐点比对确认。旧版曾把 [2958] 当作 θ 起始角、把数据拆成
# [3158:9162] + [9162:] 两段并按探测器型号猜测起始角，速度与起始角恰好
# 成比例时才正确（如 20°/min + 10° 起始会被读成 41°），现仅作为兜底保留。
#
# ===========================================================================

_RIGAKU_HDR           = 9162   # 旧版假定的数据起点（仅兜底路径使用）
_RIGAKU_THETA_START   = 2958   # float32: 扫描速度 (°/min)；旧版误作 θ 起始角
_RIGAKU_START         = 2962   # float32: 2theta start (°)
_RIGAKU_END           = 2966   # float32: 2theta end (°)
_RIGAKU_STEP          = 2970   # float32: 2theta step (°)
_RIGAKU_NPTS          = 3154   # uint32 : 数据点数
_RIGAKU_DATA          = 3158   # float32 × n: 强度数据
_RIGAKU_SAMPLE_NAME   = 104    # char24: job / sample name
_RIGAKU_INSTRUMENT    = 228    # char32: instrument model


def load_rigaku_ultima(file_path: str) -> tuple:
    """
    解析 Rigaku Ultima IV / RINT 二进制格式 (magic = b'FI\x00\x00')。
    字段偏移通过对实测数据文件逆向工程确认。
    """
    import datetime as _dt, re as _re

    with open(file_path, "rb") as fh:
        raw = fh.read()

    total = len(raw)
    if total < _RIGAKU_HDR + 4:
        raise ValueError(f"文件过小（{total} bytes），无法解析为 Rigaku 二进制格式")

    n_steps = (total - _RIGAKU_HDR) // 4
    if n_steps < 2:
        raise ValueError("数据点数不足，文件可能损坏")

    # ── 扫描参数 ────────────────────────────────────────────────────────
    theta_start     = struct.unpack_from("<f", raw, _RIGAKU_THETA_START)[0]
    step            = struct.unpack_from("<f", raw, _RIGAKU_STEP)[0]
    two_theta_start = theta_start * 2.0
    two_theta_end   = round(two_theta_start + (n_steps - 1) * step, 4)

    # ── 标准布局：起始角/终止角/步长/点数直接取自文件头 ─────────────────
    hdr_layout = False
    scan_speed = None
    try:
        h_start = struct.unpack_from("<f", raw, _RIGAKU_START)[0]
        h_end   = struct.unpack_from("<f", raw, _RIGAKU_END)[0]
        h_n     = struct.unpack_from("<I", raw, _RIGAKU_NPTS)[0]
        if (
            _valid(h_start, step, h_n)
            and h_n >= 2
            and _RIGAKU_DATA + 4 * h_n <= total
            and abs(h_start + (h_n - 1) * step - h_end) <= 1.5 * step
        ):
            hdr_layout      = True
            step            = round(float(step), 6)      # 消除 float32 尾差
            n_steps         = int(h_n)
            two_theta_start = round(float(h_start), 4)
            two_theta_end   = round(two_theta_start + (n_steps - 1) * step, 4)
            if 0.0 < theta_start <= 200.0:
                scan_speed = round(float(theta_start), 4)
    except struct.error:
        pass

    if not (0.0 <= two_theta_start <= 170.0 and 1e-5 < step <= 5.0):
        raise ValueError(
            f"扫描参数异常（2θ_start={two_theta_start:.3f}°, step={step:.5f}°），"
            "可能不是 Rigaku Ultima 格式或文件损坏。"
        )

    # ── 元数据读取工具 ────────────────────────────────────────────────────
    def _rsc(off, L):
        """读字符串，去掉首个 null 字节及之后内容。"""
        s = _read_str(raw, off, L)
        s = _re.sub(r'\x00.*', '', s).strip()
        return s or None

    # ── 样品与文件信息 ────────────────────────────────────────────────────
    # 该旧式 Rigaku 二进制字段没有公开格式说明，只作为候选名称读取；
    # 字段为空时保持样品名为空，不用文件名冒充样品名。
    sample_name = _rsc(104, 24) or ""
    cond_file    = _rsc(204, 24)                        # 测量条件文件 (*.mcd)

    # ── 测量日期（off=36, Unix timestamp uint32）────────────────────────
    meas_date = None
    try:
        ts = struct.unpack_from("<I", raw, 36)[0]
        if 1_000_000_000 < ts < 2_000_000_000:
            meas_date = _dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        pass

    # ── 仪器信息 ──────────────────────────────────────────────────────────
    instrument = _rsc(228, 64)                          # 仪器型号
    try:
        rv = struct.unpack_from("<f", raw, 296)[0]
        instrument_radius = f"{rv:.0f} mm" if 50 < rv < 2000 else None
    except Exception:
        instrument_radius = None

    # 靶材（off=1238 "Cu"/"Co"/"Fe" 等2字节ASCII）
    anode = _rsc(1238, 4) or "Cu"
    # 波长（Cu Kα1=0.15406nm, Co Kα1=0.17890nm, Mo=0.07093nm）
    _ANODE_WAVE = {"Cu":(0.15406,0.15444),"Co":(0.17890,0.17929),
                   "Fe":(0.19360,0.19399),"Mo":(0.07093,0.07136)}
    lam1, lam2 = _ANODE_WAVE.get(anode, (0.15406, 0.15444))

    # ── 光学 / 狭缝 / 探测器 ──────────────────────────────────────────────
    optical_config = _rsc(308, 24)   # 光学配置 "Standard Att."
    slit_div       = _rsc(372, 16)   # 发散狭缝
    slit_incident  = _rsc(436, 16)   # 入射/水平发散狭缝
    slit_scatter   = _rsc(500, 16)   # 散射狭缝
    slit_receive   = _rsc(564, 16)   # 接收狭缝
    kbeta_filter   = _rsc(884, 20)   # Kβ滤片 / 单色器
    detector       = _rsc(1132, 16)  # 探测器
    scan_axis      = _rsc(2206, 8)   # 扫描轴 "1 deg." / "1/2deg"

    # ── DteX PSD 两段存储格式检测 ────────────────────────────────────────
    #
    # Rigaku DteX100/DteX250 系列 PSD 在某些模式下分两块存储数据：
    #   1. "帧数据"：off=3158 处的 n_extra 个 float32（低角度段）
    #   2. "扫描数据"：off=9162（标准区）的 n_main 个 float32
    #
    # 识别条件（三重验证）：
    #   A. detector 含 "DteX" 且不含 "Ultra"
    #   B. off=3154 的 uint32 = n_extra + n_main（合理总点数）
    #   C. PSD 公式算出的峰位 ≥ 25°（物理合理性）
    #
    # 2θ_start 计算规律（逆向工程确认）：
    #   DteX100 / '0.625'   → 2θ_start = off2958
    #   D/teX Ultra / '1 deg.' → 2θ_start = off2958 × 4
    #   DteX250(H) / 其他      → 2θ_start = off2958 × 2 + 1°
    #
    psd_frame_detected = False
    det_str = (detector or "").upper().replace(" ", "").replace("/", "")
    ax_str  = (scan_axis or "")

    if not hdr_layout and "DTEX" in det_str:
        try:
            n_total_cand = struct.unpack_from("<I", raw, 3154)[0]
            n_extra = n_total_cand - n_steps
            if 100 < n_extra < 5000 and (3158 + n_extra * 4 <= _RIGAKU_HDR):
                extra_c = list(struct.unpack_from(f"<{n_extra}f", raw, 3158))
                main_c  = list(struct.unpack_from(f"<{n_steps}f", raw, _RIGAKU_HDR))
                combined = extra_c + main_c

                # 计算 PSD 起始角
                if "ULTRA" in det_str and "1" in ax_str:
                    start_psd = theta_start * 4.0
                elif "DTEX100" in det_str or "0.625" in ax_str:
                    start_psd = theta_start
                else:
                    start_psd = theta_start * 2.0 + 1.0

                # 物理合理性校验
                peak_idx_psd = combined.index(max(combined))
                if start_psd + peak_idx_psd * step >= 25.0:
                    psd_frame_detected = True
                    n_steps         = len(combined)
                    counts          = combined
                    two_theta_start = start_psd
                    two_theta_end   = round(two_theta_start + (n_steps - 1) * step, 4)
        except Exception:
            pass

    # ── 强度数据 ─────────────────────────────────────────────────────────
    if hdr_layout:
        counts = list(struct.unpack_from(f"<{n_steps}f", raw, _RIGAKU_DATA))
    elif not psd_frame_detected:
        counts = list(struct.unpack_from(f"<{n_steps}f", raw, _RIGAKU_HDR))

    meta = {
        # ── 通用字段 ────────────────────────────────────────────────────
        "format":            "Rigaku_Ultima",
        "sample_name":       sample_name,
        "wavelength_Ka1":    lam1,
        "wavelength_Ka2":    lam2,
        "date":              meas_date,
        "scan_mode":         "2θ/θ",
        "anode_material":    anode,
        "ranges": [{
            "start":      round(two_theta_start, 4),
            "step":       round(step, 6),
            "n_steps":    n_steps,
            "count_time": None,
            "end":        two_theta_end,
        }],
        # ── Rigaku Ultima 专有字段 ───────────────────────────────────────
        "instrument":        instrument,
        "instrument_radius": instrument_radius,
        "condition_file":    cond_file,
        "optical_config":    optical_config,
        "slit_div":          slit_div,
        "slit_incident":     slit_incident,
        "slit_scatter":      slit_scatter,
        "slit_receive":      slit_receive,
        "kbeta_filter":      kbeta_filter,
        "detector":          detector,
        "scan_axis":         scan_axis,
        "instrument_id":     None,
        "psd_frame":         psd_frame_detected,   # True = 兜底路径的两段拼接
        "scan_speed":        scan_speed,           # °/min
    }
    return (
        np.array([two_theta_start + i * step for i in range(n_steps)], dtype=float),
        np.array(counts, dtype=float),
        sample_name,
        meta,
    )


# ===========================================================================
# Bruker RAW v1  ("RAW " + space)
# ===========================================================================
#
# 这是最古老的 Bruker 二进制格式，见于早期 D5000、D8 等仪器。
# 单个扫描段的头部为 156 字节（含开头的 ``RAW `` 标志）：
#
#   [0:4]   magic = b"RAW "  (注意末尾是空格，不是"RAW1.01")
#   [4:8]   uint32 LE: n_steps
#   [8:12]  float32 LE: 每步计数时间
#   [12:16] float32 LE: step_size（步长，°）
#   [24:28] float32 LE: 2θ 起始角（实测确认）
#   [28:32] float32 LE: θ 起始角
#   [32:36] float32 LE: χ 起始角
#   [36:40] float32 LE: φ 起始角
#   [40:72] char[32]:  样品名
#   [72:76] float32 LE: λKα1（Å）
#   [76:80] float32 LE: λKα2（Å）
#   [152:156] uint32 LE: 是否还有下一个扫描段
#   [156:]  float32 × n_steps: 强度数据
#
# 字段布局以 xylib 为主，并与其引用的 DIFFRAC 格式资料保持一致。
# ===========================================================================

_V1_FILE_HDR = 156

def load_bruker_raw_v1(file_path: str) -> tuple:
    """解析 Bruker RAW v1 (b'RAW ') 二进制格式。"""
    with open(file_path, "rb") as fh:
        raw = fh.read()

    if raw[:4] != b"RAW ":
        raise ValueError("魔术字节不符（期望 b'RAW '）")

    total = len(raw)
    if total < _V1_FILE_HDR + 4:
        raise ValueError("文件过小，无法解析（可能已损坏）")

    offset = 0
    range_index = 0
    all_x, all_y, ranges_meta = [], [], []
    embedded_name = ""
    lam1 = lam2 = None

    while offset < total:
        # 第一段以及一部分多段文件会重复 ``RAW `` 标志；早期文件的
        # 后续段可能直接从 n_steps 开始。两种形式均见于 xylib 读取器。
        has_magic = raw[offset:offset + 4] == b"RAW "
        values_offset = offset + 4 if has_magic else offset
        header_end = values_offset + 152
        if header_end > total:
            raise ValueError(f"第 {range_index + 1} 段头部不完整")

        n_steps = struct.unpack_from("<I", raw, values_offset)[0]
        count_time = struct.unpack_from("<f", raw, values_offset + 4)[0]
        step = struct.unpack_from("<f", raw, values_offset + 8)[0]
        scan_mode_code = struct.unpack_from("<I", raw, values_offset + 12)[0]
        start_2th = struct.unpack_from("<f", raw, values_offset + 20)[0]
        range_name = _read_name_field(raw, values_offset + 36, 32)
        ka1_a = struct.unpack_from("<f", raw, values_offset + 68)[0]
        ka2_a = struct.unpack_from("<f", raw, values_offset + 72)[0]
        following_range = struct.unpack_from("<I", raw, values_offset + 148)[0]

        if not _valid(start_2th, step, n_steps):
            raise ValueError(
                f"第 {range_index + 1} 段参数异常 "
                f"(start={start_2th:.3f}°, step={step:.5f}°, n={n_steps})"
            )

        data_start = header_end
        data_end = data_start + n_steps * 4
        if data_end > total:
            raise ValueError(
                f"第 {range_index + 1} 段数据超出文件边界"
                f"（期望结束于 {data_end}，实际 {total} 字节）"
            )

        counts = struct.unpack_from(f"<{n_steps}f", raw, data_start)
        all_x.extend(start_2th + i * step for i in range(n_steps))
        all_y.extend(counts)
        item = _range_dict(start_2th, step, n_steps, count_time)
        item.update({
            "end": round(start_2th + (n_steps - 1) * step, 4),
            "scan_mode_code": int(scan_mode_code),
            "data_offset": int(data_start),
        })
        ranges_meta.append(item)

        if not embedded_name and range_name:
            embedded_name = range_name
        if lam1 is None:
            lam1 = _angstrom_to_nm(ka1_a)
            lam2 = _angstrom_to_nm(ka2_a)

        range_index += 1
        offset = data_end
        if not following_range:
            break
        if range_index > 100:
            raise ValueError("扫描段数量异常（超过 100）")

    if not all_x:
        raise ValueError("文件中未找到有效数据点")

    sample_name = embedded_name

    meta = {
        "format":            "Bruker_RAW_v1",
        "sample_name":       sample_name,
        "wavelength_Ka1":    lam1,
        "wavelength_Ka2":    lam2,
        "date":              None,
        "scan_mode":         "2θ/θ",
        "anode_material":    "Cu" if (lam1 and 0.150 < lam1 < 0.156) else None,
        "instrument_id":     None,
        "instrument":        None,
        "instrument_radius": None,
        "condition_file":    None,
        "optical_config":    None,
        "slit_div":          None,
        "slit_incident":     None,
        "slit_scatter":      None,
        "slit_receive":      None,
        "kbeta_filter":      None,
        "detector":          None,
        "scan_axis":         None,
        "ranges":            ranges_meta,
    }
    return (
        np.array(all_x, dtype=float),
        np.array(all_y, dtype=float),
        sample_name,
        meta,
    )


# ===========================================================================
# TXT
# ===========================================================================

def load_txt_file(file_path: str) -> tuple:
    """
    读取两列 TXT 格式。
    第 1 行为样品名称，第 2 行起为 '2θ  强度' 数值对。
    Returns (x_data, y_data, sample_name)
    """
    with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
        first_line = fh.readline().strip()
        # Reuse the explicitly decoded stream.  Passing the filename back to
        # np.loadtxt would use the Windows locale encoding and can fail when a
        # UTF-8 sample name contains Chinese characters, even with skiprows=1.
        data = np.loadtxt(fh)

    sample_name = first_line if first_line else _stem(file_path)

    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(
            f"文件格式错误：期望至少 2 列数值，实际 shape={data.shape}。\n"
            "请确认第 1 行为样品名称，第 2 行起为 '2θ  强度' 格式。"
        )
    return data[:, 0], data[:, 1], sample_name


# ===========================================================================
# Bruker RAW v3  (RAW1.01)
# ===========================================================================
#
# 文件结构（小端序）:
#   [0:712]   文件头（712 bytes）
#     [0:7]   magic b'RAW1.01'
#     [7]     保留
#     [8:12]  uint32 — 文件状态
#     [12:16] uint32 — 扫描段数
#     [326:386] char60 — SAMPLE_ID
#     [608:612] char4  — 阳极元素 (e.g. b'CU  ')
#     [624:632] float64 — λKα1 (Å)
#     [632:640] float64 — λKα2 (Å)
#   每段 = 固定段头 + 补充段头 + n_steps×float32
#   段头:
#     [0:4]     uint32  — 固定段头长度（标准值 304）
#     [4:8]     uint32  — n_steps
#     [8:16]    float64 — θ 起始角（°）
#     [16:24]   float64 — 2θ 起始角（°）
#     [176:184] float64 — step_size（°）
#     [192:196] float32 — count_time（s/step）
#     [256:260] uint32  — 补充段头长度
#
# 布局依据：xylib 的 bruker_raw.cpp（其 v3 实现引用 Bruker 2002 手册），
# 并与 GSAS-II 的 G2pwd_BrukerRAW.py 交叉核对。
# ===========================================================================

_V3_FILE_HDR  = 712
_V3_RANGE_HDR = 304


def load_bruker_raw_v3(file_path: str) -> tuple:
    """按 DIFFRACplus 标准布局解析 Bruker RAW v3 (RAW1.01)。"""
    import datetime as _dt

    with open(file_path, "rb") as fh:
        raw = fh.read()

    if raw[:7] != b"RAW1.01":
        raise ValueError("魔术字节不符（期望 RAW1.01）")

    total = len(raw)
    if total < _V3_FILE_HDR:
        raise ValueError("文件头不完整（Bruker RAW v3 至少需要 712 字节）")

    # ── 文件头元数据 ─────────────────────────────────────────────────────
    embedded_name = _read_name_field(raw, 326, 60)
    sample_name = embedded_name

    file_status_code = struct.unpack_from("<I", raw, 8)[0]
    file_status = {
        1: "done",
        2: "active",
        3: "aborted",
        4: "interrupted",
    }.get(file_status_code, "unknown")
    n_ranges = struct.unpack_from("<I", raw, 12)[0]
    if not (1 <= n_ranges <= 100):
        raise ValueError(f"扫描段数量异常：{n_ranges}")

    date_str = _read_str(raw, 16, 10)   # "03/28/25" 或 "MM/DD/YY"
    time_str = _read_str(raw, 26, 10)   # "02:04:18"
    operator = _read_str(raw, 36, 72)
    site = _read_str(raw, 108, 218)
    comment = _read_str(raw, 386, 160)

    # 整合日期时间
    meas_date = None
    if date_str:
        # 格式 "MM/DD/YY" → 转成 YYYY-MM-DD HH:MM:SS
        try:
            dt_obj = _dt.datetime.strptime(date_str.strip(), "%m/%d/%y")
            meas_date = dt_obj.strftime("%Y-%m-%d")
            if time_str:
                meas_date += f" {time_str.strip()}"
        except ValueError:
            meas_date = f"{date_str} {time_str}".strip()
    # 靶材 + 波长（标准 v3 位置）
    anode = _read_str(raw, 608, 4) or None
    lam1  = _angstrom_to_nm(_read_f64(raw, 624))
    lam2  = _angstrom_to_nm(_read_f64(raw, 632))
    measurement_time = _read_f32(raw, 664)

    # ── 解析各段 ────────────────────────────────────────────────────────
    offset = _V3_FILE_HDR
    all_x, all_y, ranges_meta = [], [], []
    last_data_end = offset

    for i in range(n_ranges):
        if offset + _V3_RANGE_HDR > total:
            raise ValueError(f"第 {i + 1} 段头部不完整")

        range_header_size = struct.unpack_from("<I", raw, offset)[0]
        # xylib 按 Bruker 2002 格式手册要求该值必须为 304。这里同样
        # 使用严格门槛，避免错位后仍拼出一条“看起来合理”的曲线。
        if range_header_size != _V3_RANGE_HDR:
            raise ValueError(
                f"第 {i + 1} 段头长度异常：{range_header_size}"
            )

        n_steps = struct.unpack_from("<I", raw, offset + 4)[0]
        start_theta = struct.unpack_from("<d", raw, offset + 8)[0]
        start = struct.unpack_from("<d", raw, offset + 16)[0]
        step = struct.unpack_from("<d", raw, offset + 176)[0]
        count_time = struct.unpack_from("<f", raw, offset + 192)[0]
        generator_voltage = struct.unpack_from("<I", raw, offset + 224)[0]
        generator_current = struct.unpack_from("<I", raw, offset + 228)[0]
        used_wavelength = _angstrom_to_nm(_read_f64(raw, offset + 240))
        supplemental_header_size = struct.unpack_from("<I", raw, offset + 256)[0]

        if not _valid(start, step, n_steps):
            raise ValueError(
                f"第 {i + 1} 段参数异常 "
                f"(start={start:.3f}°, step={step:.5f}°, n={n_steps})"
            )
        if supplemental_header_size > total:
            raise ValueError(
                f"第 {i + 1} 段补充头长度异常：{supplemental_header_size}"
            )

        data_start = offset + range_header_size + supplemental_header_size
        data_end   = data_start + n_steps * 4
        if data_end > total:
            raise ValueError(f"第 {i+1} 段数据超出文件边界（文件可能被截断）")

        counts = struct.unpack_from(f"<{n_steps}f", raw, data_start)
        all_x.extend(start + j * step for j in range(n_steps))
        all_y.extend(counts)
        range_meta = _range_dict(start, step, n_steps, count_time)
        range_meta.update({
            "end": round(start + (n_steps - 1) * step, 4),
            "start_theta": float(start_theta),
            "range_header_size": int(range_header_size),
            "supplemental_header_size": int(supplemental_header_size),
            "data_offset": int(data_start),
            "generator_voltage": int(generator_voltage),
            "generator_current": int(generator_current),
            "used_wavelength": used_wavelength,
        })
        ranges_meta.append(range_meta)
        last_data_end = data_end
        offset = data_end

    if not all_x:
        raise ValueError("文件中未找到有效数据点")

    meta = {
        "format":            "Bruker_RAW_v3",
        "sample_name":       sample_name,
        "wavelength_Ka1":    lam1,
        "wavelength_Ka2":    lam2,
        "date":              meas_date,
        "scan_mode":         "2θ/θ",
        "anode_material":    anode,
        "operator":          operator or None,
        "site":              site or None,
        "comment":           comment or None,
        "file_status":       file_status,
        "file_status_code":  int(file_status_code),
        "measurement_time":  measurement_time,
        "instrument":        None,
        "instrument_radius": None,
        "condition_file":    None,
        "optical_config":    None,
        "slit_div":          None,
        "slit_incident":     None,
        "slit_scatter":      None,
        "slit_receive":      None,
        "kbeta_filter":      None,
        "detector":          None,
        "scan_axis":         None,
        "instrument_id":     None,
        "trailing_bytes":    max(0, total - last_data_end),
        "ranges":            ranges_meta,
    }
    return np.array(all_x), np.array(all_y), sample_name, meta


# ===========================================================================
# Bruker RAW v4  (RAW4.00)
# ===========================================================================
#
# 文件头长度为 61 字节，之后是小端序数值类型的变长分段。全局分段类型
# 10/30/60 分别表示 VarInfo、X 射线源和驱动器信息；类型 0/160 开始
# 一个测量范围。这里按 xylib 的结构遍历，并用 GSAS-II 的 Detector Scan
# 支持与字段位置进行交叉验证。
# ===========================================================================

_V4_FILE_HDR = 61
_V4_RANGE_BASE_HDR = 160
_V4_SUPPORTED_SCAN_TYPES = {
    "Locked Coupled",
    "Unlocked Coupled",
    "Detector Scan",
}

def load_bruker_raw_v4(file_path: str) -> tuple:
    """按分段结构解析 Bruker RAW v4 (RAW4.00)。"""
    with open(file_path, "rb") as fh:
        raw = fh.read()

    if raw[:7] != b"RAW4.00":
        raise ValueError("魔术字节不符（期望 RAW4.00）")

    total = len(raw)
    if total < _V4_FILE_HDR:
        raise ValueError("文件头不完整（Bruker RAW v4 至少需要 61 字节）")

    date_str = _read_str(raw, 12, 12)
    time_str = _read_str(raw, 24, 10)
    date = " ".join(part for part in (date_str, time_str) if part) or None
    anode = None
    lam1 = lam2 = None
    var_info: dict[str, str] = {}
    all_x, all_y, ranges_meta = [], [], []
    skipped_scan_types: list[str] = []

    offset = _V4_FILE_HDR
    range_index = 0

    # 全局元数据分段。类型 0/160 本身是范围头的第一个字段，不能跳过。
    while offset + 4 <= total:
        segment_type = struct.unpack_from("<I", raw, offset)[0]
        if segment_type in (0, 160):
            break
        if offset + 8 > total:
            raise ValueError("RAW v4 全局分段头部不完整")
        segment_len = struct.unpack_from("<I", raw, offset + 4)[0]
        _validate_segment_bounds(
            total, offset, segment_len, "RAW v4 全局分段"
        )

        if segment_type == 10:
            if segment_len < 36:
                raise ValueError(f"RAW v4 VarInfo 分段过短：{segment_len}")
            tag_name = _read_str(raw, offset + 12, 24)
            tag_value = _read_str(raw, offset + 36, segment_len - 36)
            if tag_name:
                var_info[tag_name] = tag_value
        elif segment_type == 30:
            if segment_len < 120:
                raise ValueError(f"RAW v4 X 射线源分段过短：{segment_len}")
            lam1 = _angstrom_to_nm(_read_f64(raw, offset + 80))
            lam2 = _angstrom_to_nm(_read_f64(raw, offset + 88))
            anode = _read_str(raw, offset + 116, 4) or None

        offset += segment_len

    while offset + 4 <= total:
        range_type = struct.unpack_from("<I", raw, offset)[0]
        if range_type not in (0, 160):
            raise ValueError(
                f"第 {range_index + 1} 段类型异常：{range_type}"
            )
        if offset + _V4_RANGE_BASE_HDR > total:
            raise ValueError(f"第 {range_index + 1} 段基础头部不完整")

        scan_type = _read_str(raw, offset + 32, 24)
        start = struct.unpack_from("<d", raw, offset + 72)[0]
        step = struct.unpack_from("<d", raw, offset + 80)[0]
        n_steps = struct.unpack_from("<I", raw, offset + 88)[0]
        count_time = struct.unpack_from("<f", raw, offset + 92)[0]
        generator_voltage = struct.unpack_from("<f", raw, offset + 100)[0]
        generator_current = struct.unpack_from("<f", raw, offset + 104)[0]
        used_wavelength = _angstrom_to_nm(_read_f64(raw, offset + 112))
        datum_size = struct.unpack_from("<I", raw, offset + 136)[0]
        extra_headers_size = struct.unpack_from("<I", raw, offset + 140)[0]

        if not _valid(start, step, n_steps):
            raise ValueError(
                f"第 {range_index + 1} 段参数异常 "
                f"(start={start:.3f}°, step={step:.5f}°, n={n_steps})"
            )
        if not (4 <= datum_size <= 4096):
            raise ValueError(
                f"第 {range_index + 1} 段单点记录长度异常：{datum_size}"
            )

        extra_start = offset + _V4_RANGE_BASE_HDR
        data_start = extra_start + extra_headers_size
        if data_start > total:
            raise ValueError(f"第 {range_index + 1} 段扩展头部超出文件边界")

        axes = _parse_v4_range_segments(
            raw,
            extra_start,
            extra_headers_size,
            range_index=range_index,
        )
        data_end = data_start + n_steps * datum_size
        if data_end > total:
            raise ValueError(f"第 {range_index + 1} 段数据超出文件边界")

        if scan_type in _V4_SUPPORTED_SCAN_TYPES:
            if datum_size == 4:
                counts = np.frombuffer(
                    raw, dtype="<f4", count=n_steps, offset=data_start
                ).astype(float)
            else:
                # datum_size 可包含强度之外的逐点变量；强度始终是每条记录
                # 的第一个 float32。按声明的记录长度跨步，避免读入附加值。
                counts = np.ndarray(
                    shape=(n_steps,),
                    dtype="<f4",
                    buffer=raw,
                    offset=data_start,
                    strides=(datum_size,),
                ).astype(float)

            all_x.extend(start + j * step for j in range(n_steps))
            all_y.extend(counts.tolist())
            item = _range_dict(start, step, n_steps, count_time)
            item.update({
                "end": round(start + (n_steps - 1) * step, 4),
                "scan_type": scan_type,
                "range_type": int(range_type),
                "datum_size": int(datum_size),
                "extra_headers_size": int(extra_headers_size),
                "data_offset": int(data_start),
                "generator_voltage": float(generator_voltage),
                "generator_current": float(generator_current),
                "used_wavelength": used_wavelength,
                "axes": axes,
            })
            ranges_meta.append(item)
        else:
            skipped_scan_types.append(scan_type or "<empty>")

        range_index += 1
        offset = data_end

    if not all_x:
        detail = ", ".join(skipped_scan_types)
        if detail:
            raise ValueError(f"Bruker RAW v4 中没有受支持的扫描类型：{detail}")
        raise ValueError("Bruker RAW v4 文件中未找到有效测量范围")

    sample_name = _v4_sample_name(var_info)

    meta = {
        "format":              "Bruker_RAW_v4",
        "sample_name":         sample_name,
        "wavelength_Ka1":      lam1,
        "wavelength_Ka2":      lam2,
        "date":                date,
        "scan_mode":           ranges_meta[0].get("scan_type"),
        "anode_material":      anode,
        "var_info":            var_info,
        "skipped_scan_types":  skipped_scan_types,
        "ranges":              ranges_meta,
    }
    return np.array(all_x), np.array(all_y), sample_name, meta


def _validate_segment_bounds(total: int, offset: int, length: int, label: str) -> None:
    if length < 8:
        raise ValueError(f"{label}长度异常：{length}")
    if offset + length > total:
        raise ValueError(f"{label}超出文件边界")


def _parse_v4_range_segments(
    raw: bytes,
    offset: int,
    total_size: int,
    *,
    range_index: int,
) -> dict[str, float]:
    """读取一个 RAW v4 范围的扩展段，并返回已命名轴的起始位置。"""
    end = offset + total_size
    if end > len(raw):
        raise ValueError(f"第 {range_index + 1} 段扩展头部超出文件边界")

    axes: dict[str, float] = {}
    while offset < end:
        if offset + 8 > end:
            raise ValueError(f"第 {range_index + 1} 段扩展分段头部不完整")
        segment_type, segment_len = struct.unpack_from("<II", raw, offset)
        if segment_len < 8 or offset + segment_len > end:
            raise ValueError(
                f"第 {range_index + 1} 段扩展分段长度异常：{segment_len}"
            )
        if segment_type == 50 and segment_len >= 64:
            axis_name = _read_str(raw, offset + 12, 24)
            axis_start = _read_f64(raw, offset + 56)
            if axis_name and axis_start is not None:
                axes[axis_name] = float(axis_start)
        offset += segment_len
    return axes


def _v4_sample_name(var_info: dict[str, str]) -> str:
    """只接受明确的样品标签，不把任意可打印 VarInfo 当作样品名。"""
    accepted = {"SAMPLEID", "SAMPLENAME", "SAMPLE"}
    for tag, value in var_info.items():
        normalized = "".join(ch for ch in tag.upper() if ch.isalnum())
        if normalized in accepted and value and value.isprintable():
            return value
    return ""


# ===========================================================================
# Rigaku RAW  (ASCII)
# ===========================================================================

def load_rigaku_raw(file_path: str) -> tuple:
    """解析 Rigaku ASCII .raw 格式（注释行以 '*' 开头）。"""
    sample_name = ""
    date = anode = lam1 = None
    start_angle = step_size = None
    x_vals, y_vals = [], []

    with open(file_path, "r", encoding="latin-1", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\r\n")
            if line.startswith("*"):
                content = line[1:].strip()
                for sep in ("=", " "):
                    if sep in content:
                        k, _, v = content.partition(sep)
                        k, v = k.strip().upper(), v.strip()
                        if k in ("SAMPLE", "SAMPLENAME", "NAME"):
                            sample_name = v or sample_name
                        elif k in ("DATE", "MEAS_DATE"):
                            date = v
                        elif k in ("TARGET", "ANODE", "TUBE"):
                            anode = v
                        elif k in ("WAVE1", "LAMBDA", "WAVELENGTH"):
                            try:
                                f = float(v)
                                lam1 = f / 10.0 if f > 0.1 else f  # Å→nm
                            except ValueError:
                                pass
                        elif k in ("2THETASTART", "START"):
                            try: start_angle = float(v)
                            except ValueError: pass
                        elif k in ("STEP", "STEPSIZE", "SCAN_STEP"):
                            try: step_size = float(v)
                            except ValueError: pass
                        break
                continue

            if not line.strip():
                continue

            parts = line.split()
            try:
                if len(parts) >= 2:
                    x_vals.append(float(parts[0]))
                    y_vals.append(float(parts[1]))
                elif len(parts) == 1 and step_size and start_angle is not None:
                    x_vals.append(start_angle + len(y_vals) * step_size)
                    y_vals.append(float(parts[0]))
            except ValueError:
                continue

    if len(x_vals) < 5:
        raise ValueError("Rigaku RAW 文件有效数据点不足（<5），请检查格式。")

    ranges_meta = [{
        "start":      round(x_vals[0], 4),
        "step":       round(x_vals[1] - x_vals[0], 6) if len(x_vals) > 1 else None,
        "n_steps":    len(x_vals),
        "count_time": None,
    }]
    meta = {
        "format":         "Rigaku_RAW",
        "sample_name":    sample_name,
        "wavelength_Ka1": lam1,
        "wavelength_Ka2": None,
        "date":           date,
        "scan_mode":      None,
        "anode_material": anode,
        "ranges":         ranges_meta,
    }
    return np.array(x_vals), np.array(y_vals), sample_name, meta


# ===========================================================================
# 内部工具
# ===========================================================================

def _stem(file_path: str) -> str:
    return os.path.splitext(os.path.basename(file_path))[0]


def _read_str(data: bytes, offset: int, length: int) -> str:
    try:
        field = data[offset:offset + length].split(b"\x00", 1)[0]
        return field.decode("latin-1").strip()
    except Exception:
        return ""


def _read_name_field(data: bytes, offset: int, length: int) -> str:
    """读取明确的名称字段；含控制字符时视为无效而回退文件名。"""
    value = _read_str(data, offset, length)
    return value if value and value.isprintable() else ""


def _read_f64(data: bytes, offset: int):
    try:
        v = struct.unpack_from("<d", data, offset)[0]
        return v if (v == v) and abs(v) < 1e15 else None  # NaN/Inf 过滤
    except Exception:
        return None


def _read_f32(data: bytes, offset: int):
    try:
        value = struct.unpack_from("<f", data, offset)[0]
        return value if np.isfinite(value) else None
    except (struct.error, TypeError):
        return None


def _angstrom_to_nm(val):
    """将 Å 转换为 nm；非物理值返回 None。"""
    if val is None:
        return None
    return val / 10.0 if 0.05 < val < 3.0 else None


def _valid(start: float, step: float, n: int) -> bool:
    return (0.0 <= start <= 175.0) and (1e-5 < step <= 5.0) and (1 <= n <= 200_000)


def _range_dict(start, step, n_steps, count_time) -> dict:
    return {
        "start":      round(float(start), 4),
        "step":       round(float(step), 6),
        "n_steps":    int(n_steps),
        "count_time": round(float(count_time), 3) if count_time else None,
    }


def _empty_meta(fmt: str, sample_name: str) -> dict:
    return {
        "format":         fmt,
        "sample_name":    sample_name,
        "wavelength_Ka1": None,
        "wavelength_Ka2": None,
        "date":           None,
        "scan_mode":      None,
        "anode_material": None,
        "ranges":         [],
    }
