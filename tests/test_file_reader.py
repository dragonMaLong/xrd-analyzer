import struct

import numpy as np
import pytest

from xrd_analyzer.io.file_reader import load_file


def _put_text(buffer: bytearray, offset: int, length: int, value: str) -> None:
    encoded = value.encode("latin-1")[:length]
    buffer[offset:offset + length] = encoded.ljust(length, b"\x00")


def _write_v1(path, *, sample_name: str = "Internal V1 Sample") -> None:
    counts = (11.0, 22.0, 33.0)
    raw = bytearray(156 + len(counts) * 4)
    raw[:4] = b"RAW "
    struct.pack_into("<I", raw, 4, len(counts))
    struct.pack_into("<f", raw, 8, 2.5)
    struct.pack_into("<f", raw, 12, 0.1)
    struct.pack_into("<I", raw, 16, 0)
    struct.pack_into("<f", raw, 24, 20.0)
    struct.pack_into("<f", raw, 28, 10.0)
    _put_text(raw, 40, 32, sample_name)
    struct.pack_into("<f", raw, 72, 1.5406)
    struct.pack_into("<f", raw, 76, 1.5444)
    struct.pack_into("<I", raw, 152, 0)
    struct.pack_into(f"<{len(counts)}f", raw, 156, *counts)
    path.write_bytes(raw)


def _v1_range(start, step, counts, *, following, magic=True, sample_name=""):
    prefix = 4 if magic else 0
    raw = bytearray(prefix + 152 + len(counts) * 4)
    if magic:
        raw[:4] = b"RAW "
    struct.pack_into("<I", raw, prefix, len(counts))
    struct.pack_into("<ffI", raw, prefix + 4, 1.0, step, 0)
    struct.pack_into("<f", raw, prefix + 20, start)
    _put_text(raw, prefix + 36, 32, sample_name)
    struct.pack_into("<ff", raw, prefix + 68, 1.5406, 1.5444)
    struct.pack_into("<I", raw, prefix + 148, int(following))
    struct.pack_into(
        f"<{len(counts)}f", raw, prefix + 152, *counts
    )
    return bytes(raw)


def _v3_range(start, step, counts, *, supplemental=b"", count_time=1.0):
    header = bytearray(304)
    struct.pack_into("<II", header, 0, 304, len(counts))
    struct.pack_into("<dd", header, 8, start / 2.0, start)
    struct.pack_into("<d", header, 176, step)
    struct.pack_into("<f", header, 192, count_time)
    struct.pack_into("<II", header, 224, 40, 40)
    struct.pack_into("<d", header, 240, 1.5406)
    struct.pack_into("<I", header, 256, len(supplemental))
    return bytes(header) + supplemental + struct.pack(f"<{len(counts)}f", *counts)


def _write_v3(path, *, sample_name="Internal V3 Sample", operator="operator"):
    ranges = [
        _v3_range(10.0, 0.1, (1.0, 2.0, 3.0), supplemental=b"X" * 40),
        _v3_range(30.0, 0.2, (4.0, 5.0), count_time=2.0),
    ]
    header = bytearray(712)
    header[:8] = b"RAW1.01\x00"
    struct.pack_into("<II", header, 8, 1, len(ranges))
    _put_text(header, 16, 10, "09/14/26")
    _put_text(header, 26, 10, "21:30:00")
    _put_text(header, 36, 72, operator)
    _put_text(header, 108, 218, "laboratory site")
    _put_text(header, 326, 60, sample_name)
    _put_text(header, 386, 160, "measurement comment")
    _put_text(header, 608, 4, "Cu")
    struct.pack_into("<d", header, 624, 1.5406)
    struct.pack_into("<d", header, 632, 1.5444)
    struct.pack_into("<f", header, 664, 12.5)
    path.write_bytes(bytes(header) + b"".join(ranges))


def _v4_segment(segment_type: int, payload: bytes) -> bytes:
    return struct.pack("<II", segment_type, 8 + len(payload)) + payload


def _v4_var_info(tag: str, value: str) -> bytes:
    payload = bytearray(28 + len(value.encode("latin-1")) + 1)
    _put_text(payload, 4, 24, tag)
    value_bytes = value.encode("latin-1") + b"\x00"
    payload[28:28 + len(value_bytes)] = value_bytes
    return _v4_segment(10, bytes(payload))


def _v4_source() -> bytes:
    payload = bytearray(112)
    struct.pack_into("<d", payload, 64, 1.5418)
    struct.pack_into("<d", payload, 72, 1.5406)
    struct.pack_into("<d", payload, 80, 1.5444)
    struct.pack_into("<d", payload, 88, 1.3922)
    struct.pack_into("<d", payload, 96, 0.5)
    _put_text(payload, 108, 4, "Cu")
    return _v4_segment(30, bytes(payload))


def _v4_axis(name: str, start: float) -> bytes:
    payload = bytearray(56)
    _put_text(payload, 4, 24, name)
    struct.pack_into("<d", payload, 48, start)
    return _v4_segment(50, bytes(payload))


def _v4_range(range_type, start, step, counts, *, datum_size=4):
    extra = _v4_axis("2Theta", start)
    header = bytearray(160)
    struct.pack_into("<I", header, 0, range_type)
    _put_text(header, 32, 24, "Locked Coupled")
    struct.pack_into("<dd", header, 72, start, step)
    struct.pack_into("<I", header, 88, len(counts))
    struct.pack_into("<f", header, 92, 0.5)
    struct.pack_into("<ff", header, 100, 40.0, 40.0)
    struct.pack_into("<d", header, 112, 1.5406)
    struct.pack_into("<II", header, 136, datum_size, len(extra))

    records = bytearray(datum_size * len(counts))
    for index, count in enumerate(counts):
        struct.pack_into("<f", records, index * datum_size, count)
        if datum_size >= 8:
            struct.pack_into("<I", records, index * datum_size + 4, index + 100)
    return bytes(header) + extra + bytes(records)


def _write_v4(path, *, include_sample=True):
    header = bytearray(61)
    header[:8] = b"RAW4.00\x00"
    _put_text(header, 12, 12, "09/14/2026")
    _put_text(header, 24, 10, "21:30:00")
    segments = [_v4_var_info("Operator", "not a sample")]
    if include_sample:
        segments.append(_v4_var_info("SampleID", "Internal V4 Sample"))
    else:
        segments.append(_v4_var_info("SampleComment", "also not a sample"))
    segments.append(_v4_source())
    ranges = [
        _v4_range(0, 20.0, 0.1, (7.0, 8.0)),
        _v4_range(160, 40.0, 0.2, (9.0, 10.0, 11.0), datum_size=8),
    ]
    path.write_bytes(bytes(header) + b"".join(segments + ranges))


def test_bruker_raw_v1_reads_sample_name_at_documented_offset(tmp_path):
    path = tmp_path / "disk-name.raw"
    _write_v1(path)

    x, y, name, metadata = load_file(path)

    assert name == "Internal V1 Sample"
    assert metadata["sample_name"] == "Internal V1 Sample"
    np.testing.assert_allclose(x, [20.0, 20.1, 20.2], rtol=0, atol=1e-6)
    np.testing.assert_allclose(y, [11.0, 22.0, 33.0])
    assert metadata["ranges"][0]["count_time"] == 2.5


def test_bruker_raw_v1_leaves_name_empty_when_sample_field_is_empty(tmp_path):
    path = tmp_path / "fallback-name.raw"
    _write_v1(path, sample_name="")

    _, _, name, metadata = load_file(path)

    assert name == ""
    assert metadata["sample_name"] == ""
    assert "sample_name_source" not in metadata


def test_bruker_raw_v1_reads_ranges_with_and_without_repeated_magic(tmp_path):
    path = tmp_path / "multi-range.raw"
    path.write_bytes(
        _v1_range(10.0, 0.1, (1.0, 2.0), following=True)
        + _v1_range(
            30.0,
            0.2,
            (3.0, 4.0),
            following=False,
            magic=False,
            sample_name="S2",
        )
    )

    x, y, name, metadata = load_file(path)

    assert name == "S2"
    assert len(metadata["ranges"]) == 2
    np.testing.assert_allclose(x, [10.0, 10.1, 30.0, 30.2])
    np.testing.assert_allclose(y, [1.0, 2.0, 3.0, 4.0])


def test_bruker_raw_v1_does_not_display_non_printable_sample_field(tmp_path):
    path = tmp_path / "safe-fallback.raw"
    _write_v1(path, sample_name="bad\x01name")

    _, _, name, metadata = load_file(path)

    assert name == ""
    assert metadata["sample_name"] == ""


def test_bruker_raw_v3_uses_standard_header_and_all_declared_ranges(tmp_path):
    path = tmp_path / "disk-name.raw"
    _write_v3(path)

    x, y, name, metadata = load_file(path)

    assert name == "Internal V3 Sample"
    assert metadata["sample_name"] == "Internal V3 Sample"
    assert metadata["operator"] == "operator"
    assert metadata["file_status"] == "done"
    assert len(metadata["ranges"]) == 2
    assert metadata["ranges"][0]["supplemental_header_size"] == 40
    assert metadata["ranges"][0]["count_time"] == 1.0
    np.testing.assert_allclose(x, [10.0, 10.1, 10.2, 30.0, 30.2])
    np.testing.assert_allclose(y, [1.0, 2.0, 3.0, 4.0, 5.0])


def test_bruker_raw_v3_does_not_treat_user_or_site_as_sample_name(tmp_path):
    path = tmp_path / "fallback-v3.raw"
    _write_v3(path, sample_name="", operator="printable but not a sample")

    _, _, name, metadata = load_file(path)

    assert name == ""
    assert metadata["sample_name"] == ""
    assert "sample_name_source" not in metadata


def test_bruker_raw_v4_walks_segments_and_uses_explicit_sample_tag(tmp_path):
    path = tmp_path / "disk-name.raw"
    _write_v4(path)

    x, y, name, metadata = load_file(path)

    assert name == "Internal V4 Sample"
    assert metadata["sample_name"] == "Internal V4 Sample"
    assert metadata["var_info"]["Operator"] == "not a sample"
    assert metadata["anode_material"] == "Cu"
    assert len(metadata["ranges"]) == 2
    assert metadata["ranges"][1]["datum_size"] == 8
    np.testing.assert_allclose(x, [20.0, 20.1, 40.0, 40.2, 40.4])
    np.testing.assert_allclose(y, [7.0, 8.0, 9.0, 10.0, 11.0])


def test_bruker_raw_v4_does_not_guess_name_from_unrelated_var_info(tmp_path):
    path = tmp_path / "fallback-v4.raw"
    _write_v4(path, include_sample=False)

    _, _, name, metadata = load_file(path)

    assert name == ""
    assert metadata["sample_name"] == ""
    assert "sample_name_source" not in metadata


def _build_rigaku_binary(path, speed, start, end, step, counts):
    """构造最小的 Rigaku 二进制 (FI) 文件：文件头 3158 字节 + float32 强度。"""
    import struct as _struct

    header = bytearray(3158)
    header[0:4] = b"FI\x00\x00"
    header[1132:1142] = b"DteX250(H)"
    header[2206:2212] = b"1/2deg"
    _struct.pack_into("<4f", header, 2958, speed, start, end, step)
    _struct.pack_into("<I", header, 3154, len(counts))
    path.write_bytes(bytes(header) + _struct.pack(f"<{len(counts)}f", *counts))


def test_rigaku_binary_start_angle_is_not_derived_from_scan_speed(tmp_path):
    """20°/min、10° 起扫的文件曾被读成 41°–121°（把扫描速度当成起始角）。"""
    counts = [float(100 + (i % 37)) for i in range(4001)]
    counts[1500] = 9999.0  # 峰位 40°，满足旧兜底路径的 ≥25° 校验
    raw_path = tmp_path / "POT55-S1.raw"
    _build_rigaku_binary(raw_path, speed=20.0, start=10.0, end=90.0, step=0.02, counts=counts)

    x, y, _, meta = load_file(str(raw_path))

    assert meta["format"] == "Rigaku_Ultima"
    assert len(x) == len(y) == 4001
    assert x[0] == pytest.approx(10.0)
    assert x[-1] == pytest.approx(90.0)
    assert x[1500] == pytest.approx(40.0)
    assert list(y[:3]) == counts[:3]
    assert meta["scan_speed"] == pytest.approx(20.0)
    assert meta["psd_frame"] is False
