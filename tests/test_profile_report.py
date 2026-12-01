import gzip
import json

import pytest

from fullnet.profile_report import generate_report


def _write_trace(path, events, *, sample=False, array=False):
    if array:
        payload = events
    else:
        payload = {"source_timeline": "original.json", "is_sample": sample, "traceEvents": events}
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _device_events(*, sample=False):
    return [
        {"name": "process_name", "ph": "M", "pid": 7, "args": {"name": "Ascend Hardware"}},
        {"name": "thread_name", "ph": "M", "pid": 7, "tid": 3, "args": {"name": "AI Core 0"}},
        {
            "name": "compute <unsafe>",
            "ph": "X",
            "cat": "kernel",
            "pid": 7,
            "tid": 3,
            "ts": "1795412376.000001",
            "dur": "0.000002",
            "args": {"Task Type": "AI_CORE", "Device_id": 3},
        },
        {
            "name": "HCCL <unsafe>",
            "ph": "X",
            "cat": "hccl",
            "pid": 7,
            "tid": 3,
            "ts": "1795412376.125001",
            "dur": "0.500000",
            "args": {"Task Type": "HCCL", "Device_id": 3},
        },
        {
            "name": "host event",
            "ph": "X",
            "cat": "cpu_op",
            "pid": 8,
            "tid": 9,
            "ts": "1795412377.000001",
            "dur": "2.25",
            "args": {},
        },
    ]


def _embedded_events(html):
    marker = '<script type="application/json" id="trace-data">'
    payload = html.split(marker, 1)[1].split("</script>", 1)[0]
    return json.loads(payload)


def test_generate_report_preserves_source_and_uses_common_decimal_zero(tmp_path):
    source = _write_trace(tmp_path / "trace.json", _device_events())
    before = source.read_bytes()
    output = tmp_path / "report.html"

    result = generate_report(source, output)

    assert result["status"] == "PASS"
    assert result["source_unchanged"] is True
    assert result["source"]["source_timeline"] == "original.json"
    assert source.read_bytes() == before
    assert result["source_zero_us_text"] == "1795412376.000001"
    assert result["coverage"]["trace_relative_end_us"] == pytest.approx(3.25)
    embedded = _embedded_events(output.read_text(encoding="utf-8"))
    assert embedded["events"][0]["relative_start_us"] == 0.0
    assert embedded["events"][1]["relative_start_us"] == pytest.approx(0.125)
    assert embedded["events"][0]["duration_us"] == pytest.approx(0.000002)
    assert embedded["coverage"]["scope_label"] == "full_capture"


def test_sample_scope_is_not_reported_as_full_capture(tmp_path):
    source = _write_trace(tmp_path / "sample.json", _device_events(), sample=True)
    result = generate_report(source, tmp_path / "sample.html", max_events=1000)

    assert result["scope_label"] == "sample"
    assert result["coverage"]["full_capture"] is False
    assert result["coverage"]["complete"] is False
    assert "sample; not a full capture" in (tmp_path / "sample.html").read_text(encoding="utf-8")


def test_html_escapes_event_names_and_has_no_external_cdn(tmp_path):
    source = _write_trace(tmp_path / "unsafe.json", _device_events())
    output = tmp_path / "unsafe.html"
    generate_report(source, output)
    document = output.read_text(encoding="utf-8")

    assert "<unsafe>" not in document
    assert "<script src=" not in document
    assert "https://cdn." not in document and "https://unpkg.com" not in document
    assert "\\u003cunsafe\\u003e" in document


def test_truncation_is_explicit_and_deterministic(tmp_path):
    events = _device_events() + [
        {
            "name": "later",
            "ph": "X",
            "cat": "kernel",
            "pid": 7,
            "ts": "1795412379",
            "dur": "1",
            "args": {"Task Type": "AI_CORE", "Device_id": 3},
        }
    ]
    source = _write_trace(tmp_path / "bounded.json", events)
    result = generate_report(source, tmp_path / "bounded.html", max_events=2)

    assert result["selected_events"] == 4
    assert result["rendered_events"] == 2
    assert result["omitted_events"] == 2
    assert result["truncated"] is True
    assert result["coverage"]["truncation_reason"] == "max_events"


def test_malformed_trace_fails_before_writing_output(tmp_path):
    source = tmp_path / "broken.json"
    source.write_text('{"traceEvents":[{"ph":"X","ts":1,"dur":1}', encoding="utf-8")
    output = tmp_path / "broken.html"

    with pytest.raises(ValueError):
        generate_report(source, output)
    assert not output.exists()


def test_cpu_only_trace_with_device_claim_is_rejected(tmp_path):
    source = _write_trace(
        tmp_path / "cpu-only.json",
        [
            {"name": "process_name", "ph": "M", "pid": 1, "args": {"name": "NPU Device 3"}},
            {
                "name": "cpu submit",
                "ph": "X",
                "cat": "cpu_op",
                "pid": 1,
                "ts": "10",
                "dur": "2",
                "args": {"Task Type": "AI_CORE", "Device_id": 3},
            },
        ],
    )
    output = tmp_path / "cpu-only.html"

    with pytest.raises(ValueError, match="CPU-only trace rejected"):
        generate_report(source, output)
    assert not output.exists()


def test_gzip_and_top_level_array_are_supported(tmp_path):
    events = _device_events()
    array_source = _write_trace(tmp_path / "array.json", events, array=True)
    gzip_source = tmp_path / "trace.json.gz"
    with gzip.open(gzip_source, "wt", encoding="utf-8") as handle:
        json.dump({"traceEvents": events}, handle)

    assert generate_report(array_source, tmp_path / "array.html")["rendered_events"] == 3
    assert generate_report(gzip_source, tmp_path / "gzip.html")["source"]["compressed"] is True


def test_output_must_be_new_and_distinct_from_source(tmp_path):
    source = _write_trace(tmp_path / "trace.json", _device_events())
    with pytest.raises(ValueError, match="must not be the source"):
        generate_report(source, source)
    existing = tmp_path / "existing.html"
    existing.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        generate_report(source, existing)
