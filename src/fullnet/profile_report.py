"""Create a bounded, offline viewer for an official profiler timeline.

The viewer is deliberately a report generator, not a profiler parser.  JSON
syntax and root-array/object validation stay in :mod:`fullnet.profile_trace` so
large trace files are consumed incrementally and malformed input is rejected
before an output artifact is created.
"""
from __future__ import annotations

from collections import Counter
from decimal import Decimal, InvalidOperation
import gzip
import html
import json
import math
from pathlib import Path
import re
from typing import Any

from .profile_trace import iter_trace_events


DEFAULT_MAX_EVENTS = 100_000
TIME_UNIT = "us"
_SCOPE_PREFIX_BYTES = 1 << 20

_HOST_CATEGORIES = {
    "cpuop",
    "cpu",
    "host",
    "runtime",
    "queue",
    "pythonfunction",
    "python",
    "userannotation",
    "annotation",
}
_DEVICE_CATEGORIES = {
    "kernel",
    "aicore",
    "aivector",
    "aic",
    "aiv",
    "hccl",
    "communication",
    "comm",
    "memcpy",
    "device",
    "hardware",
}
_COMPUTE_TASKS = {
    "aicore",
    "aivector",
    "aivectorcore",
    "aic",
    "aiv",
    "mixaic",
    "mixaiv",
    "kernelmixaic",
    "kernelmixai",
    "kernelaic",
    "kernelaivec",
}
_COMMUNICATION_WORDS = (
    "hccl",
    "communication",
    "collective",
    "allreduce",
    "allgather",
    "alltoall",
    "reducescatter",
    "memcpy",
    "memcopy",
    "rdma",
    "send",
    "recv",
)
_DEVICE_WORDS = ("npu", "ascend", "gpu", "hardware", "device")


def _normalized(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _short_text(value: Any, limit: int = 240) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError):
            text = str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _decimal_number(value: Any) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None
    return number if number.is_finite() else None


def _decimal_text(value: Decimal | None) -> str | None:
    if value is None:
        return None
    return format(value, "f")


def _safe_json_value(value: Any) -> Any:
    """Keep detail fields JSON-safe without retaining an unbounded event."""
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    return _short_text(value)


def _identity(value: Any) -> str:
    if value is None:
        return ""
    return _short_text(value, 100)


def _args(event: dict[str, Any]) -> dict[str, Any]:
    value = event.get("args")
    return value if isinstance(value, dict) else {}


def _field_map(args: dict[str, Any]) -> dict[str, Any]:
    return {_normalized(key): value for key, value in args.items()}


def _first_field(fields: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in fields:
            return fields[name]
    return None


def _has_explicit_device(fields: dict[str, Any], event: dict[str, Any]) -> bool:
    for key in ("deviceid", "device", "device_id", "deviceidx", "deviceindex"):
        value = fields.get(key)
        if value not in (None, ""):
            return True
    for key in ("deviceid", "device", "device_id"):
        if event.get(key) not in (None, ""):
            return True
    return False


def _has_word(text: str, words: tuple[str, ...]) -> bool:
    return any(word in text for word in words)


def _is_host_category(category: str) -> bool:
    return category in _HOST_CATEGORIES or category.startswith("cpu") or category.startswith("host")


def _is_communication(summary: dict[str, Any]) -> bool:
    category = _normalized(summary.get("category", ""))
    task = _normalized(summary.get("task_type", ""))
    name = _normalized(summary.get("name", ""))
    return (
        category in {"hccl", "communication", "comm", "memcpy"}
        or _has_word(task, _COMMUNICATION_WORDS)
        or _has_word(name, _COMMUNICATION_WORDS)
    )


def _is_compute(summary: dict[str, Any]) -> bool:
    category = _normalized(summary.get("category", ""))
    task = _normalized(summary.get("task_type", ""))
    name = _normalized(summary.get("name", ""))
    return (
        task in _COMPUTE_TASKS
        or category in {"kernel", "aicore", "aivector", "aic", "aiv"}
        or task.startswith("kernel")
        or "kernel" in name
        or "compute" in name
    )


def _summary(event: dict[str, Any], source_index: int) -> dict[str, Any]:
    args = _args(event)
    fields = _field_map(args)
    timestamp = _decimal_number(event.get("ts"))
    duration = _decimal_number(event.get("dur"))
    raw_name = event.get("name", "")
    raw_category = event.get("cat", "")
    task = _first_field(fields, "tasktype", "task", "taskname")
    device = _first_field(fields, "deviceid", "device", "device_id", "deviceidx", "deviceindex")
    relevant_args: dict[str, Any] = {}
    for key, value in args.items():
        normalized = _normalized(key)
        if (
            normalized in {"tasktype", "task", "taskname", "deviceid", "device", "device_id", "stream", "channel"}
            or "device" in normalized
            or "task" in normalized
        ):
            relevant_args[str(key)] = _safe_json_value(value)
    return {
        "source_index": source_index,
        "name": raw_name if isinstance(raw_name, str) else _short_text(raw_name),
        "phase": event.get("ph", "") if isinstance(event.get("ph", ""), str) else _short_text(event.get("ph", "")),
        "category": raw_category if isinstance(raw_category, str) else _short_text(raw_category),
        "pid": _identity(event.get("pid")),
        "tid": _identity(event.get("tid")),
        "original_ts_us": float(timestamp) if timestamp is not None else None,
        "duration_us": float(duration) if duration is not None else None,
        "original_ts_us_text": _decimal_text(timestamp),
        "duration_us_text": _decimal_text(duration),
        "_timestamp_decimal": timestamp,
        "_duration_decimal": duration,
        "task_type": _short_text(task, 120),
        "device": _short_text(device, 80),
        "explicit_device": _has_explicit_device(fields, event),
        "args": relevant_args,
    }


def _metadata_text(value: Any) -> str:
    return _short_text(value, 180)


def _update_metadata(
    event: dict[str, Any],
    process_names: dict[str, str],
    thread_names: dict[tuple[str, str], str],
    device_pids: set[str],
) -> None:
    if event.get("ph") != "M":
        return
    pid = _identity(event.get("pid"))
    tid = _identity(event.get("tid"))
    args = _args(event)
    name = event.get("name", "")
    name_text = _metadata_text(name)
    if name == "thread_name":
        thread_name = args.get("name", args)
        thread_names[(pid, tid)] = _metadata_text(thread_name)
    elif name in {"process_name", "process_labels"} or "process" in _normalized(name):
        process_name = args.get("name", args.get("label", args))
        process_names[pid] = _metadata_text(process_name)
    if _has_word(_normalized(name_text + " " + _metadata_text(args)), _DEVICE_WORDS):
        if pid:
            device_pids.add(pid)


def _static_device_candidate(summary: dict[str, Any]) -> bool:
    category = _normalized(summary.get("category", ""))
    task = _normalized(summary.get("task_type", ""))
    if _is_host_category(category):
        return False
    return bool(
        summary.get("explicit_device")
        or category in _DEVICE_CATEGORIES
        or task in _COMPUTE_TASKS
        or task.startswith("kernel")
        or _is_communication(summary)
    )


def _kernel_like(summary: dict[str, Any]) -> bool:
    category = _normalized(summary.get("category", ""))
    return category in _DEVICE_CATEGORIES or category.startswith("kernel")


def _classify(
    summary: dict[str, Any],
    process_names: dict[str, str],
    thread_names: dict[tuple[str, str], str],
) -> tuple[str, str, str, bool]:
    pid = summary["pid"]
    tid = summary["tid"]
    process_name = process_names.get(pid, "")
    thread_name = thread_names.get((pid, tid), "")
    category = _normalized(summary.get("category", ""))
    context = _normalized(" ".join((process_name, thread_name, summary.get("category", ""))))
    host = _is_host_category(category) or _has_word(context, ("cpu", "host", "python", "runtime", "queue"))
    device_context = _has_word(context, _DEVICE_WORDS)
    if host:
        lane_class = "Host"
    elif _is_communication(summary):
        lane_class = "Communication"
    elif _is_compute(summary) or device_context:
        lane_class = "Compute"
    else:
        lane_class = "Host"
    device_event = not host and (
        summary.get("explicit_device")
        or device_context
        or category in _DEVICE_CATEGORIES
        or _is_compute(summary)
        or _is_communication(summary)
    )
    process_label = process_name or ("pid " + pid if pid else "unknown process")
    lane_label = process_label
    if thread_name:
        lane_label += " / " + thread_name
    lane_key = "|".join((lane_class, pid, tid, process_label, thread_name))
    return lane_class, lane_key, lane_label, bool(device_event)


def _scope_metadata(path: Path) -> dict[str, Any]:
    """Read only a bounded prefix to identify sampled official exports."""
    try:
        opener = gzip.open if path.name.endswith(".gz") else open
        with opener(path, "rb") as handle:
            prefix = handle.read(_SCOPE_PREFIX_BYTES)
        text = prefix.decode("utf-8", errors="replace")
    except (OSError, EOFError):
        text = ""
    source_match = re.search(r'"source_timeline"\s*:\s*"((?:\\.|[^"\\])*)"', text)
    source_timeline = None
    if source_match:
        try:
            source_timeline = json.loads('"' + source_match.group(1) + '"')
        except json.JSONDecodeError:
            source_timeline = source_match.group(1)
    if re.search(r'"is_sample"\s*:\s*true\b', text, re.IGNORECASE):
        return {"scope_label": "sample", "scope_source": "root.is_sample", "source_timeline": source_timeline}
    if re.search(r'"is_sample"\s*:\s*false\b', text, re.IGNORECASE):
        return {"scope_label": "full_capture", "scope_source": "root.is_sample", "source_timeline": source_timeline}
    if ".sample." in path.name.lower() or path.name.lower().endswith("_sample.json"):
        return {"scope_label": "sample", "scope_source": "filename", "source_timeline": source_timeline}
    return {"scope_label": "unknown", "scope_source": "not_found_in_bounded_prefix", "source_timeline": source_timeline}


def _source_metadata(path: Path) -> dict[str, Any]:
    stat = path.stat()
    try:
        file_uri = path.as_uri()
    except ValueError:
        file_uri = None
    return {
        "path": str(path),
        "name": path.name,
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "compressed": path.name.endswith(".gz"),
        "file_uri": file_uri,
        **_scope_metadata(path),
    }


def _same_source_metadata(before: dict[str, Any], after: dict[str, Any]) -> bool:
    return all(before.get(key) == after.get(key) for key in ("size_bytes", "mtime_ns"))


def _html_number(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return html.escape(str(value))


def _coverage_html(summary: dict[str, Any]) -> str:
    rows = (
        ("Events parsed", summary["parsed_events"]),
        ("Timed X events", summary["timed_events"]),
        ("Selected by time window", summary["selected_events"]),
        ("Rendered events", summary["rendered_events"]),
        ("Omitted by bound", summary["omitted_events"]),
        ("Original trace zero", f"{_html_number(summary['source_zero_us'])} µs"),
        ("Original trace end", f"{_html_number(summary['source_end_us'])} µs"),
        ("Time unit", "microseconds (µs)"),
        ("Source scope", summary["scope_label"]),
    )
    return "".join(
        "<tr><th scope=\"row\">" + html.escape(str(label)) + "</th><td>" + html.escape(str(value)) + "</td></tr>"
        for label, value in rows
    )


_HTML_PREFIX = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Offline profile timeline</title>
<style>
:root { color-scheme: light dark; font-family: system-ui, sans-serif; }
body { margin: 0; padding: 1rem; background: Canvas; color: CanvasText; }
h1 { margin: 0 0 .35rem; font-size: 1.35rem; }
p { margin: .35rem 0; }
.muted { opacity: .78; }
.source { overflow-wrap: anywhere; }
.controls { display: flex; flex-wrap: wrap; gap: .75rem; align-items: center; margin: .8rem 0; }
.controls button, .controls input { font: inherit; }
.panel { border: 1px solid color-mix(in srgb, CanvasText 28%, transparent); border-radius: .4rem; padding: .65rem; margin: .75rem 0; }
.timeline-wrap { overflow: auto; border: 1px solid color-mix(in srgb, CanvasText 35%, transparent); border-radius: .4rem; min-height: 180px; }
#timeline { display: block; min-width: 900px; user-select: none; touch-action: none; }
.hint { font-size: .9rem; }
table { border-collapse: collapse; font-size: .9rem; }
th, td { text-align: left; padding: .2rem .7rem .2rem 0; vertical-align: top; }
th { font-weight: 650; }
#selection { white-space: pre-wrap; overflow-wrap: anywhere; min-height: 3.5rem; }
</style>
</head>
<body>
<h1>Offline profile timeline</h1>
"""

_HTML_SUFFIX = r"""
<div class="panel hint">Wheel: zoom around the pointer. Right mouse drag: pan. Left click an event: show its original timestamp and duration. The timeline uses one common zero from this trace only; it does not align or re-zero lanes.</div>
<div class="timeline-wrap"><svg id="timeline" role="img" aria-label="Profile event timeline"></svg></div>
<div class="panel"><strong>Selection</strong><pre id="selection">Click an event to inspect it.</pre></div>
<script>
(function () {
  "use strict";
  const DATA = JSON.parse(document.getElementById("trace-data").textContent);
  const svg = document.getElementById("timeline");
  const selection = document.getElementById("selection");
  const chooser = document.getElementById("local-trace-file");
  const chooserStatus = document.getElementById("chooser-status");
  const palette = { Compute: "#4c78a8", Communication: "#f58518", Host: "#8c8c8c" };
  const labelWidth = 270;
  const width = 1500;
  const laneHeight = 32;
  const topHeight = 28;
  const events = DATA.events;
  const lanes = DATA.lanes;
  const allStart = Number(DATA.coverage.rendered_relative_start_us ?? DATA.coverage.trace_relative_start_us ?? 0);
  const allEnd = Number(DATA.coverage.rendered_relative_end_us ?? DATA.coverage.trace_relative_end_us ?? 1);
  const rangeStart = Math.min(allStart, allEnd);
  const rangeEnd = Math.max(allEnd, rangeStart + 1);
  let viewStart = rangeStart;
  let viewEnd = rangeEnd;
  let pan = null;

  function make(tag, attrs) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.keys(attrs || {}).forEach((key) => node.setAttribute(key, String(attrs[key])));
    return node;
  }
  function formatUs(value) {
    return Number(value).toFixed(2) + " µs";
  }
  function clampView(start, end) {
    const span = Math.max(end - start, 0.000001);
    const fullSpan = rangeEnd - rangeStart;
    if (span >= fullSpan) return [rangeStart, rangeEnd];
    let nextStart = start;
    let nextEnd = end;
    if (nextStart < rangeStart) { nextEnd += rangeStart - nextStart; nextStart = rangeStart; }
    if (nextEnd > rangeEnd) { nextStart -= nextEnd - rangeEnd; nextEnd = rangeEnd; }
    return [Math.max(rangeStart, nextStart), Math.min(rangeEnd, nextEnd)];
  }
  function timeAt(clientX) {
    const rect = svg.getBoundingClientRect();
    const x = (clientX - rect.left) / rect.width * width;
    return viewStart + (x - labelWidth) / (width - labelWidth) * (viewEnd - viewStart);
  }
  function showEvent(event) {
    selection.textContent = [
      "name: " + event.name,
      "class: " + event.class + " | lane: " + event.lane_label,
      "original timestamp: " + Number(event.original_ts_us).toFixed(2) + " µs",
      "relative start: " + Number(event.relative_start_us).toFixed(2) + " µs",
      "duration: " + Number(event.duration_us).toFixed(2) + " µs",
      "category: " + event.category + " | pid: " + event.pid + " | tid: " + event.tid,
      event.task_type ? "task type: " + event.task_type : ""
    ].filter(Boolean).join("\n");
  }
  function render() {
    const height = topHeight + Math.max(lanes.length, 1) * laneHeight + 10;
    svg.setAttribute("viewBox", "0 0 " + width + " " + height);
    svg.setAttribute("height", String(height));
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    const scale = (width - labelWidth) / Math.max(viewEnd - viewStart, 0.000001);
    const axis = make("line", { x1: labelWidth, x2: width, y1: topHeight - 7, y2: topHeight - 7, stroke: "currentColor", "stroke-opacity": .45 });
    svg.appendChild(axis);
    const axisLabel = make("text", { x: labelWidth, y: 15, fill: "currentColor", "font-size": 12 });
    axisLabel.textContent = formatUs(viewStart) + " to " + formatUs(viewEnd) + " relative";
    svg.appendChild(axisLabel);
    lanes.forEach((lane, laneIndex) => {
      const y = topHeight + laneIndex * laneHeight;
      svg.appendChild(make("rect", { x: 0, y, width, height: laneHeight, fill: laneIndex % 2 ? "#8882" : "#8881" }));
      const label = make("text", { x: 6, y: y + 20, fill: "currentColor", "font-size": 12 });
      label.textContent = lane.class + " · " + lane.label;
      svg.appendChild(label);
    });
    events.forEach((event, eventIndex) => {
      if (event.lane < 0) return;
      const x = labelWidth + (event.relative_start_us - viewStart) * scale;
      const rawWidth = event.duration_us * scale;
      const eventWidth = Math.max(1, rawWidth);
      if (x + eventWidth < labelWidth || x > width) return;
      const y = topHeight + event.lane * laneHeight + 6;
      const rect = make("rect", { x: Math.max(labelWidth, x), y, width: eventWidth, height: laneHeight - 12, rx: 2, fill: palette[event.class] || "#666" });
      rect.dataset.eventIndex = String(eventIndex);
      rect.setAttribute("tabindex", "0");
      rect.setAttribute("aria-label", event.name + ", duration " + Number(event.duration_us).toFixed(2) + " microseconds");
      const title = document.createElementNS("http://www.w3.org/2000/svg", "title");
      title.textContent = event.name + " · " + Number(event.duration_us).toFixed(2) + " µs";
      rect.appendChild(title);
      svg.appendChild(rect);
    });
  }
  svg.addEventListener("wheel", function (event) {
    event.preventDefault();
    const anchor = timeAt(event.clientX);
    const factor = event.deltaY < 0 ? 0.8 : 1.25;
    const nextStart = anchor - (anchor - viewStart) * factor;
    const nextEnd = anchor + (viewEnd - anchor) * factor;
    [viewStart, viewEnd] = clampView(nextStart, nextEnd);
    render();
  }, { passive: false });
  svg.addEventListener("contextmenu", function (event) { event.preventDefault(); });
  svg.addEventListener("pointerdown", function (event) {
    if (event.button === 2) {
      pan = { x: event.clientX, start: viewStart, end: viewEnd };
      svg.setPointerCapture(event.pointerId);
      event.preventDefault();
    }
  });
  svg.addEventListener("pointermove", function (event) {
    if (!pan) return;
    const rect = svg.getBoundingClientRect();
    const delta = (event.clientX - pan.x) / rect.width * width / (width - labelWidth) * (pan.end - pan.start);
    [viewStart, viewEnd] = clampView(pan.start - delta, pan.end - delta);
    render();
  });
  svg.addEventListener("pointerup", function (event) {
    if (pan) { pan = null; if (svg.hasPointerCapture(event.pointerId)) svg.releasePointerCapture(event.pointerId); }
  });
  svg.addEventListener("pointercancel", function () { pan = null; });
  svg.addEventListener("click", function (event) {
    const target = event.target.closest ? event.target.closest("rect[data-event-index]") : null;
    if (target) showEvent(events[Number(target.dataset.eventIndex)]);
  });
  svg.addEventListener("keydown", function (event) {
    if (event.key === "Enter" && event.target.dataset && event.target.dataset.eventIndex) showEvent(events[Number(event.target.dataset.eventIndex)]);
  });
  if (chooser) chooser.addEventListener("change", function () {
    chooserStatus.textContent = chooser.files && chooser.files.length ? "Selected local file: " + chooser.files[0].name : "";
  });
  render();
}());
</script>
</body>
</html>
"""


def _build_html(report: dict[str, Any], events: list[dict[str, Any]], lanes: list[dict[str, Any]]) -> str:
    source = report["source"]
    source_path = html.escape(source["path"])
    uri = source.get("file_uri")
    link = ""
    if uri:
        escaped_uri = html.escape(uri, quote=True)
        link = (
            f'<a href="{escaped_uri}" download>Open/download full original trace</a>'
            " (the raw source remains outside this bounded HTML artifact)"
        )
    else:
        link = "The source path has no local file URI; keep the original file alongside this report."
    class_counts = report["rendered_class_counts"]
    summary = (
        "<div class=\"panel source\"><strong>Original trace:</strong> "
        + source_path
        + "<br><strong>Scope:</strong> "
        + html.escape(report["scope_label"])
        + (" (sample; not a full capture)" if report["scope_label"] == "sample" else "")
        + ("<br><strong>Original full timeline:</strong> " + html.escape(source["source_timeline"]) if source.get("source_timeline") else "")
        + "<br>"
        + link
        + "<br><label for=\"local-trace-file\">Choose a local original trace (optional):</label> "
        + '<input id="local-trace-file" type="file"> <span id="chooser-status" class="muted"></span></div>'
        + "<div class=\"panel\"><table>"
        + _coverage_html(report)
        + "<tr><th scope=\"row\">Classes rendered</th><td>"
        + html.escape(", ".join(f"{key}={value}" for key, value in class_counts.items()))
        + "</td></tr>"
        + "<tr><th scope=\"row\">Device evidence</th><td>"
        + html.escape("present" if report["device_evidence"]["present"] else "not claimed/present")
        + "</td></tr></table></div>"
    )
    data = {
        "source": {
            "path": source["path"],
            "file_uri": source.get("file_uri"),
            "source_timeline": source.get("source_timeline"),
        },
        "coverage": {
            "trace_relative_start_us": report["coverage"]["trace_relative_start_us"],
            "trace_relative_end_us": report["coverage"]["trace_relative_end_us"],
            "rendered_relative_start_us": report["coverage"]["rendered_relative_start_us"],
            "rendered_relative_end_us": report["coverage"]["rendered_relative_end_us"],
            "time_unit": TIME_UNIT,
            "scope_label": report["scope_label"],
            "full_capture": report["coverage"]["full_capture"],
        },
        "lanes": lanes,
        "events": events,
    }
    data_json = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    for source_char, escaped in (("&", r"\u0026"), ("<", r"\u003c"), (">", r"\u003e"), ("\u2028", r"\u2028"), ("\u2029", r"\u2029")):
        data_json = data_json.replace(source_char, escaped)
    return _HTML_PREFIX + summary + '<script type="application/json" id="trace-data">' + data_json + "</script>" + _HTML_SUFFIX


def generate_report(
    source: str | Path,
    output: str | Path,
    *,
    max_events: int = DEFAULT_MAX_EVENTS,
    start_us: float | None = None,
    end_us: float | None = None,
) -> dict[str, Any]:
    """Generate a bounded self-contained HTML report from one official trace.

    ``start_us`` and ``end_us`` are bounds in the source trace's original
    microsecond coordinate.  They never become a new zero: all rendered
    events are normalized by the minimum original timestamp in this same
    trace.  Selection is deterministic and retains the first ``max_events``
    timed events in source order after applying the optional time window.
    """
    if type(max_events) is not int or max_events <= 0:
        raise ValueError("max_events must be a positive integer")
    requested_start = _finite_number(start_us)
    requested_end = _finite_number(end_us)
    requested_start_decimal = _decimal_number(start_us)
    requested_end_decimal = _decimal_number(end_us)
    if start_us is not None and (requested_start is None or requested_start_decimal is None):
        raise ValueError("start_us must be a finite number")
    if end_us is not None and (requested_end is None or requested_end_decimal is None):
        raise ValueError("end_us must be a finite number")
    if requested_start_decimal is not None and requested_end_decimal is not None and requested_start_decimal > requested_end_decimal:
        raise ValueError("start_us must not be greater than end_us")

    source_path = Path(source).expanduser().resolve(strict=True)
    if not source_path.is_file():
        raise ValueError(f"source is not a regular file: {source_path}")
    output_path = Path(output).expanduser().resolve(strict=False)
    if output_path == source_path:
        raise ValueError("output must not be the source trace")
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output_path}")

    source_before = _source_metadata(source_path)
    process_names: dict[str, str] = {}
    thread_names: dict[tuple[str, str], str] = {}
    device_pids: set[str] = set()
    kernel_like_pids: set[str] = set()
    selected: list[dict[str, Any]] = []
    skipped = Counter()
    parsed_events = 0
    metadata_events = 0
    timed_events = 0
    selected_events = 0
    source_zero_decimal: Decimal | None = None
    source_end_decimal: Decimal | None = None
    selected_start_decimal: Decimal | None = None
    selected_end_decimal: Decimal | None = None
    explicit_device_claim = False
    static_device_evidence = False

    # iter_trace_events is the strict syntax/root validator and is intentionally
    # the only reader here.  Do not replace it with json.load for large traces.
    for raw_event in iter_trace_events(source_path):
        parsed_events += 1
        if not isinstance(raw_event, dict):
            raise ValueError(f"trace event {parsed_events} is not a JSON object")
        _update_metadata(raw_event, process_names, thread_names, device_pids)
        if raw_event.get("ph") == "M":
            metadata_events += 1
            continue
        if raw_event.get("ph") != "X":
            skipped["unsupported_phase"] += 1
            continue
        event = _summary(raw_event, parsed_events)
        timestamp = event["_timestamp_decimal"]
        duration = event["_duration_decimal"]
        if timestamp is None:
            skipped["missing_or_invalid_timestamp"] += 1
            continue
        if duration is None or duration < 0:
            skipped["missing_or_invalid_duration"] += 1
            continue
        timed_events += 1
        end_timestamp = timestamp + duration
        source_zero_decimal = timestamp if source_zero_decimal is None else min(source_zero_decimal, timestamp)
        source_end_decimal = end_timestamp if source_end_decimal is None else max(source_end_decimal, end_timestamp)
        if event["explicit_device"]:
            explicit_device_claim = True
        if _static_device_candidate(event):
            static_device_evidence = True
        if _kernel_like(event) and event["pid"]:
            kernel_like_pids.add(event["pid"])
        in_window = (
            (requested_start_decimal is None or end_timestamp >= requested_start_decimal)
            and (requested_end_decimal is None or timestamp <= requested_end_decimal)
        )
        if not in_window:
            skipped["outside_time_window"] += 1
            continue
        selected_events += 1
        selected_start_decimal = timestamp if selected_start_decimal is None else min(selected_start_decimal, timestamp)
        selected_end_decimal = end_timestamp if selected_end_decimal is None else max(selected_end_decimal, end_timestamp)
        if len(selected) < max_events:
            selected.append(event)

    if timed_events == 0 or source_zero_decimal is None or source_end_decimal is None:
        raise ValueError("trace contains no timed X events with finite timestamp and duration")

    # Metadata may legally occur after an event.  Reclassify retained events
    # after the complete stream so late process/thread names are honored.
    lanes: list[dict[str, Any]] = []
    lane_indexes: dict[str, int] = {}
    rendered_events: list[dict[str, Any]] = []
    rendered_class_counts: Counter[str] = Counter()
    rendered_device_events = 0
    rendered_start_us: float | None = None
    rendered_end_us: float | None = None
    for event in selected:
        lane_class, lane_key, lane_label, device_event = _classify(event, process_names, thread_names)
        lane_index = lane_indexes.get(lane_key)
        if lane_index is None:
            lane_index = len(lanes)
            lane_indexes[lane_key] = lane_index
            lanes.append({"id": lane_index, "class": lane_class, "label": lane_label, "event_count": 0})
        lanes[lane_index]["event_count"] += 1
        event["class"] = lane_class
        event["lane"] = lane_index
        event["lane_label"] = lane_label
        event["relative_start_us"] = float(event["_timestamp_decimal"] - source_zero_decimal)
        event_public = dict(event)
        event_public.pop("_timestamp_decimal", None)
        event_public.pop("_duration_decimal", None)
        rendered_events.append(event_public)
        rendered_class_counts[lane_class] += 1
        rendered_device_events += int(device_event)
        rendered_start_us = event["relative_start_us"] if rendered_start_us is None else min(rendered_start_us, event["relative_start_us"])
        event_end = float((event["_timestamp_decimal"] + event["_duration_decimal"]) - source_zero_decimal)
        rendered_end_us = event_end if rendered_end_us is None else max(rendered_end_us, event_end)

    source_after = _source_metadata(source_path)
    if not _same_source_metadata(source_before, source_after):
        raise RuntimeError("source trace changed while it was being read; no report was written")

    late_device_kernel = bool(device_pids.intersection(kernel_like_pids))
    device_present = bool(static_device_evidence or late_device_kernel or rendered_device_events)
    claimed_device = bool(explicit_device_claim or device_pids)
    if claimed_device and not device_present:
        raise ValueError(
            "trace claims device activity but contains no device compute or communication events; CPU-only trace rejected"
        )

    omitted_events = selected_events - len(rendered_events)
    truncated = omitted_events > 0
    if rendered_start_us is None:
        rendered_start_us = None
        rendered_end_us = None
    source_zero_us = float(source_zero_decimal)
    source_end_us = float(source_end_decimal)
    scope_label = source_before["scope_label"]
    report: dict[str, Any] = {
        "status": "PASS",
        "source": source_before,
        "output": str(output_path),
        "source_unchanged": True,
        "defaults": {
            "max_events": DEFAULT_MAX_EVENTS,
            "start_us": None,
            "end_us": None,
        },
        "options": {"max_events": max_events, "start_us": requested_start, "end_us": requested_end},
        "time_unit": TIME_UNIT,
        "source_zero_us": source_zero_us,
        "source_zero_us_text": _decimal_text(source_zero_decimal),
        "source_end_us": source_end_us,
        "source_end_us_text": _decimal_text(source_end_decimal),
        "scope_label": scope_label,
        "is_sample": scope_label == "sample",
        "parsed_events": parsed_events,
        "metadata_events": metadata_events,
        "timed_events": timed_events,
        "selected_events": selected_events,
        "rendered_events": len(rendered_events),
        "omitted_events": omitted_events,
        "truncated": truncated,
        "rendered_class_counts": dict(rendered_class_counts),
        "skipped": dict(skipped),
        "device_evidence": {
            "claimed": claimed_device,
            "present": device_present,
            "rendered_device_events": rendered_device_events,
            "late_metadata_device_kernel": late_device_kernel,
            "compute_events": rendered_class_counts.get("Compute", 0),
            "communication_events": rendered_class_counts.get("Communication", 0),
        },
    }
    coverage = {
        "coordinate": "single_trace_original_zero",
        "time_unit": TIME_UNIT,
        "trace_original_start_us": source_zero_us,
        "trace_original_end_us": source_end_us,
        "trace_original_start_us_text": _decimal_text(source_zero_decimal),
        "trace_original_end_us_text": _decimal_text(source_end_decimal),
        "trace_relative_start_us": 0.0,
        "trace_relative_end_us": float(source_end_decimal - source_zero_decimal),
        "requested_start_us": requested_start,
        "requested_end_us": requested_end,
        "selected_original_start_us": float(selected_start_decimal) if selected_start_decimal is not None else None,
        "selected_original_end_us": float(selected_end_decimal) if selected_end_decimal is not None else None,
        "selected_original_start_us_text": _decimal_text(selected_start_decimal),
        "selected_original_end_us_text": _decimal_text(selected_end_decimal),
        "rendered_relative_start_us": rendered_start_us,
        "rendered_relative_end_us": rendered_end_us,
        "max_events": max_events,
        "selected_events": selected_events,
        "rendered_events": len(rendered_events),
        "omitted_events": omitted_events,
        "truncated": truncated,
        "truncation_reason": "max_events" if truncated else None,
        "scope_label": scope_label,
        "is_sample": scope_label == "sample",
        "full_capture": scope_label == "full_capture",
        "complete": scope_label == "full_capture" and not truncated and requested_start is None and requested_end is None,
    }
    report["coverage"] = coverage
    report["selection_scope"] = {
        "bounds_are_original_trace_us": True,
        "start_us": requested_start,
        "end_us": requested_end,
        "events_outside_window_not_rendered": skipped.get("outside_time_window", 0),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = _build_html(report, rendered_events, lanes)
    try:
        with output_path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(document)
    except FileExistsError as exc:
        raise FileExistsError(f"refusing to overwrite existing output: {output_path}") from exc
    report["html_bytes"] = len(document.encode("utf-8"))
    report["lanes"] = lanes
    return report


__all__ = ["DEFAULT_MAX_EVENTS", "generate_report"]
