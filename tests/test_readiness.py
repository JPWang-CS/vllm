import pytest
from fullnet.readiness import StartupLogGuard


def test_fatal_worker_with_live_api(tmp_path):
    path = tmp_path / "service.log"
    path.write_text("INFO loading\nERROR WorkerProc hit an exception.\n")
    with pytest.raises(RuntimeError, match="WorkerProc hit an exception"):
        StartupLogGuard(path).check()


def test_warning_source_and_partial_line(tmp_path):
    path = tmp_path / "service.log"
    path.write_text("WARNING EngineCore failed to start.\nINFO failures=0\n"
                    "WARNING quoted ERROR WorkerProc hit an exception.\n")
    guard = StartupLogGuard(path)
    guard.check()
    with path.open("a") as stream:
        stream.write("ERROR Engine core initial")
    guard.check()
    with path.open("a") as stream:
        stream.write("ization failed\n")
    with pytest.raises(RuntimeError, match="initialization failed"):
        guard.check()


def test_missing_truncate_and_incremental(tmp_path):
    path = tmp_path / "service.log"
    guard = StartupLogGuard(path)
    guard.check()
    path.write_text("INFO loading\n" * 100)
    guard.check()
    old = guard.offset
    guard.check()
    assert guard.offset == old
    path.write_text("CRITICAL EngineCore failed to start.\n")
    with pytest.raises(RuntimeError, match="EngineCore failed"):
        guard.check()
