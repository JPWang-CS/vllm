"""Private, fail-closed observer hooks for the A5 P/D connector.

The installed connector is never edited.  A job-private ``sitecustomize``
registers a MetaPathFinder; after the connector module is imported, this file
checks the expected source shape and patches the in-memory methods only.
"""
from __future__ import annotations

import ast
import importlib.abc
import importlib.machinery
import inspect
import json
import os
import textwrap
import threading
from pathlib import Path


PULL_COUNTER = "kv_pull_completed_requests_total"
ACK_COUNTER = "kv_producer_done_ack_total"
LABELS = ("prefill_req_id", "parts", "ack_addr")
DEFAULT_CONNECTOR_MODULE = "llmdatadist_connector_v1"
_COUNTERS = {}
_COUNTER_LOCK = threading.Lock()
_INSTALLED = False
_PATCHED_MODULES = set()


def _labels(prefill_req_id, parts, ack_addr):
    if isinstance(ack_addr, str) and ack_addr.startswith("tcp://"):
        ack_addr = ack_addr.removeprefix("tcp://")
    if (not isinstance(prefill_req_id, str) or not prefill_req_id
            or prefill_req_id != prefill_req_id.strip()
            or not isinstance(parts, int) or isinstance(parts, bool) or parts <= 0
            or not isinstance(ack_addr, str) or not ack_addr or not ack_addr.isascii()
            or any(ord(char) < 32 or ord(char) == 127 for char in ack_addr)):
        return None
    return {"prefill_req_id": prefill_req_id,
            "parts": str(parts), "ack_addr": ack_addr}


def _counter(name, documentation):
    counter = _COUNTERS.get(name)
    if counter is not None:
        return counter
    with _COUNTER_LOCK:
        counter = _COUNTERS.get(name)
        if counter is None:
            try:
                from prometheus_client import Counter
            except ImportError as exc:
                raise RuntimeError("prometheus_client is required for strict P/D observer") from exc
            counter = Counter(name, documentation, labelnames=LABELS)
            _COUNTERS[name] = counter
    return counter


def _inc(name, documentation, labels):
    if labels is None:
        return False
    _counter(name, documentation).labels(**labels).inc()
    return True


def _target_blocks(target):
    if isinstance(target, dict):
        return target.get("p_blocks"), target.get("d_blocks")
    return getattr(target, "p_blocks", None), getattr(target, "d_blocks", None)


def _has_real_blocks(blocks):
    return bool(blocks) and any(block not in (-1, 0) for block in blocks)


def _valid_targets(targets):
    if not isinstance(targets, dict) or not targets:
        return False
    for target in targets.values():
        p_blocks, d_blocks = _target_blocks(target)
        if not _has_real_blocks(p_blocks) or not _has_real_blocks(d_blocks):
            return False
    return True


def _all_pulls_succeeded(pull_blocks):
    if not isinstance(pull_blocks, (list, tuple)) or not pull_blocks:
        return False
    return all(bool(value) for value in pull_blocks)


def _done_labels(done):
    if not isinstance(done, (tuple, list)) or len(done) != 3:
        return None
    w_addr, prefill_req_id, parts = done
    return _labels(prefill_req_id, parts, w_addr)


def record_consumer_completed(done, *, targets, pull_results, failed_blocks,
                             observer_success):
    """Count only a fully successful, non-empty real KV pull."""
    if not observer_success or not _valid_targets(targets):
        return False
    if not _all_pulls_succeeded(pull_results):
        return False
    if failed_blocks:
        return False
    labels = _done_labels(done)
    return _inc(PULL_COUNTER, "Completed request-bound KV pulls", labels)


def record_producer_done_ack(request, response, ack_addr):
    """Count only an actual successful producer callback for parts=1."""
    if not isinstance(response, dict) or response.get("pull_done") != "ok":
        return False
    if not isinstance(request, dict):
        return False
    labels = _labels(request.get("req_id"), request.get("parts"), ack_addr)
    if labels is None or labels["parts"] != "1":
        return False
    return _inc(ACK_COUNTER, "Completed producer pull acknowledgements", labels)


def _call_is_self_pull_done_put(node):
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return False
    value = node.func.value
    return (node.func.attr == "put" and isinstance(value, ast.Attribute)
            and isinstance(value.value, ast.Name) and value.value.id == "self"
            and value.attr == "pull_done")


def _call_is_done(node):
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return None
    if node.func.attr != "done" or not isinstance(node.func.value, ast.Name):
        return None
    return node.func.value.id


def _name_seen(tree, name):
    return any(isinstance(node, ast.Name) and node.id == name
               for node in ast.walk(tree))


def _consumer_transform(tree):
    nested = [node for node in ast.walk(tree)
              if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
              and node.name == "task_pull_kv"]
    if len(nested) != 1:
        raise RuntimeError("consumer observer source shape missing unique task_pull_kv")
    task = nested[0]
    required = ("targets", "failed_blocks", "ok")
    if any(not _name_seen(task, name) for name in required):
        raise RuntimeError("consumer observer source shape missing pull state variables")
    not_ok = []
    ok_assignments = []
    for node in ast.walk(task):
        if (isinstance(node, ast.If)
                and isinstance(node.test, ast.UnaryOp)
                and isinstance(node.test.op, ast.Not)
                and isinstance(node.test.operand, ast.Name)
                and node.test.operand.id == "ok"):
            not_ok.append(node)
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "ok"
                for target in node.targets):
            ok_assignments.append(node)
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and node.target.id == "ok":
            ok_assignments.append(node)
    if not not_ok:
        raise RuntimeError("consumer observer source shape missing if not ok guard")
    if not ok_assignments:
        raise RuntimeError("consumer observer source shape missing ok assignment")
    done_calls = [(_call_is_done(node), node) for node in ast.walk(task)]
    done_calls = [(name, node) for name, node in done_calls if name]
    if len(done_calls) != 1:
        raise RuntimeError("consumer observer source shape requires one pull.done()")
    pull_name = done_calls[0][0]
    put_count = sum(1 for node in ast.walk(task) if _call_is_self_pull_done_put(node))
    if put_count != 1:
        raise RuntimeError("consumer observer source shape requires one pull_done.put")

    task.body.insert(0, ast.Assign(
        targets=[ast.Name(id="observer_success", ctx=ast.Store())],
        value=ast.Constant(value=True),
    ))
    task.body.insert(1, ast.Assign(
        targets=[ast.Name(id="observer_pull_results", ctx=ast.Store())],
        value=ast.List(elts=[], ctx=ast.Load()),
    ))
    for node in not_ok:
        node.body.insert(0, ast.Assign(
            targets=[ast.Name(id="observer_success", ctx=ast.Store())],
            value=ast.Constant(value=False),
        ))

    def append_result_after_assignments(statements):
        result = []
        changed = False
        for statement in statements:
            result.append(statement)
            is_ok_assignment = (
                isinstance(statement, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "ok"
                        for target in statement.targets)
            ) or (
                isinstance(statement, ast.AnnAssign)
                and isinstance(statement.target, ast.Name)
                and statement.target.id == "ok"
            )
            if is_ok_assignment:
                result.append(ast.Expr(value=ast.Call(
                    func=ast.Attribute(
                        value=ast.Name(id="observer_pull_results", ctx=ast.Load()),
                        attr="append", ctx=ast.Load()),
                    args=[ast.Call(func=ast.Name(id="bool", ctx=ast.Load()),
                                   args=[ast.Name(id="ok", ctx=ast.Load())], keywords=[])],
                    keywords=[])))
                changed = True
            if isinstance(statement, (ast.If, ast.For, ast.While, ast.With,
                                       ast.Try, ast.AsyncFor, ast.AsyncWith)):
                for field in ("body", "orelse", "finalbody"):
                    child = getattr(statement, field, None)
                    if child:
                        changed = append_result_after_assignments(child) or changed
                if isinstance(statement, ast.Try):
                    for handler in statement.handlers:
                        changed = append_result_after_assignments(handler.body) or changed
        statements[:] = result
        return changed

    if not append_result_after_assignments(task.body):
        raise RuntimeError("consumer observer source shape ok assignment not transformable")

    def append_exception_failure(statements):
        changed = False
        for statement in statements:
            if isinstance(statement, ast.Try):
                for handler in statement.handlers:
                    handler.body.insert(0, ast.Expr(value=ast.Call(
                        func=ast.Attribute(
                            value=ast.Name(id="observer_pull_results", ctx=ast.Load()),
                            attr="append", ctx=ast.Load()),
                        args=[ast.Constant(value=False)], keywords=[])))
                    changed = True
                    append_exception_failure(handler.body)
                append_exception_failure(statement.body)
                append_exception_failure(statement.orelse)
                append_exception_failure(statement.finalbody)
            elif isinstance(statement, (ast.If, ast.For, ast.While, ast.With,
                                         ast.AsyncFor, ast.AsyncWith)):
                for field in ("body", "orelse", "finalbody"):
                    child = getattr(statement, field, None)
                    if child:
                        changed = append_exception_failure(child) or changed
        return changed

    append_exception_failure(task.body)

    def insert_before_put(statements):
        changed = False
        result = []
        for statement in statements:
            if _call_is_self_pull_done_put(statement.value) if isinstance(statement, ast.Expr) else False:
                result.extend([
                    ast.Assign(
                        targets=[ast.Name(id="_fullnet_pd_done", ctx=ast.Store())],
                        value=ast.Call(
                            func=ast.Attribute(value=ast.Name(id=pull_name, ctx=ast.Load()),
                                               attr="done", ctx=ast.Load()),
                            args=[], keywords=[]),
                    ),
                    ast.Expr(value=ast.Call(
                        func=ast.Name(id="_fullnet_pd_record_consumer", ctx=ast.Load()),
                        args=[ast.Name(id="_fullnet_pd_done", ctx=ast.Load())],
                        keywords=[
                            ast.keyword(arg="targets", value=ast.Name(id="targets", ctx=ast.Load())),
                            ast.keyword(arg="pull_results", value=ast.Name(id="observer_pull_results", ctx=ast.Load())),
                            ast.keyword(arg="failed_blocks", value=ast.Name(id="failed_blocks", ctx=ast.Load())),
                            ast.keyword(arg="observer_success", value=ast.Name(id="observer_success", ctx=ast.Load())),
                        ])),
                ])
                changed = True
            if isinstance(statement, (ast.If, ast.For, ast.While, ast.With,
                                       ast.Try, ast.AsyncFor, ast.AsyncWith)):
                for field in ("body", "orelse", "finalbody"):
                    child = getattr(statement, field, None)
                    if child:
                        changed = insert_before_put(child) or changed
                if isinstance(statement, ast.Try):
                    for handler in statement.handlers:
                        changed = insert_before_put(handler.body) or changed
            result.append(statement)
        statements[:] = result
        return changed

    if not insert_before_put(task.body):
        raise RuntimeError("consumer observer source shape pull_done.put not transformable")
    return tree


def _producer_transform(tree):
    callbacks = [node for node in ast.walk(tree)
                 if isinstance(node, ast.FunctionDef) and node.name == "on_pull_done"]
    if len(callbacks) != 1:
        raise RuntimeError("producer observer source shape missing unique on_pull_done")
    callback = callbacks[0]
    if not _name_seen(callback, "req") or not _name_seen(tree, "sock"):
        raise RuntimeError("producer observer source shape missing req/sock callback state")
    matches = []
    for node in ast.walk(callback):
        if not isinstance(node, ast.Return) or not isinstance(node.value, ast.Dict):
            continue
        pairs = {
            key.value: value.value
            for key, value in zip(node.value.keys, node.value.values)
            if isinstance(key, ast.Constant) and isinstance(value, ast.Constant)
        }
        if pairs.get("pull_done") == "ok":
            matches.append(node)
    if len(matches) != 1:
        raise RuntimeError("producer observer source shape missing exact pull_done ok return")
    target = matches[0]
    record = ast.Expr(value=ast.Call(
        func=ast.Name(id="_fullnet_pd_record_producer", ctx=ast.Load()),
        args=[ast.Name(id="req", ctx=ast.Load()),
              ast.Dict(keys=[ast.Constant(value="pull_done")],
                      values=[ast.Constant(value="ok")]),
              ast.Call(func=ast.Attribute(value=ast.Name(id="sock", ctx=ast.Load()),
                                          attr="addr", ctx=ast.Load()),
                       args=[], keywords=[])],
        keywords=[]))
    parent_lists = []
    for node in ast.walk(callback):
        for field in ("body", "orelse", "finalbody"):
            child = getattr(node, field, None)
            if child and target in child:
                parent_lists.append(child)
        if isinstance(node, ast.Try):
            for handler in node.handlers:
                if target in handler.body:
                    parent_lists.append(handler.body)
    if len(parent_lists) != 1:
        raise RuntimeError("producer observer source shape return parent is ambiguous")
    body = parent_lists[0]
    body.insert(body.index(target), record)
    return tree


def _compile_replacement(original, tree, names):
    ast.fix_missing_locations(tree)
    namespace = dict(original.__globals__)
    namespace.update(names)
    filename = inspect.getsourcefile(original) or "<fullnet-pd-observer>"
    exec(compile(tree, filename, "exec"), namespace)
    replacement = namespace[original.__name__]
    replacement.__kwdefaults__ = original.__kwdefaults__
    replacement.__defaults__ = original.__defaults__
    return replacement


def _patch_class_method(cls, method_name, transform, names):
    original = getattr(cls, method_name, None)
    if original is None or not callable(original):
        raise RuntimeError(f"observer target method missing: {cls.__name__}.{method_name}")
    source = textwrap.dedent(inspect.getsource(original))
    tree = ast.parse(source)
    replacement = _compile_replacement(original, transform(tree), names)
    setattr(cls, method_name, replacement)


def patch_connector_module(module):
    """Patch one already-loaded connector module, or fail closed."""
    marker = getattr(module, "_fullnet_pd_observer_patched", False)
    if marker:
        return module
    consumer = getattr(module, "DecodeWorker", None)
    if consumer is None:
        candidates = [value for value in vars(module).values()
                      if isinstance(value, type) and hasattr(value, "_pull_kv")]
        if len(candidates) != 1:
            raise RuntimeError("observer target DecodeWorker is ambiguous or missing")
        consumer = candidates[0]
    producer_candidates = [value for value in vars(module).values()
                           if isinstance(value, type)
                           and hasattr(value, "_task_cnnt_manager")]
    if len(producer_candidates) != 1:
        raise RuntimeError("observer target producer worker is ambiguous or missing")
    names = {
        "_fullnet_pd_record_consumer": record_consumer_completed,
        "_fullnet_pd_record_producer": record_producer_done_ack,
    }
    _patch_class_method(consumer, "_pull_kv", _consumer_transform, names)
    _patch_class_method(producer_candidates[0], "_task_cnnt_manager", _producer_transform, names)
    module._fullnet_pd_observer_patched = True
    _PATCHED_MODULES.add(module.__name__)
    return module


class _PatchLoader:
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        create = getattr(self.loader, "create_module", None)
        return create(spec) if create else None

    def exec_module(self, module):
        try:
            self.loader.exec_module(module)
            patch_connector_module(module)
            _record_hook_patched(module.__name__)
        except BaseException as exc:
            _record_hook_failure(exc)
            raise


class _ConnectorFinder(importlib.abc.MetaPathFinder):
    def __init__(self, target):
        self.target = target

    def _matches(self, fullname):
        return fullname == self.target or fullname.endswith("." + self.target)

    def find_spec(self, fullname, path=None, target=None):
        if not self._matches(fullname):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"observer target connector has no loader: {fullname}")
        spec.loader = _PatchLoader(spec.loader)
        return spec


def _record_hook_failure(exc):
    receipt_value = os.environ.get("FULLNET_PD_OBSERVER_RECEIPT")
    log_value = os.environ.get("FULLNET_PD_OBSERVER_LOG")
    record = {"status": "failed", "error": type(exc).__name__,
              "detail": str(exc)[:1200], "pid": os.getpid()}
    try:
        if receipt_value:
            receipt = Path(receipt_value)
            receipt.parent.mkdir(parents=True, exist_ok=True)
            receipt.write_text(json.dumps(record) + "\n", encoding="utf-8")
        if log_value:
            log = Path(log_value)
            log.parent.mkdir(parents=True, exist_ok=True)
            import traceback
            log.write_text(traceback.format_exc(), encoding="utf-8")
    except OSError:
        pass


def _record_hook_patched(module_name):
    receipt_value = os.environ.get("FULLNET_PD_OBSERVER_RECEIPT")
    if not receipt_value:
        return
    record = {"status": "patched", "stage": "patched", "module": module_name,
              "pid": os.getpid()}
    try:
        receipt = Path(receipt_value)
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text(json.dumps(record) + "\n", encoding="utf-8")
    except OSError:
        pass


def install_connector_observer(target=None):
    """Register the private import hook without importing torch or vLLM."""
    global _INSTALLED
    target = target or os.environ.get("FULLNET_PD_CONNECTOR_MODULE",
                                     DEFAULT_CONNECTOR_MODULE)
    if not isinstance(target, str) or not target or not target.isascii():
        raise RuntimeError("invalid FULLNET_PD_CONNECTOR_MODULE")
    if not _INSTALLED:
        import sys
        sys.meta_path.insert(0, _ConnectorFinder(target))
        _INSTALLED = True


def install_sitecustomize(job: Path) -> Path:
    """Create a job-private sitecustomize that only installs the finder."""
    job = Path(job).resolve(strict=True)
    directory = job / "private" / "pd-observer"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "sitecustomize.py").write_text(
        "import json, os, sys, traceback\n"
        "from pathlib import Path\n"
        "from fullnet.pd_observer import install_connector_observer\n"
        "_receipt = Path(os.environ.get('FULLNET_PD_OBSERVER_RECEIPT', "
        "'pd-observer-hook-receipt.json'))\n"
        "_log = Path(os.environ.get('FULLNET_PD_OBSERVER_LOG', "
        "'pd-observer-hook.log'))\n"
        "try:\n"
        "    install_connector_observer()\n"
        "    _record = {'status': 'installed', 'target': "
        "os.environ.get('FULLNET_PD_CONNECTOR_MODULE', "
        "'llmdatadist_connector_v1'), 'pid': os.getpid()}\n"
        "    _receipt.parent.mkdir(parents=True, exist_ok=True)\n"
        "    _receipt.write_text(json.dumps(_record) + '\\n', encoding='utf-8')\n"
        "except BaseException as _exc:\n"
        "    _record = {'status': 'failed', 'error': type(_exc).__name__, "
        "'detail': str(_exc)[:1200], 'pid': os.getpid()}\n"
        "    try:\n"
        "        _receipt.parent.mkdir(parents=True, exist_ok=True)\n"
        "        _receipt.write_text(json.dumps(_record) + '\\n', encoding='utf-8')\n"
        "        _log.parent.mkdir(parents=True, exist_ok=True)\n"
        "        _log.write_text(traceback.format_exc(), encoding='utf-8')\n"
        "    finally:\n"
        "        raise SystemExit(86)\n",
        encoding="utf-8",
    )
    return directory


def prepare_observer_environment(env: dict, project: Path, job: Path) -> dict:
    """Prepare the private hook and explicit receipt paths for child Python."""
    hook_dir = install_sitecustomize(job)
    multiproc_dir = job / "private" / "prometheus-multiproc"
    multiproc_dir.mkdir(parents=True, exist_ok=True)
    result = dict(env)
    result["FULLNET_PD_OBSERVER_RECEIPT"] = str(job / "pd-observer-hook-receipt.json")
    result["FULLNET_PD_OBSERVER_LOG"] = str(job / "pd-observer-hook.log")
    result["FULLNET_PD_OBSERVER_ENABLED"] = "1"
    result["PROMETHEUS_MULTIPROC_DIR"] = str(multiproc_dir)
    result["PYTHONPATH"] = os.pathsep.join(
        [str(hook_dir), str(project / "src")]
        + [value for value in result.get("PYTHONPATH", "").split(os.pathsep) if value]
    )
    return result
