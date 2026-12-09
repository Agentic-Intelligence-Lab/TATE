"""Headless, single-owner orchestration using the existing inference contracts."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, replace
import json
import math
import secrets
from pathlib import Path
import threading
import time
from typing import Any

from .checkpoint_assets import list_checkpoint_assets, load_checkpoint_asset
from .errors import PlatformError
from .prompt_overrides import defaults, resolve, validate
from .inference_session import (
    ClientState, FaultState, ServerState, InferenceCapabilities, InferenceSelection, InferenceSession,
    LoadDisposition, SessionOperation,
)
from .workflow_plans import inference_preview as _default_inference_preview


def inference_preview(registry, project, asset, strategy):
    if project == 'backpack':
        from .backpack_contract import preview
        return preview(registry, project, asset, strategy)
    return _default_inference_preview(registry, project, asset, strategy)


class ControlError(PlatformError):
    pass


def adapter_matches_preview(adapter: Any, preview: dict[str, Any]) -> bool:
    contract = preview.get("runtime_contract", {})
    try:
        strategy_id, digest = adapter.strategy_fingerprint(contract["strategy"])
        return (
            adapter.adapter_id, adapter.implementation_sha256, strategy_id, digest
        ) == tuple(contract.get(key) for key in (
            "adapter_id", "implementation_sha256", "strategy_adapter_id",
            "strategy_implementation_sha256",
        ))
    except (KeyError, AttributeError, ValueError, PlatformError):
        return False


class WebController:
    """One service owns the session. HTTP requests never run hardware I/O inline."""

    lease_seconds = 15.0

    def __init__(self, registry: Any, *, adapter_factory=None, clock=time.monotonic):
        self.registry = registry
        self.instance_id = secrets.token_hex(12)
        self.session = InferenceSession()
        self.adapter = None
        self.preview: dict[str, Any] | None = None
        self.asset = None
        self._factory = adapter_factory
        self._clock = clock
        self._lock = threading.RLock()
        self._worker: threading.Thread | None = None
        self._logs: deque[dict[str, Any]] = deque(maxlen=200)
        self._owner: str | None = None
        self._heartbeat = 0.0
        self._revision = 0
        self._requests: dict[str, tuple[str, str, str]] = {}
        self._closed = False

    def log(self, message: str) -> None:
        with self._lock:
            self._logs.append({"time": time.strftime("%H:%M:%S"), "message": str(message)})

    def catalog(self) -> list[dict[str, Any]]:
        result = []
        for project in self.registry.list_projects(include_disabled=False):
            assets = sorted(list_checkpoint_assets(self.registry.paths, project.project_id),
                            key=lambda a: (a.model_id, -a.global_step))
            result.append({"id": project.project_id, "name": project.display_name,
                           "assets": [{"model_id": a.model_id, "asset_id": a.asset_id,
                                       "identity": a.identity, "name": a.display_name,
                                       "step": a.global_step, "task": a.task_type_id,
                                       "sha256": a.model_sha256, "status": a.status}
                                      for a in assets]})
        return result

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            s = self.session
            busy = self._worker is not None
            buttons = asdict(s.buttons)
            # The web console runs live inference without capture. Start restores
            # automatically when needed; Restore can also stop a running client.
            ready = bool(s.selection and s.capabilities and s.fault_state is FaultState.NONE
                         and s.operation is SessionOperation.IDLE)
            buttons["restore_enabled"] = bool(ready and s.capabilities.restore_ready
                and s.client_state in {ClientState.STOPPED, ClientState.RUNNING}
                and s.server_state in {ServerState.UNLOADED, ServerState.READY})
            buttons["start_enabled"] = bool(ready and s.capabilities.start_ready
                and s.loaded_matches_selection and s.client_state is ClientState.STOPPED)
            for name in buttons:
                if busy:
                    buttons[name] = False
            return {
                "instance": self.instance_id,
                "revision": self._revision, "owner": self._owner,
                "owner_expired": self._clock() - self._heartbeat > self.lease_seconds,
                "busy": busy, "operation": s.operation.value,
                "server": s.server_state.value, "client": s.client_state.value,
                "fault": s.fault_state.value, "error": s.last_error,
                "selection": asdict(s.selection) if s.selection else None,
                "loaded": asdict(s.loaded_selection) if s.loaded_selection else None,
                "pose_ready": bool(s.selection and s.pose_restored_selection == s.selection),
                "buttons": buttons,
                "review_ready": not busy and s.operation is SessionOperation.REVIEWING,
                "shutdown_ready": not busy and s.operation is SessionOperation.IDLE and s.has_resources,
                "selection_enabled": not busy and not s.has_resources,
                "prompt": resolve(self.asset.model_id, self.asset.task_prompt, s.selection.runtime_prompts)[0] if self.asset and s.selection else "",
                "prompt_editor": self._prompt_editor(busy),
                "preview": self.preview, "logs": list(self._logs),
            }

    def _prompt_editor(self, busy):
        s = self.session
        if not self.asset or not s.selection:
            return None
        original = defaults(self.asset.model_id, self.asset.task_prompt)
        current = resolve(self.asset.model_id, self.asset.task_prompt, s.selection.runtime_prompts)
        return dict(defaults=list(original), values=list(current),
            loaded_values=list(resolve(self.asset.model_id, self.asset.task_prompt, s.loaded_selection.runtime_prompts)) if s.loaded_selection else None,
            labels=["翻转阶段", "搬运阶段"] if len(original) == 2 else ["任务提示词"],
            editable=not busy and s.operation is SessionOperation.IDLE and
                s.client_state is ClientState.STOPPED and s.fault_state is FaultState.NONE and
                s.server_state in {ServerState.UNLOADED, ServerState.READY},
            custom=bool(s.selection.runtime_prompts))

    def _ensure_adapter(self):
        if self.adapter is not None and adapter_matches_preview(self.adapter, self.preview):
            return
        if self.session.has_resources:
            raise ControlError("当前适配器仍持有资源，请先释放")
        if self._factory is not None:
            adapter = self._factory(self.registry, self.log)
        elif self.session.selection.project_id == 'backpack':
            from .backpack_runtime import BackpackPi05RuntimeAdapter
            adapter = BackpackPi05RuntimeAdapter(self.registry, log_callback=self.log)
        else:
            from .inference_runtime import LogisticsPi05RuntimeAdapter
            adapter = LogisticsPi05RuntimeAdapter(self.registry, log_callback=self.log)
        if not adapter_matches_preview(adapter, self.preview):
            raise ControlError("运行适配器身份或实现摘要不匹配")
        self.adapter = adapter

    def claim(self, client: str) -> None:
        if not isinstance(client, str) or not 8 <= len(client) <= 100:
            raise ControlError("无效的浏览器会话")
        with self._lock:
            if self._closed:
                raise ControlError("服务正在关闭")
            if self._owner != client:
                if self._owner and self._clock() - self._heartbeat <= self.lease_seconds:
                    raise ControlError("另一页面正在操作；本页可查看状态")
                if self._worker or self.session.client_state is not ClientState.STOPPED:
                    raise ControlError("等待当前操作停止后再接管")
                self._owner = client
                self._revision += 1
                self.log("当前页面已取得操作权")
            self._heartbeat = self._clock()

    def heartbeat(self, client: str) -> None:
        with self._lock:
            if self._owner == client:
                self._heartbeat = self._clock()

    def _authorize(self, client: str, revision: int) -> None:
        if self._closed or client != self._owner:
            raise ControlError("请先取得操作权")
        if self._clock() - self._heartbeat > self.lease_seconds:
            raise ControlError("操作会话已断线，请重新取得操作权")
        if type(revision) is not int or revision != self._revision:
            raise ControlError("页面状态已变化，请刷新状态后重试")
        if self._worker:
            raise ControlError("当前操作尚未完成")

    def select(self, client: str, revision: int, project: str, model: str, asset: str) -> None:
        with self._lock:
            self._authorize(client, revision)
            if self.session.has_resources:
                raise ControlError("先完成本轮评分并卸载模型，再切换 checkpoint")
            exact = load_checkpoint_asset(self.registry.paths, project, model, asset)
            from .hard_sft_contract import strategy_for
            strategy = 'rtc_prefix' if project == 'backpack' else strategy_for(exact.model_id)
            preview = inference_preview(self.registry, project, exact, strategy)
            selection = InferenceSelection(project, exact.identity, strategy,
                                           preview["selection_contract_sha256"])
            self.session.select(selection, InferenceCapabilities.from_preview(preview))
            self.asset, self.preview = exact, preview
            self._revision += 1
            self.log(f"已选择 {exact.display_name}")

    def _revalidate(self) -> str:
        old = self.session.selection
        if old is None:
            raise ControlError("请先选择 checkpoint")
        model, asset = old.asset_identity.split("/", 1)
        exact = load_checkpoint_asset(self.registry.paths, old.project_id, model, asset)
        preview = inference_preview(self.registry, old.project_id, exact, old.merge_strategy)
        if preview["selection_contract_sha256"] != old.selection_contract_sha256:
            raise ControlError("checkpoint 或执行配置已变化；请卸载后重新选择")
        self.session.select(old, InferenceCapabilities.from_preview(preview))
        self.asset, self.preview = exact, preview
        return old.selection_contract_sha256

    def action(self, client: str, revision: int, action: str, request_id: str,
               review: dict[str, Any] | None = None, prompts=None) -> None:
        with self._lock:
            if not isinstance(request_id, str) or not 8 <= len(request_id) <= 100:
                raise ControlError("操作缺少唯一请求 ID")
            signature = (client, action, json.dumps({"review": review, "prompts": prompts}, sort_keys=True, allow_nan=False))
            if request_id in self._requests:
                if self._requests[request_id] != signature:
                    raise ControlError("请求 ID 已被另一操作使用")
                return  # A retried Start/Review must never execute twice.
            self._authorize(client, revision)
            s = self.session
            stop_for_restore = action == "restore" and s.client_state is ClientState.RUNNING
            target_selection = None
            if action == "reload_prompts":
                editor = self._prompt_editor(False)
                if not editor or not editor["editable"]:
                    raise ControlError("请先停止 Rollout，等待当前操作完成后再应用提示词")
                values = validate(prompts, count=len(editor["defaults"]))
                self._revalidate()
                if not self.session.capabilities.load_ready:
                    raise ControlError("当前 checkpoint 未通过加载检查")
                self._ensure_adapter()
                target_selection = replace(s.selection,
                    runtime_prompts=() if values == tuple(editor["defaults"]) else values)
                if s.server_state is ServerState.READY:
                    s.begin_unload()
                else:
                    s.select(target_selection, s.capabilities)
                    s.begin_load(s.selection.selection_contract_sha256)
            elif action in {"load", "restore", "start"}:
                if not self.snapshot()["buttons"][action + "_enabled"]:
                    raise ControlError("当前状态不允许此操作；请等待正在执行的操作结束")
                digest = self._revalidate()
                if action in {"load", "restore"}:
                    self._ensure_adapter()
                if action == "load":
                    if s.begin_load(digest) is LoadDisposition.REUSED:
                        self._requests[request_id] = signature
                        return
                elif action == "restore":
                    if stop_for_restore:
                        s.begin_stop()
                    else:
                        s.begin_restore(digest)
                else:
                    if s.pose_restored_selection != s.selection:
                        s.begin_restore(digest)
                    else:
                        s.begin_start(digest)
            elif action == "stop":
                s.begin_stop()
            elif action == "unload":
                s.begin_unload()
            elif action == "review":
                if s.operation is not SessionOperation.REVIEWING:
                    raise ControlError("没有等待评分的测试")
                review = review or {}
                if type(review.get("accepted")) is not bool or type(review.get("success")) is not bool:
                    raise ControlError("请选择测试结果及是否保留数据")
                if not isinstance(review.get("note", ""), str) or len(review.get("note", "")) > 2000:
                    raise ControlError("备注最长 2000 字")
            elif action == "discard":
                if s.operation is not SessionOperation.REVIEWING or s.client_state is not ClientState.STOPPED:
                    raise ControlError("请先停止本轮，等待整理完成后再选择不保存")
                # No review or commit: release the adapter, retaining only existing staging.
                s.finish_review(commit_requested=False)
                s.begin_shutdown()
            elif action == "shutdown":
                s.begin_shutdown()
            else:
                raise ControlError("不支持的操作")
            if self.adapter is None:
                s.fail_operation("没有运行适配器")
                raise ControlError("没有运行适配器")
            self._requests[request_id] = signature
            if len(self._requests) > 2048:
                del self._requests[next(iter(self._requests))]
            self._revision += 1
            self._launch(action, review, stop_for_restore=stop_for_restore, target_selection=target_selection)

    def _launch(self, action: str, review: dict[str, Any] | None = None, *,
                stop_for_restore: bool = False, target_selection=None) -> None:
        selection = self.session.selection
        adapter = self.adapter

        def worker():
            safe = False
            try:
                self.log(f"开始操作：{action}")
                if stop_for_restore:
                    adapter.stop_rollout()
                    with self._lock:
                        self.session.finish_stop(finalize_capture=False)
                        self.session.begin_restore(selection.selection_contract_sha256)
                if action == "reload_prompts":
                    if self.session.operation is SessionOperation.UNLOADING:
                        adapter.unload()
                        with self._lock:
                            self.session.finish_unload()
                            self.session.select(target_selection, self.session.capabilities)
                            self.session.begin_load(target_selection.selection_contract_sha256)
                    adapter.load(target_selection)
                    adapter.transport_preflight(target_selection)
                    with self._lock:
                        self.session.finish_load()
                    self.log("提示词已应用，模型重新加载完成；可开始新一轮")
                elif action == "load":
                    adapter.load(selection)
                    adapter.transport_preflight(selection)
                    with self._lock:
                        self.session.finish_load()
                elif action == "restore":
                    adapter.restore_start_pose(selection)
                    with self._lock:
                        self.session.finish_restore()
                elif action == "start":
                    if self.session.operation is SessionOperation.RESTORING:
                        self.log("先恢复起始位，完成后自动开始新一轮（不录像）")
                        adapter.restore_start_pose(selection)
                        with self._lock:
                            self.session.finish_restore()
                            self.session.begin_start(selection.selection_contract_sha256)
                    adapter.start_rollout(selection, record_capture=False)
                    with self._lock:
                        self.session.finish_start()
                elif action == "stop":
                    adapter.stop_rollout()
                    with self._lock:
                        self.session.finish_stop(finalize_capture=False)
                    self.log("已停止；模型保持加载，可直接再开始。当前模式不录像、不评分。")
                elif action == "review":
                    approved = adapter.review_rollout(
                        accepted=review["accepted"], score=1 if review["success"] else 0,
                        note=review.get("note", ""),
                    )
                    commit = bool(review["accepted"] and approved)
                    with self._lock:
                        self.session.finish_review(commit_requested=commit)
                    if commit:
                        adapter.commit_rollout()
                        with self._lock:
                            self.session.finish_commit()
                elif action in {"unload", "shutdown", "discard"}:
                    cleanup_action = "shutdown" if action == "discard" else action
                    getattr(adapter, cleanup_action)()
                    with self._lock:
                        getattr(self.session, f"finish_{cleanup_action}")()
                        self.adapter = None
                    if action == "discard":
                        self.log("本轮未保存评分、未纳入训练数据；模型已卸载，可重新选择。已有临时录像保留在 staging。")
                self.log(f"操作完成：{action}")
            except Exception as exc:
                from .inference_runtime import HardwareBusyError
                if action in {"load", "unload", "reload_prompts"}:
                    try:
                        adapter.shutdown()
                        safe = True
                    except Exception as cleanup:
                        self.log(f"资源清理失败：{cleanup}")
                with self._lock:
                    if isinstance(exc, HardwareBusyError):
                        self.session.operation = SessionOperation.IDLE
                        self.session.pose_restored_selection = None
                        self.session.last_error = str(exc)
                        self.session.fault_state = FaultState.NONE
                    elif self.session.operation is not SessionOperation.IDLE:
                        if self.session.operation is SessionOperation.UNLOADING and safe:
                            self.session.finish_unload()
                        else:
                            self.session.fail_operation(str(exc), server_state_known_safe=safe)
                    else:
                        self.session.last_error = str(exc)
                    if safe:
                        self.adapter = None
                    self.log(f"操作失败：{action}：{exc}")
            finally:
                with self._lock:
                    self._worker = None
                    self._revision += 1

        self._worker = threading.Thread(target=worker, name=f"web-{action}", daemon=False)
        try:
            self._worker.start()
        except Exception as exc:
            self._worker = None
            self.session.fail_operation(str(exc))
            raise

    def tick(self) -> None:
        """A lost operator connection stops the client, retaining the loaded model."""
        with self._lock:
            if self._closed or self._worker:
                return
            process = getattr(self.adapter, "_client_process", None)
            server = getattr(self.adapter, "_process", None)
            server_exited = server is not None and server.poll() is not None
            if server_exited and self.session.server_state is ServerState.READY:
                self.session.server_state = ServerState.UNKNOWN
                self.session.fault_state = FaultState.LATCHED
                self.session.pose_restored_selection = None
                self.session.last_error = "模型服务已退出；请完成本轮记录后释放运行资源"
                self._revision += 1
                self.log(self.session.last_error)
            if self.session.client_state is not ClientState.RUNNING:
                return
            exited = server_exited or process is not None and process.poll() is not None
            expired = self._clock() - self._heartbeat > self.lease_seconds
            if expired or exited:
                self.log("操作页面断线，自动停止本轮运行" if expired else
                         "运行进程已退出，停止本轮运行")
                self.session.begin_stop()
                self._revision += 1
                self._launch("stop")

    def close(self) -> None:
        with self._lock:
            self._closed = True
            worker = self._worker
        if worker:
            worker.join()
        if self.adapter:
            try:
                if self.session.client_state is not ClientState.STOPPED:
                    self.adapter.stop_rollout()
            finally:
                # Failed capture finalization must not leave an owned model process alive.
                self.adapter.shutdown()


def read_results(registry: Any) -> dict[str, Any]:
    """Read existing immutable reviews; no parallel database or copied videos."""
    rows, errors = [], []
    roots = [registry.paths.contained("state/runtime/rollouts/staging")]
    roots += [registry.paths.contained(Path("data") / p.project_id / "rollouts")
              for p in registry.list_projects(include_disabled=True)]
    for root in roots:
        for path in root.glob("**/review.json"):
            try:
                registry.paths.require_no_symlink_components(path)
                review = json.loads(path.read_text())
                if not isinstance(review, dict):
                    raise ValueError("invalid review object")
                if review.get("kind") != "rollout_review":
                    continue
                row = {key: review.get(key) for key in (
                    "project_id", "model_id", "asset_id", "run_id", "task_type_id",
                    "accepted", "score", "note", "reviewed_at",
                )}
                row["path"] = str(path.parent.relative_to(registry.paths.root))
                row["videos"] = [str(p.relative_to(registry.paths.root))
                                 for p in sorted(path.parent.glob("capture/**/*.mp4"))
                                 if not p.is_symlink()]
                rows.append(row)
            except (OSError, ValueError, PlatformError) as exc:
                errors.append(f"{path.name}: {exc}")
    rows.sort(key=lambda r: r.get("reviewed_at") or "", reverse=True)
    groups: dict[tuple, dict] = {}
    for row in rows:
        key = (row["project_id"], row["model_id"], row["asset_id"])
        group = groups.setdefault(key, {"project": key[0], "model": key[1], "asset": key[2],
                                        "total": 0, "scored": 0, "success": 0})
        group["total"] += 1
        score = row["score"]
        # Historical arbitrary numeric scores must not silently become binary outcomes.
        if type(score) in {int, float} and math.isfinite(score) and score in {0, 1}:
            group["scored"] += 1
            group["success"] += int(score == 1)
    return {"rows": rows, "summary": list(groups.values()), "errors": errors}
