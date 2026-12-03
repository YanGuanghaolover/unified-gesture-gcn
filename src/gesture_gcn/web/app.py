"""FastAPI + WebSocket backend serving real-time UnifiedGestureGCN inference & live training."""

from __future__ import annotations

import asyncio
import logging
import mimetypes
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Ensure ES module (.mjs) and WebAssembly (.wasm) serve with proper MIME types on all platforms
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")

import torch
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from gesture_gcn.config import ExperimentConfig
from gesture_gcn.data.skeleton import get_skeleton_spec
from gesture_gcn.data.synthetic import GESTURE_LABELS, build_synthetic_dataloaders
from gesture_gcn.data.transforms import SkeletonPreprocessor
from gesture_gcn.engine.trainer import Trainer, resolve_device
from gesture_gcn.inference.actions import (
    build_action_event,
    get_actions_schema,
    translate_gesture_event,
)
from gesture_gcn.inference.buffer import SlidingWindowBuffer
from gesture_gcn.inference.events import (
    PRESET_GESTURES,
    ControlConfig,
    EventBroadcaster,
    GestureEventEngine,
)
from gesture_gcn.inference.recognizer import GestureRecognizer
from gesture_gcn.inference.recorder import CustomGestureStore
from gesture_gcn.models.network import UnifiedGestureGCN
from gesture_gcn.overlay import OverlayDisplayConfig, OverlayProcessManager, OverlayStateHub
from gesture_gcn.web.case_store import TeachingCaseStore, build_ai_prompt_template

STATIC_DIR = Path(__file__).resolve().parent / "static"


class RecordSampleRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=48)
    frames: list[list[list[float]]] = Field(..., min_length=4)


class TrainRequest(BaseModel):
    epochs: int = Field(default=18, ge=4, le=100)
    use_shape_branch: bool | None = None


class TriggerActionRequest(BaseModel):
    action: str = Field(..., min_length=1, max_length=48)
    params: dict[str, Any] = Field(default_factory=dict)
    source_gesture: str = Field(default="api_trigger", max_length=64)


class UploadCaseRequest(BaseModel):
    filename: str = Field(default="custom_case.html", max_length=128)
    html: str = Field(..., min_length=16)
    title: str | None = Field(default=None, max_length=64)
    emoji: str | None = Field(default=None, max_length=8)
    grade: str | None = Field(default=None, max_length=32)
    subject: str | None = Field(default=None, max_length=40)
    author: str | None = Field(default=None, max_length=32)
    summary: str | None = Field(default=None, max_length=240)
    engine: str | None = Field(default=None, max_length=24)
    tags: list[str] | str | None = None


class _AppState:
    def __init__(
        self,
        cfg: ExperimentConfig,
        checkpoint_path: Path,
        custom_store_path: Path,
        project_root: Path,
        cases_dir: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.train_device = resolve_device(cfg.device)
        # On Apple Silicon (auto -> mps), run real-time B=1/2 inference on CPU + TorchScript
        # so small ops avoid Metal dispatch overhead and don't contend with browser WebGL HandLandmarker.
        self.device = (
            torch.device("cpu")
            if (cfg.device == "auto" and self.train_device.type == "mps")
            else self.train_device
        )
        self.checkpoint_path = checkpoint_path
        self.spec = get_skeleton_spec(cfg.data.skeleton_type)
        self.store = CustomGestureStore(
            store_path=custom_store_path,
            seq_len=cfg.data.seq_len,
            num_joints=self.spec.num_joints,
        )
        self.recognizer = self._load_or_bootstrap_recognizer()
        # Keep the reported device in sync with the recognizer that actually serves
        # inference (P0-5 latency-based selection may swap a CUDA model for a CPU one).
        self.device = self.recognizer.device
        self.infer_lock = threading.Lock()
        self.train_lock = threading.Lock()
        self.train_progress: dict[str, Any] = {
            "running": False,
            "stage": "idle",
            "progress": 0.0,
            "epoch": 0,
            "total_epochs": 0,
            "train_loss": None,
            "train_acc": None,
            "use_shape_branch": self.recognizer.model.shape_branch is not None,
            "message": "就绪",
            "error": None,
        }
        self.event_engine = GestureEventEngine()
        self.broadcaster = EventBroadcaster()
        self.action_broadcaster = EventBroadcaster()
        self.overlay_hub = OverlayStateHub(
            control_enabled=self.event_engine.config.enabled,
            pc_control_path=project_root / "configs" / "pc_control.yaml",
        )
        self.overlay_broadcaster = EventBroadcaster()
        self.overlay_manager = OverlayProcessManager(project_root)
        self.case_store = TeachingCaseStore(cases_dir or (project_root / "data" / "cases"))

    def set_train_progress(self, **updates: Any) -> None:
        with self.train_lock:
            self.train_progress.update(updates)

    def get_train_progress(self) -> dict[str, Any]:
        with self.train_lock:
            return dict(self.train_progress)

    def _load_or_bootstrap_recognizer(self) -> GestureRecognizer:
        if self.checkpoint_path.exists():
            # P0-5: when device selection is "auto", let measured latency decide.
            recognizer, _ = GestureRecognizer.from_checkpoint(
                self.checkpoint_path,
                self.device,
                pick_device_by_latency=self.cfg.device == "auto",
            )
            return recognizer

        # Bootstrap a ready-to-run checkpoint using the synthetic static+dynamic benchmark
        torch.manual_seed(self.cfg.seed)
        train_loader, val_loader, spec, in_channels = build_synthetic_dataloaders(
            self.cfg.data, seed=self.cfg.seed
        )
        model = UnifiedGestureGCN(cfg=self.cfg.model, spec=spec, in_channels=in_channels)
        trainer = Trainer(model=model, cfg=self.cfg.train, device=self.train_device)
        trainer.fit(train_loader, val_loader)

        preprocessor = SkeletonPreprocessor(
            spec=spec,
            use_bone_fusion=self.cfg.data.use_bone_fusion,
            scale_floor=self.cfg.data.norm_scale_floor,
            use_velocity=self.cfg.data.use_velocity,
        )
        recognizer = GestureRecognizer(
            model=model,
            preprocessor=preprocessor,
            labels=list(GESTURE_LABELS),
            device=self.device,
        )
        if self.cfg.device == "auto" and self.train_device.type == "cuda":
            import copy

            from gesture_gcn.engine.trainer import median_forward_ms

            # P0-5: serve B=1 real-time inference on the fastest device measured
            # through the compiled forward (CUDA can lose to CPU at batch=1).
            seq_len = self.cfg.data.seq_len
            cpu_rec = GestureRecognizer(
                model=copy.deepcopy(model),
                preprocessor=preprocessor,
                labels=list(GESTURE_LABELS),
                device=torch.device("cpu"),
            )
            cpu_rec.compile_for_inference(seq_len)
            recognizer.compile_for_inference(seq_len)
            x0 = torch.zeros(1, in_channels, seq_len, spec.num_joints)
            dr0 = torch.zeros(1, 3, spec.num_joints)
            cpu_ms = median_forward_ms(cpu_rec._forward, x0, dr0)
            train_ms = median_forward_ms(
                recognizer._forward, x0.to(self.train_device), dr0.to(self.train_device)
            )
            if cpu_ms < train_ms:
                recognizer = cpu_rec
        recognizer.compile_for_inference(self.cfg.data.seq_len)
        recognizer.save_checkpoint(self.checkpoint_path, self.cfg.data)
        return recognizer


def create_app(
    config_path: Path | None = None,
    checkpoint_path: Path | None = None,
    custom_store_path: Path | None = None,
    cases_dir: Path | None = None,
) -> FastAPI:
    project_root = Path(__file__).resolve().parents[3]
    cfg = (
        ExperimentConfig.from_yaml(config_path)
        if config_path is not None
        else ExperimentConfig.from_yaml(project_root / "configs" / "default.yaml")
    )
    ckpt = checkpoint_path or (project_root / "checkpoints" / "unified_gesture_gcn.pt")
    store = custom_store_path or (project_root / "data" / "custom_gestures.json")

    state = _AppState(
        cfg=cfg,
        checkpoint_path=ckpt,
        custom_store_path=store,
        project_root=project_root,
        cases_dir=cases_dir,
    )
    app = FastAPI(title="Unified Gesture GCN Live Studio", version="0.1.0")
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "index.html",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/science")
    async def science_lab() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "science_lab.html",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/cases")
    @app.get("/hub")
    async def cases_hub() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "cases_hub.html",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/cases/{case_id}")
    async def serve_uploaded_case(case_id: str) -> FileResponse:
        html_path = state.case_store.get_uploaded_html_path(case_id)
        if html_path is None:
            raise HTTPException(status_code=404, detail="教学案例不存在")
        return FileResponse(
            html_path,
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/cases")
    async def list_cases(q: str = "", engine: str = "", source: str = "") -> dict[str, Any]:
        cases = state.case_store.list_cases(query=q, engine=engine, source=source)
        return {
            "total": len(cases),
            "cases": cases,
        }

    @app.get("/api/cases/prompt-template")
    async def get_case_prompt_template(topic: str = "", grade: str = "小学科学") -> dict[str, Any]:
        return {
            "topic": topic or "小学四年级《简单电路与串并联》",
            "grade": grade or "小学科学",
            "prompt": build_ai_prompt_template(topic=topic, grade=grade),
        }

    @app.post("/api/cases/upload")
    async def upload_case(req: UploadCaseRequest) -> dict[str, Any]:
        overrides = {
            k: v
            for k, v in req.model_dump(exclude={"filename", "html"}).items()
            if v is not None and v != ""
        }
        try:
            record = state.case_store.save_uploaded_case(
                html=req.html,
                filename=req.filename,
                overrides=overrides,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "uploaded": True,
            "case": record,
        }

    @app.delete("/api/cases/{case_id}")
    async def delete_case(case_id: str) -> dict[str, Any]:
        if case_id.startswith("builtin-"):
            raise HTTPException(status_code=400, detail="官方标杆案例不可删除")
        removed = state.case_store.delete_case(case_id)
        if not removed:
            raise HTTPException(status_code=404, detail="未找到可删除的上传案例")
        return {"deleted": True, "id": case_id}

    @app.get("/api/actions")
    async def list_actions() -> dict[str, Any]:
        return {
            **get_actions_schema(),
            "control_enabled": state.event_engine.config.enabled,
            "action_subscribers": state.action_broadcaster.subscriber_count,
        }

    @app.post("/api/actions/trigger")
    async def trigger_action(req: TriggerActionRequest) -> dict[str, Any]:
        action_evt = build_action_event(
            action=req.action,
            params=req.params,
            source_gesture=req.source_gesture,
        )
        await state.action_broadcaster.broadcast(action_evt)
        return {
            "dispatched": True,
            "subscribers": state.action_broadcaster.subscriber_count,
            "event": action_evt,
        }

    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        return {
            "experiment_name": state.cfg.experiment_name,
            "device": str(state.device),
            "skeleton_type": state.spec.name,
            "num_joints": state.spec.num_joints,
            "seq_len": state.cfg.data.seq_len,
            "params_m": round(state.recognizer.model.count_parameters() / 1e6, 3),
            "use_shape_branch": state.recognizer.model.shape_branch is not None,
            "labels": state.recognizer.labels,
            "recorded_counts": state.store.counts(),
            "overlay_running": state.overlay_manager.is_running(),
            "overlay_subscribers": state.overlay_broadcaster.subscriber_count,
            "overlay_display": state.overlay_hub.get_display_config().model_dump(),
            "control": {
                **state.event_engine.config.model_dump(),
                "subscribers": state.broadcaster.subscriber_count,
            },
        }

    @app.get("/api/gestures")
    async def list_gestures() -> dict[str, Any]:
        return {
            "presets": PRESET_GESTURES,
            "active_labels": state.recognizer.labels,
            "recorded_counts": state.store.counts(),
        }

    @app.get("/api/control/config")
    async def get_control_config() -> dict[str, Any]:
        return {
            **state.event_engine.config.model_dump(),
            "subscribers": state.broadcaster.subscriber_count,
        }

    @app.post("/api/control/config")
    async def update_control_config(cfg_req: ControlConfig) -> dict[str, Any]:
        updated = state.event_engine.update_config(cfg_req)
        payload = {
            **updated.model_dump(),
            "subscribers": state.broadcaster.subscriber_count,
        }
        await state.broadcaster.broadcast({"event": "config_updated", "config": updated.model_dump()})
        await state.action_broadcaster.broadcast(
            {"event": "config_updated", "config": updated.model_dump()}
        )
        snap = state.overlay_hub.set_control_enabled(updated.enabled)
        await state.overlay_broadcaster.broadcast(snap)
        return payload

    def _resolve_local_overlay_ws_url(request: Request) -> str:
        port = request.url.port
        if port is None:
            host_hdr = request.headers.get("host", "127.0.0.1:8000")
            port = int(host_hdr.rsplit(":", 1)[1]) if ":" in host_hdr else 8000
        return f"ws://127.0.0.1:{port}/ws/overlay"

    @app.get("/api/overlay/status")
    async def overlay_status() -> dict[str, Any]:
        return {
            "running": state.overlay_manager.is_running(),
            "subscribers": state.overlay_broadcaster.subscriber_count,
            "display": state.overlay_hub.get_display_config().model_dump(),
            "state": state.overlay_hub.snapshot(),
        }

    @app.get("/api/overlay/display")
    async def get_overlay_display() -> dict[str, Any]:
        return state.overlay_hub.get_display_config().model_dump()

    @app.post("/api/overlay/display")
    async def update_overlay_display(cfg_req: OverlayDisplayConfig) -> dict[str, Any]:
        snap = state.overlay_hub.set_display_config(cfg_req)
        await state.overlay_broadcaster.broadcast(snap)
        return snap["display"]

    @app.post("/api/overlay/toggle")
    async def toggle_overlay(request: Request) -> dict[str, Any]:
        ws_url = _resolve_local_overlay_ws_url(request)
        try:
            res = state.overlay_manager.toggle(ws_url)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {**res, "subscribers": state.overlay_broadcaster.subscriber_count}

    @app.post("/api/overlay/stop")
    async def stop_overlay() -> dict[str, Any]:
        res = state.overlay_manager.stop()
        return {**res, "subscribers": state.overlay_broadcaster.subscriber_count}

    @app.websocket("/ws/overlay")
    async def ws_overlay(websocket: WebSocket) -> None:
        """Continuous ~26 FPS dual-hand state stream for the floating circular orb overlay."""
        await state.overlay_broadcaster.connect(websocket)
        try:
            await websocket.send_json(state.overlay_hub.snapshot())
            while True:
                msg = await websocket.receive_json()
                act = msg.get("action")
                if act == "ping":
                    await websocket.send_json({"event": "pong"})
                elif act == "toggle_control":
                    cur = state.event_engine.config.model_copy()
                    cur.enabled = not cur.enabled
                    updated = state.event_engine.update_config(cur)
                    await state.broadcaster.broadcast(
                        {"event": "config_updated", "config": updated.model_dump()}
                    )
                    await state.action_broadcaster.broadcast(
                        {"event": "config_updated", "config": updated.model_dump()}
                    )
                    snap = state.overlay_hub.set_control_enabled(updated.enabled)
                    await state.overlay_broadcaster.broadcast(snap)
                elif act == "toggle_display":
                    field = str(msg.get("field", ""))
                    snap = state.overlay_hub.toggle_display_field(field)
                    await state.overlay_broadcaster.broadcast(snap)
        except WebSocketDisconnect:
            return
        finally:
            state.overlay_broadcaster.disconnect(websocket)

    @app.websocket("/ws/events")
    async def ws_events(websocket: WebSocket) -> None:
        """Public event stream API for decoupled OS controllers (e.g. Windows pc_controller.py)."""
        await state.broadcaster.connect(websocket)
        try:
            await websocket.send_json(
                {
                    "event": "connected",
                    "labels": state.recognizer.labels,
                    "config": state.event_engine.config.model_dump(),
                }
            )
            while True:
                msg = await websocket.receive_json()
                if msg.get("action") == "ping":
                    await websocket.send_json({"event": "pong"})
        except WebSocketDisconnect:
            return
        finally:
            state.broadcaster.disconnect(websocket)

    @app.websocket("/ws/actions")
    async def ws_actions(websocket: WebSocket) -> None:
        """Abstracted semantic interaction action stream for HTML scenes & third-party apps."""
        await state.action_broadcaster.connect(websocket)
        try:
            await websocket.send_json(
                {
                    "event": "connected",
                    "labels": state.recognizer.labels,
                    "config": state.event_engine.config.model_dump(),
                    "schema": get_actions_schema(),
                }
            )
            while True:
                msg = await websocket.receive_json()
                if msg.get("action") == "ping":
                    await websocket.send_json({"event": "pong"})
        except WebSocketDisconnect:
            return
        finally:
            state.action_broadcaster.disconnect(websocket)

    @app.post("/api/samples")
    async def add_sample(req: RecordSampleRequest) -> dict[str, Any]:
        try:
            count = state.store.add_clip(req.label, req.frames)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "label": req.label,
            "count": count,
            "recorded_counts": state.store.counts(),
        }

    @app.delete("/api/samples")
    async def clear_samples() -> dict[str, Any]:
        state.store.clear()
        return {"recorded_counts": {}}

    @app.delete("/api/samples/{label}")
    async def delete_label_samples(label: str) -> dict[str, Any]:
        state.store.delete_label(label)
        return {"deleted": label, "recorded_counts": state.store.counts()}

    @app.get("/api/train/progress")
    async def train_progress() -> dict[str, Any]:
        return state.get_train_progress()

    @app.post("/api/train")
    async def train_custom(req: TrainRequest) -> dict[str, Any]:
        with state.train_lock:
            if state.train_progress.get("running"):
                raise HTTPException(status_code=409, detail="当前已有训练任务正在进行，请稍候。")
            use_shape = (
                state.cfg.model.use_shape_branch
                if req.use_shape_branch is None
                else bool(req.use_shape_branch)
            )
            state.train_progress.update(
                {
                    "running": True,
                    "stage": "preparing",
                    "progress": 0.02,
                    "epoch": 0,
                    "total_epochs": req.epochs,
                    "train_loss": None,
                    "train_acc": None,
                    "use_shape_branch": use_shape,
                    "message": "正在初始化训练任务...",
                    "error": None,
                }
            )

        train_model_cfg = state.cfg.model.model_copy(update={"use_shape_branch": use_shape})
        try:
            # Drain any in-flight inference call before training starts (prevents MPS Metal thread contention)
            with state.infer_lock:
                pass
            model, labels, train_acc = await asyncio.to_thread(
                state.store.train_model,
                base_model_cfg=train_model_cfg,
                data_cfg=state.cfg.data,
                spec=state.spec,
                device=state.train_device,
                epochs=req.epochs,
                on_progress=lambda payload: state.set_train_progress(**payload),
            )

            state.set_train_progress(
                stage="compiling",
                progress=0.95,
                message="正在编译 TorchScript 加速引擎并保存权重...",
            )
            preprocessor = SkeletonPreprocessor(
                spec=state.spec,
                use_bone_fusion=state.cfg.data.use_bone_fusion,
                scale_floor=state.cfg.data.norm_scale_floor,
                use_velocity=state.cfg.data.use_velocity,
            )
            new_recognizer = GestureRecognizer(
                model=model,
                preprocessor=preprocessor,
                labels=labels,
                device=state.device,
            )
            await asyncio.to_thread(new_recognizer.compile_for_inference, state.cfg.data.seq_len)
            await asyncio.to_thread(new_recognizer.save_checkpoint, state.checkpoint_path, state.cfg.data)
            with state.infer_lock:
                state.recognizer = new_recognizer
        except ValueError as exc:
            state.set_train_progress(
                running=False,
                stage="error",
                message=f"训练失败: {exc}",
                error=str(exc),
            )
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Online training failed")
            state.set_train_progress(
                running=False,
                stage="error",
                message=f"训练异常: {type(exc).__name__}: {exc}",
                error=f"{type(exc).__name__}: {exc}",
            )
            raise HTTPException(
                status_code=500,
                detail=f"{type(exc).__name__}: {exc}",
            ) from exc

        state.set_train_progress(
            running=False,
            stage="done",
            progress=1.0,
            epoch=req.epochs,
            total_epochs=req.epochs,
            train_acc=round(train_acc, 4),
            use_shape_branch=use_shape,
            message=f"训练完成并已热加载！（训练集准确率 {train_acc * 100:.1f}%）",
            error=None,
        )
        return {
            "labels": labels,
            "train_acc": round(train_acc, 4),
            "params_m": round(model.count_parameters() / 1e6, 3),
            "use_shape_branch": use_shape,
        }

    def _run_predict_batch(seqs_by_key: dict[str, torch.Tensor]) -> dict[str, Any]:
        with state.infer_lock:
            return state.recognizer.predict_batch(seqs_by_key)

    @app.websocket("/ws/predict")
    async def ws_predict(websocket: WebSocket) -> None:
        await websocket.accept()
        conn_id = id(websocket)
        hands = ("Left", "Right")
        bufs: dict[str, SlidingWindowBuffer] = {
            hand: SlidingWindowBuffer(
                seq_len=state.cfg.data.seq_len,
                num_joints=state.spec.num_joints,
            )
            for hand in hands
        }

        def hand_key(hand: str) -> str:
            return f"{conn_id}:{hand}"

        was_two_hand_zoom = False

        def reset_hand(hand: str | None) -> None:
            nonlocal was_two_hand_zoom
            targets = hands if hand is None else (hand,)
            was_two_hand_zoom = False
            with state.infer_lock:
                for name in targets:
                    if name in bufs:
                        bufs[name].clear()
                        state.recognizer.reset_smoothing(hand_key(name))
                    state.event_engine.reset(name)

        def serialize_pred(
            hand: str,
            pred: Any,
            triggered_event: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            out: dict[str, Any] = {
                "hand": hand,
                "label": pred.label,
                "confidence": round(pred.confidence, 4),
                "probabilities": pred.probabilities,
                "motion_energy": pred.motion_energy,
                "is_dynamic": pred.is_dynamic,
                "latency_ms": pred.latency_ms,
                "buffer_fill": len(bufs[hand]) / bufs[hand].seq_len,
            }
            if triggered_event is not None:
                out["triggered_event"] = triggered_event
            return out

        try:
            while True:
                msg = await websocket.receive_json()
                action = msg.get("action")
                if action == "reset":
                    reset_hand(msg.get("hand"))
                    snap = state.overlay_hub.reset(msg.get("hand"))
                    await state.overlay_broadcaster.broadcast(snap)
                    await websocket.send_json({"status": "reset", "hand": msg.get("hand")})
                    continue

                if action == "hands_idle":
                    snap = state.overlay_hub.reset(msg.get("hand"))
                    await state.overlay_broadcaster.broadcast(snap)
                    await websocket.send_json({"status": "hands_idle", "hand": msg.get("hand")})
                    continue

                # Avoid concurrent PyTorch MPS/Metal thread contention while online training is running
                if state.device.type == "mps" and state.train_progress.get("running"):
                    await websocket.send_json({"status": "training"})
                    continue

                # Preferred batched protocol: {"hands": {"Left": [[...]], "Right": [[...]]}}
                hands_payload = msg.get("hands")
                if isinstance(hands_payload, dict) and hands_payload:
                    seqs_by_key: dict[str, torch.Tensor] = {}
                    key_to_hand: dict[str, str] = {}
                    landmarks_by_hand: dict[str, list[list[float]]] = {}
                    try:
                        # Process Left before Right so optional Left-hand safety lock sees fresh Left state
                        ordered_items = sorted(
                            hands_payload.items(),
                            key=lambda kv: 0 if kv[0] == "Left" else 1,
                        )
                        for raw_hand, lms in ordered_items:
                            if not lms:
                                continue
                            hand = "Left" if raw_hand == "Left" else "Right"
                            bufs[hand].push(lms)
                            k = hand_key(hand)
                            seqs_by_key[k] = bufs[hand].get_sequence()
                            key_to_hand[k] = hand
                            landmarks_by_hand[hand] = lms
                    except ValueError as exc:
                        await websocket.send_json({"error": str(exc)})
                        continue

                    if not seqs_by_key:
                        continue

                    preds = await asyncio.to_thread(_run_predict_batch, seqs_by_key)
                    results: dict[str, Any] = {}
                    fired_events: list[dict[str, Any]] = []

                    # Plan A: Two-hand continuous step zoom (overrides single-hand swipes while active)
                    suppress_single = False
                    zoom_evt: dict[str, Any] | None = None
                    zoom_ui: dict[str, Any] = {"active": False}
                    if "Left" in landmarks_by_hand and "Right" in landmarks_by_hand:
                        suppress_single, zoom_evt, zoom_ui = state.event_engine.process_two_hand_zoom(
                            landmarks_by_hand["Left"],
                            landmarks_by_hand["Right"],
                            preds[hand_key("Left")],
                            preds[hand_key("Right")],
                        )
                    else:
                        state.event_engine.reset_two_hand_zoom()

                    if was_two_hand_zoom and not suppress_single:
                        # Trim residual zoom spread/pinch motion from buffers so releasing one hand
                        # never fires an accidental single-hand left/right swipe.
                        for h_name in hands:
                            bufs[h_name].truncate(keep_last=3)
                            with state.infer_lock:
                                state.recognizer.reset_smoothing(hand_key(h_name))
                    was_two_hand_zoom = suppress_single

                    if zoom_evt is not None:
                        fired_events.append(zoom_evt)

                    for k, pred in preds.items():
                        hand = key_to_hand[k]
                        evt = None if suppress_single else state.event_engine.process(hand, pred)
                        if evt is not None:
                            fired_events.append(evt)
                        results[hand] = serialize_pred(hand, pred, triggered_event=evt)
                        if evt is not None and evt.get("is_dynamic"):
                            # Clear old gesture tail so consecutive actions start from a clean 3-frame anchor
                            bufs[hand].truncate(keep_last=3)
                            with state.infer_lock:
                                state.recognizer.reset_smoothing(k, keep_swipe_guard=True)

                    for evt in fired_events:
                        await state.broadcaster.broadcast(evt)
                        action_evt = translate_gesture_event(evt)
                        if action_evt is not None:
                            await state.action_broadcaster.broadcast(action_evt)

                    overlay_snap = state.overlay_hub.update_frame(
                        results_by_hand=results,
                        control_enabled=state.event_engine.config.enabled,
                        require_left_lock=state.event_engine.config.require_left_lock,
                        lock_gesture=state.event_engine.config.lock_gesture,
                        two_hand_zoom=zoom_ui,
                        two_hand_event=zoom_evt,
                    )
                    await state.overlay_broadcaster.broadcast(overlay_snap)

                    resp: dict[str, Any] = {
                        "results": results,
                        "subscribers": state.broadcaster.subscriber_count,
                        "control_enabled": state.event_engine.config.enabled,
                        "overlay_display": state.overlay_hub.get_display_config().model_dump(),
                        "overlay_running": (
                            state.overlay_manager.is_running()
                            or state.overlay_broadcaster.subscriber_count > 0
                        ),
                        "two_hand_zoom": zoom_ui,
                    }
                    if zoom_evt is not None:
                        resp["triggered_event"] = zoom_evt
                    await websocket.send_json(resp)
                    continue

                # Backwards-compatible single-hand protocol: {"landmarks": [[...]], "hand": "Right"}
                landmarks = msg.get("landmarks")
                if not landmarks:
                    continue

                state.event_engine.reset_two_hand_zoom()
                if was_two_hand_zoom:
                    for h_name in hands:
                        bufs[h_name].truncate(keep_last=3)
                        with state.infer_lock:
                            state.recognizer.reset_smoothing(hand_key(h_name))
                    was_two_hand_zoom = False

                hand = "Left" if msg.get("hand") == "Left" else "Right"
                try:
                    bufs[hand].push(landmarks)
                    k = hand_key(hand)
                    preds = await asyncio.to_thread(_run_predict_batch, {k: bufs[hand].get_sequence()})
                except ValueError as exc:
                    await websocket.send_json({"error": str(exc), "hand": hand})
                    continue

                evt = state.event_engine.process(hand, preds[k])
                if evt is not None:
                    await state.broadcaster.broadcast(evt)
                    action_evt = translate_gesture_event(evt)
                    if action_evt is not None:
                        await state.action_broadcaster.broadcast(action_evt)
                payload = serialize_pred(hand, preds[k], triggered_event=evt)
                overlay_snap = state.overlay_hub.update_frame(
                    results_by_hand={hand: payload},
                    control_enabled=state.event_engine.config.enabled,
                    require_left_lock=state.event_engine.config.require_left_lock,
                    lock_gesture=state.event_engine.config.lock_gesture,
                )
                await state.overlay_broadcaster.broadcast(overlay_snap)
                if evt is not None and evt.get("is_dynamic"):
                    bufs[hand].truncate(keep_last=3)
                    with state.infer_lock:
                        state.recognizer.reset_smoothing(k, keep_swipe_guard=True)
                await websocket.send_json(payload)
        except WebSocketDisconnect:
            return
        finally:
            reset_hand(None)
            snap = state.overlay_hub.reset(None)
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(state.overlay_broadcaster.broadcast(snap))
            except RuntimeError:
                logger.debug("Event loop closed before overlay reset broadcast")

    return app
