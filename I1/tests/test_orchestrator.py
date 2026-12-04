"""
test_orchestrator.py — Testes do orquestrador FIFO multi-aplicação do I1 (T4 / Jetson).
Cobre mapeamento equipe->artefato->vídeo, parsing de comandos Kafka, fila FIFO,
garantia de release() antes do próximo load(), HEARTBEAT/TTL, STOP e preempção force=true.
"""

from __future__ import annotations

from datetime import datetime
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock
from typing import Any, Iterator

import cv2
import numpy as np

I1_ROOT = Path(__file__).resolve().parent.parent
if str(I1_ROOT) not in sys.path:
    sys.path.insert(0, str(I1_ROOT))

from detector.config import AppConfig
from detector.contracts import EngineInfo, Frame, InferenceMetrics, P2ExecutionError, RawDetection
from detector.inference import (
    NativeP2Backend,
    P2InferenceClient,
    _decode_yolo_raw_output,
    _letterbox_bgr,
)
from detector.ingestion import OpenCVFrameSource, P4GStreamerShmSource
from detector.orchestrator import (
    ARTIFACTS_ROOT,
    ControlCommand,
    FifoInferenceOrchestrator,
    PrefetchedFrameIterator,
    QueuedJob,
    build_app_config_for_profile,
    parse_control_command,
    resolve_app_profile,
    resolve_squad_video_source,
)

HAS_JSONSCHEMA = importlib.util.find_spec("jsonschema") is not None


class FakeCommandSource:
    """Entrega lotes pré-programados de comandos a cada chamada de poll()."""

    def __init__(self, batches: list[list[ControlCommand]] | None = None) -> None:
        self.batches = list(batches or [])

    def push(self, *commands: ControlCommand) -> None:
        self.batches.append(list(commands))

    def poll(self, timeout_s: float = 0.0) -> list[ControlCommand]:
        if self.batches:
            return self.batches.pop(0)
        return []


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class RecordingPublisher:
    def __init__(self) -> None:
        self.published_messages: list[dict[str, Any]] = []
        self.flush_calls = 0

    def publish(self, envelope: Any) -> dict[str, Any]:
        msg = envelope.to_dict() if hasattr(envelope, "to_dict") else dict(envelope)
        self.published_messages.append(msg)
        return msg

    def flush(self, timeout: float = 3.0) -> int:
        self.flush_calls += 1
        return 0


class LifecycleTrackingP2Backend:
    """Garante e registra que apenas 1 engine fica carregada por vez (release antes de load)."""

    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []
        self.active_engine: str | None = None
        self._handles: dict[int, str] = {}
        self._counter = 0

    def load(self, engine_ref: str, options: dict[str, Any] | None = None) -> int:
        if self.active_engine is not None:
            raise AssertionError(
                f"Violação de exclusividade P2: tentou load({engine_ref}) com {self.active_engine} ativo"
            )
        self.active_engine = engine_ref
        self.events.append(("load", engine_ref))
        self._counter += 1
        self._handles[self._counter] = engine_ref
        return self._counter

    def info(self, handle: int) -> EngineInfo:
        engine_ref = self._handles[handle]
        size = 1280 if "sports" in engine_ref else 640
        return EngineInfo(
            engine_version=f"{engine_ref}-fp16",
            input_shape=[1, 3, size, size],
            output_shape=[1, 8, 8400],
            precision="FP16",
            max_batch=1,
        )

    def infer(self, handle: int, input_tensor: np.ndarray) -> tuple[list[RawDetection], InferenceMetrics]:
        if self._handles.get(handle) != self.active_engine:
            raise AssertionError("Handle inválido ou já liberado durante infer().")
        return [RawDetection(bbox=(10.0, 10.0, 50.0, 50.0), class_id=0, confidence=0.95)], InferenceMetrics(
            latency_ms=4.5,
            gpu_memory_mb=180.0,
        )

    def release(self, handle: int) -> None:
        engine_ref = self._handles.pop(handle, None)
        if engine_ref is not None:
            self.events.append(("release", engine_ref))
            if self.active_engine == engine_ref:
                self.active_engine = None


class TestOrchestratorRoutingAndCommands(unittest.TestCase):
    def test_all_squads_and_aliases_resolve_to_valid_artifacts(self) -> None:
        expected = [
            ("INV1", "A4", "app-sports-1.2.0", None),
            ("inv-1", "A4", "app-sports-1.2.0", None),
            ("A4", "A4", "app-sports-1.2.0", None),
            ("VER1", "A1", "app-industry-1.1.0", None),
            ("VER3", "A5", "app-epi-1.0.0", None),
            ("VER5", "A8", "app-plates-1.0.0", None),
            ("VER6", "A3", "app-epi-1.0.0", ("pessoa",)),
        ]
        for alias, exp_app, exp_engine, exp_classes in expected:
            with self.subTest(alias=alias):
                profile = resolve_app_profile(alias)
                self.assertEqual(profile.app_id, exp_app)
                self.assertEqual(profile.engine_ref, exp_engine)
                self.assertEqual(profile.enabled_classes, exp_classes)
                self.assertTrue(profile.metadata_path(ARTIFACTS_ROOT).is_file())
                self.assertTrue(profile.onnx_path(ARTIFACTS_ROOT).is_file())

                cfg, imgsz = build_app_config_for_profile(
                    profile,
                    backend_mode="p2",
                    source_id=profile.squad,
                    session_id="9c2a1f3e-4d5b-4c6a-9e8f-0a1b2c3d4e5f",
                )
                self.assertEqual(cfg.engine_ref, exp_engine)
                self.assertEqual(imgsz, 1280 if profile.squad == "INV1" else 640)

    def test_parse_control_command_simple_and_cmd_envelope(self) -> None:
        cmd1 = parse_control_command('{"action": "start", "squad": "INV1"}')
        self.assertEqual(cmd1.action, "START")
        self.assertEqual(cmd1.profile.squad, "INV1")
        self.assertEqual(cmd1.ttl_seconds, 60.0)
        self.assertFalse(cmd1.force)

        cmd2 = parse_control_command(
            json.dumps(
                {
                    "schema": "ods.i1.command",
                    "message_type": "command",
                    "producer": "VER5",
                    "target": "I1",
                    "payload": {
                        "action": "START",
                        "ttl_seconds": 30,
                        "max_frames": 150,
                        "force": True,
                    },
                }
            )
        )
        self.assertEqual(cmd2.action, "START")
        self.assertEqual(cmd2.profile.squad, "VER5")
        self.assertEqual(cmd2.ttl_seconds, 30.0)
        self.assertEqual(cmd2.max_frames, 150)
        self.assertTrue(cmd2.force)

        cmd3 = parse_control_command({"action": "HEARTBEAT", "app_id": "A1", "ttl_seconds": 45})
        self.assertEqual(cmd3.action, "HEARTBEAT")
        self.assertEqual(cmd3.profile.squad, "VER1")

        for bad in (
            "{}",
            '{"action": "PAUSE", "squad": "INV1"}',
            '{"action": "START"}',
            '{"action": "START", "squad": "DESCONHECIDA"}',
            '{"action": "START", "squad": "INV1", "session_id": "not-a-uuid"}',
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_control_command(bad)

    def test_resolve_squad_video_source_finds_mp4_and_shm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            videos_dir = Path(tmp)
            inv1_mp4 = videos_dir / "INV1.mp4"
            ver5_mp4 = videos_dir / "ver-5.mp4"
            ver3_dir = videos_dir / "VER3"
            ver3_dir.mkdir()
            ver3_mp4 = ver3_dir / "epi_sample.mp4"
            for p in (inv1_mp4, ver5_mp4, ver3_mp4):
                p.write_bytes(b"")

            src_inv1 = resolve_squad_video_source(resolve_app_profile("INV1"), videos_dir=videos_dir)
            self.assertIsInstance(src_inv1, OpenCVFrameSource)
            self.assertEqual(src_inv1.uri, str(inv1_mp4))
            self.assertEqual(src_inv1.source_id, "INV1")

            src_ver5 = resolve_squad_video_source(resolve_app_profile("VER5"), videos_dir=videos_dir)
            self.assertIsInstance(src_ver5, OpenCVFrameSource)
            self.assertEqual(src_ver5.uri, str(ver5_mp4))

            src_ver3 = resolve_squad_video_source(resolve_app_profile("VER3"), videos_dir=videos_dir)
            self.assertIsInstance(src_ver3, OpenCVFrameSource)
            self.assertEqual(src_ver3.uri, str(ver3_mp4))

            shm_src = resolve_squad_video_source(
                resolve_app_profile("VER5"),
                videos_dir=videos_dir,
                explicit_source="video",
            )
            self.assertIsInstance(shm_src, P4GStreamerShmSource)
            self.assertEqual(shm_src.shm_socket_path, "/tmp/p4_file_shm")

            fallback_src = resolve_squad_video_source(
                resolve_app_profile("INV1"),
                videos_dir=videos_dir / "inexistente",
                allow_fixtures_fallback=True,
            )
            self.assertIsInstance(fallback_src, OpenCVFrameSource)
            self.assertEqual(fallback_src.source_id, "INV1")
            self.assertTrue(Path(str(fallback_src.uri)).is_dir())

    def test_demo_kafka_bus_command_builder_and_formatter(self) -> None:
        from demo_kafka_bus import build_command_payload, format_detection_summary

        payload = build_command_payload(squad="INV1", action="START", max_frames=5, force=True)
        self.assertEqual(payload, {"action": "START", "squad": "INV1", "max_frames": 5, "force": True})

        summary = format_detection_summary(
            {
                "source_id": "VER5",
                "artifact_version": "app-plates-1.0.0",
                "sequence": 0,
                "payload": {
                    "frame_index": 0,
                    "detections": [
                        {"class": "placa_1L_BR", "confidence": 0.91, "bbox": [10, 20, 100, 60]}
                    ],
                },
            }
        )
        self.assertIn("VER5", summary)
        self.assertIn("placa_1L_BR(0.91)@[10, 20, 100, 60]", summary)

    def test_compute_benchmark_metrics_and_report(self) -> None:
        from demo_kafka_bus import compute_benchmark_metrics, format_benchmark_report

        messages = [
            {
                "source_id": "INV1",
                "artifact_version": "app-sports-1.2.0-fp16",
                "sequence": 0,
                "captured_at": "2026-12-03T18:00:00.000Z",
                "published_at": "2026-12-03T18:00:00.100Z",
                "payload": {"frame_index": 0, "detections": []},
            },
            {
                "source_id": "INV1",
                "artifact_version": "app-sports-1.2.0-fp16",
                "sequence": 1,
                "captured_at": "2026-12-03T18:00:00.120Z",
                "published_at": "2026-12-03T18:00:00.140Z",
                "payload": {"frame_index": 1, "detections": [{"class": "bola", "confidence": 0.8}]},
            },
            {
                "source_id": "INV1",
                "artifact_version": "app-sports-1.2.0-fp16",
                "sequence": 3,
                "captured_at": "2026-12-03T18:00:00.160Z",
                "published_at": "2026-12-03T18:00:00.190Z",
                "payload": {
                    "frame_index": 3,
                    "detections": [
                        {"class": "bola", "confidence": 0.9},
                        {"class": "pessoa", "confidence": 0.85},
                    ],
                },
            },
            {
                "source_id": "INV1",
                "artifact_version": "app-sports-1.2.0-fp16",
                "sequence": 4,
                "captured_at": "2026-12-03T18:00:00.200Z",
                "published_at": "2026-12-03T18:00:00.240Z",
                "payload": {"frame_index": 4, "detections": []},
            },
        ]
        recv_times = [10.0, 10.04, 10.09, 10.14]
        metrics = compute_benchmark_metrics(messages, recv_times)

        self.assertEqual(metrics["frames_received"], 4)
        self.assertEqual(metrics["artifact_version"], "app-sports-1.2.0-fp16")
        self.assertEqual(metrics["sequence_gaps"], 1)
        self.assertEqual(metrics["frames_with_detections"], 2)
        self.assertEqual(metrics["total_detections"], 3)
        self.assertAlmostEqual(metrics["latency_avg_ms"], 47.5, places=2)
        self.assertAlmostEqual(metrics["latency_p50_ms"], 40.0, places=2)
        self.assertAlmostEqual(metrics["latency_p95_ms"], 100.0, places=2)
        self.assertAlmostEqual(metrics["latency_max_ms"], 100.0, places=2)
        self.assertAlmostEqual(metrics["published_fps"], 3.0 / 0.14, places=2)
        self.assertAlmostEqual(metrics["steady_fps"], 20.0, places=2)
        self.assertAlmostEqual(metrics["consumer_fps"], 3.0 / 0.14, places=2)

        report = format_benchmark_report("INV1", metrics)
        self.assertIn("RESULTADO BENCHMARK I1 (INV1)", report)
        self.assertIn("app-sports-1.2.0-fp16", report)
        self.assertIn("20.00 FPS", report)
        self.assertIn("lacunas de seq: 1", report)

        empty_metrics = compute_benchmark_metrics([], [])
        self.assertEqual(empty_metrics["frames_received"], 0)
        self.assertIsNone(empty_metrics["published_fps"])
        self.assertIn("n/d", format_benchmark_report("INV1", empty_metrics))


class TestFifoOrchestratorScheduling(unittest.TestCase):
    def test_fifo_queue_deduplicates_and_runs_sequentially_releasing_before_next_load(self) -> None:
        clock = FakeClock()
        cmds = FakeCommandSource()
        pub = RecordingPublisher()
        events: list[tuple[str, str]] = []
        active_model: list[str] = []

        def fake_runner(job: QueuedJob, should_abort: Any) -> int:
            assert not active_model, f"Outro modelo ainda estava carregado: {active_model}"
            active_model.append(job.profile.engine_ref)
            events.append(("load", job.profile.engine_ref))
            frames = 0
            try:
                # Durante o 1o frame do INV1, VER5 pede START duas vezes e VER1 pede START uma vez
                if job.profile.squad == "INV1":
                    cmds.push(
                        parse_control_command({"action": "START", "squad": "VER5"}),
                        parse_control_command({"action": "START", "squad": "VER5"}),
                        parse_control_command({"action": "START", "squad": "VER1"}),
                    )
                for _ in range(3):
                    if should_abort():
                        break
                    frames += 1
            finally:
                active_model.pop()
                events.append(("release", job.profile.engine_ref))
            return frames

        orch = FifoInferenceOrchestrator(
            command_source=cmds,
            publisher=pub,
            clock=clock,
            job_runner=fake_runner,
        )
        cmds.push(parse_control_command({"action": "START", "squad": "INV1"}))

        # Executa os 3 jobs na ordem FIFO: INV1 -> VER5 -> VER1
        for _ in range(3):
            summary = orch.step(wait_when_idle=False)
            self.assertIsNotNone(summary)

        self.assertIsNone(orch.step(wait_when_idle=False))
        self.assertEqual(
            [(s.squad, s.engine_ref, s.frames_published) for s in orch.completed_jobs],
            [
                ("INV1", "app-sports-1.2.0", 3),
                ("VER5", "app-plates-1.0.0", 3),
                ("VER1", "app-industry-1.1.0", 3),
            ],
        )
        self.assertEqual(
            events,
            [
                ("load", "app-sports-1.2.0"),
                ("release", "app-sports-1.2.0"),
                ("load", "app-plates-1.0.0"),
                ("release", "app-plates-1.0.0"),
                ("load", "app-industry-1.1.0"),
                ("release", "app-industry-1.1.0"),
            ],
        )
        self.assertEqual(pub.flush_calls, 3)

    def test_heartbeat_ttl_expiry_stop_and_force_preemption(self) -> None:
        clock = FakeClock(start=0.0)
        cmds = FakeCommandSource()
        pub = RecordingPublisher()

        def ttl_runner(job: QueuedJob, should_abort: Any) -> int:
            frames = 0
            # Frame 1: recebe HEARTBEAT renovando TTL=+10s no t=8s
            if job.profile.squad == "INV1":
                clock.advance(8.0)
                cmds.push(parse_control_command({"action": "HEARTBEAT", "squad": "INV1", "ttl_seconds": 10.0}))
                if not should_abort():
                    frames += 1
                # Avança para t=12s (ainda válido até t=18s por causa do heartbeat!)
                clock.advance(4.0)
                if not should_abort():
                    frames += 1
                # Avança para t=19s -> TTL expira!
                clock.advance(7.0)
                should_abort()
                return frames

            # VER5 será interrompido por STOP; VER3 será preemptado por force=true de VER1
            if job.profile.squad == "VER5":
                if not should_abort():
                    frames += 1
                cmds.push(parse_control_command({"action": "STOP", "squad": "VER5"}))
                should_abort()
                return frames

            if job.profile.squad == "VER3":
                if not should_abort():
                    frames += 1
                cmds.push(parse_control_command({"action": "START", "squad": "VER1", "force": True}))
                should_abort()
                return frames

            return 1

        orch = FifoInferenceOrchestrator(
            command_source=cmds,
            publisher=pub,
            clock=clock,
            job_runner=ttl_runner,
        )
        cmds.push(
            parse_control_command({"action": "START", "squad": "INV1", "ttl_seconds": 10.0}),
            parse_control_command({"action": "START", "squad": "VER5"}),
            parse_control_command({"action": "START", "squad": "VER3"}),
        )

        for _ in range(4):
            orch.step(wait_when_idle=False)

        self.assertEqual(
            [(s.squad, s.reason, s.frames_published) for s in orch.completed_jobs],
            [
                ("INV1", "ttl_expired", 2),
                ("VER5", "stopped_by_command", 1),
                ("VER3", "preempted_by:VER1", 1),
                ("VER1", "source_completed", 1),
            ],
        )


def _reference_letterbox_bgr(image_bgr: np.ndarray, size: int) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    scale = min(size / h, size / w)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (size - nw) / 2.0, (size - nh) / 2.0
    top, left = round(pad_y - 0.1), round(pad_x - 0.1)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top : top + nh, left : left + nw] = resized.astype(np.uint8)
    return np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[np.newaxis], dtype=np.float32) / np.float32(255.0)


class TestOptimizationAndPrefetch(unittest.TestCase):
    def test_letterbox_blob_matches_reference_for_640_and_1280(self) -> None:
        rng = np.random.default_rng(42)
        img = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
        for size in (640, 1280):
            with self.subTest(size=size):
                boxed = _letterbox_bgr(img, size=size)
                ref = _reference_letterbox_bgr(img, size=size)
                self.assertEqual(boxed.tensor.shape, (1, 3, size, size))
                self.assertEqual(boxed.tensor.dtype, np.float32)
                self.assertTrue(boxed.tensor.flags["C_CONTIGUOUS"])
                np.testing.assert_allclose(boxed.tensor, ref, atol=1e-6)

    def test_decode_yolo_single_and_multi_class_and_prepare_infer_split(self) -> None:
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        boxed = _letterbox_bgr(img, size=1280)

        out_single = np.zeros((1, 5, 33600), dtype=np.float32)
        out_single[0, 0, 100] = 640.0
        out_single[0, 1, 100] = 640.0
        out_single[0, 2, 100] = 40.0
        out_single[0, 3, 100] = 40.0
        out_single[0, 4, 100] = 0.88
        dets_single = _decode_yolo_raw_output(out_single, boxed, (720, 1280), expected_num_classes=1)
        self.assertEqual(len(dets_single), 1)
        self.assertEqual(dets_single[0].class_id, 0)
        self.assertAlmostEqual(dets_single[0].confidence, 0.88, places=4)

        out_multi = np.zeros((1, 8, 8400), dtype=np.float32)
        out_multi[0, 0, 5] = 320.0
        out_multi[0, 1, 5] = 320.0
        out_multi[0, 2, 5] = 100.0
        out_multi[0, 3, 5] = 50.0
        out_multi[0, 6, 5] = 0.91
        dets_multi = _decode_yolo_raw_output(
            out_multi, _letterbox_bgr(img, size=640), (720, 1280), expected_num_classes=4
        )
        self.assertEqual(len(dets_multi), 1)
        self.assertEqual(dets_multi[0].class_id, 2)

        bad_scores = out_single.copy()
        bad_scores[0, 4, 0] = 1.2
        with self.assertRaises(P2ExecutionError):
            _decode_yolo_raw_output(bad_scores, boxed, (720, 1280), expected_num_classes=1)

    def test_native_p2_prepare_and_infer_prepared(self) -> None:
        class FakeP2:
            @staticmethod
            def load(_ref: str, _opts: Any = None) -> int:
                return 1

            @staticmethod
            def info(_h: int) -> dict[str, Any]:
                return {
                    "engine_version": "app-sports-1.2.0-fp16",
                    "input_shape": {"images": [1, 3, 1280, 1280]},
                    "output_shape": {"output0": [1, 5, 33600]},
                    "precision": "FP16",
                    "max_batch": 1,
                }

            @staticmethod
            def infer(_h: int, inputs: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, float]]:
                out = np.zeros((1, 5, 33600), dtype=np.float32)
                out[0, 0, 0] = 640.0
                out[0, 1, 0] = 640.0
                out[0, 2, 0] = 100.0
                out[0, 3, 0] = 100.0
                out[0, 4, 0] = 0.95
                return {"output0": out}, {"latency_ms": 10.0, "gpu_memory_mb": 120.0}

            @staticmethod
            def release(_h: int) -> None:
                pass

        with mock.patch.dict(sys.modules, {"p2": FakeP2}):
            client = P2InferenceClient(NativeP2Backend())
            client.load_engine("app-sports-1.2.0")
            img = np.zeros((480, 640, 3), dtype=np.uint8)
            prepared = client.prepare_input(img)
            dets, metrics = client.run_inference(img, prepared_input=prepared)
            client.close()

        self.assertEqual(len(dets), 1)
        self.assertEqual(metrics.latency_ms, 10.0)

    def test_prefetch_iterator_overlaps_cpu_and_gpu_preserves_order_and_closes_cleanly(self) -> None:
        state = {"closed": False}

        class SlowSource:
            def frames(self) -> Iterator[Frame]:
                try:
                    for idx in range(6):
                        time.sleep(0.025)
                        yield Frame(
                            image=np.zeros((16, 16, 3), dtype=np.uint8),
                            captured_at="2026-12-02T10:00:00.000Z",
                            source_id="INV1",
                            session_id="9c2a1f3e-4d5b-4c6a-9e8f-0a1b2c3d4e5f",
                            frame_index=idx,
                            image_width=16,
                            image_height=16,
                            corrupted=(idx == 3),
                        )
                finally:
                    state["closed"] = True

        seen_indices: list[int] = []
        corrupted_indices: list[int] = []
        t0 = time.perf_counter()
        with PrefetchedFrameIterator(
            source=SlowSource(),
            prepare_fn=lambda bgr: bgr.shape,
            buffer_size=3,
        ) as prefetched:
            for item in prefetched:
                seen_indices.append(item.frame.frame_index)
                if item.preprocess_error is not None:
                    corrupted_indices.append(item.frame.frame_index)
                else:
                    self.assertEqual(item.prepared_input, (16, 16, 3))
                time.sleep(0.025)
        elapsed = time.perf_counter() - t0

        self.assertEqual(seen_indices, [0, 1, 2, 3, 4, 5])
        self.assertEqual(corrupted_indices, [3])
        self.assertTrue(state["closed"])
        self.assertIsNotNone(prefetched._thread)
        self.assertFalse(prefetched._thread.is_alive())
        # Em série daria 6 * 0.05s = 0.30s; com overlap CPU||GPU fica perto de ~0.18-0.22s
        self.assertLess(elapsed, 0.26)

    def test_prefetch_iterator_abort_joins_worker_and_propagates_source_error(self) -> None:
        state = {"closed": False}

        class InfiniteSource:
            def frames(self) -> Iterator[Frame]:
                try:
                    idx = 0
                    while True:
                        yield Frame(
                            image=np.zeros((8, 8, 3), dtype=np.uint8),
                            captured_at="2026-12-02T10:00:00.000Z",
                            source_id="INV1",
                            session_id="9c2a1f3e-4d5b-4c6a-9e8f-0a1b2c3d4e5f",
                            frame_index=idx,
                            image_width=8,
                            image_height=8,
                        )
                        idx += 1
                finally:
                    state["closed"] = True

        count = 0
        with PrefetchedFrameIterator(source=InfiniteSource(), buffer_size=2) as prefetched:
            for _ in prefetched:
                count += 1
                if count == 2:
                    break
        self.assertTrue(state["closed"])
        self.assertFalse(prefetched._thread.is_alive())  # type: ignore[union-attr]

        class BrokenSource:
            def frames(self) -> Iterator[Frame]:
                raise RuntimeError("falha na fonte")
                yield  # pragma: no cover

        with self.assertRaisesRegex(RuntimeError, "falha na fonte"):
            with PrefetchedFrameIterator(source=BrokenSource(), buffer_size=2) as prefetched:
                list(prefetched)

    def test_opencv_source_realtime_sync_skips_when_behind_while_default_reads_all(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            video_path = Path(tmp) / "sync_test.mp4"
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
            self.assertTrue(writer.isOpened())
            for _ in range(12):
                writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
            writer.release()

            all_indices = [f.frame_index for f in OpenCVFrameSource(uri=str(video_path)).frames()]
            self.assertEqual(all_indices, list(range(12)))

            sync_indices: list[int] = []
            for f in OpenCVFrameSource(uri=str(video_path), realtime_sync=True).frames():
                sync_indices.append(f.frame_index)
                time.sleep(0.09)  # ~11 FPS < 30 FPS -> deve pular quadros intermediários
            self.assertEqual(sync_indices[0], 0)
            self.assertLess(len(sync_indices), 12)
            self.assertTrue(any(b - a > 1 for a, b in zip(sync_indices, sync_indices[1:])))

    def test_opencv_source_realtime_sync_paces_when_ahead_and_advances_captured_at(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            video_path = Path(tmp) / "pace_24fps.mp4"
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (64, 48))
            self.assertTrue(writer.isOpened())
            for _ in range(12):
                writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
            writer.release()

            t0 = time.monotonic()
            frames = list(OpenCVFrameSource(uri=str(video_path), realtime_sync=True).frames())
            elapsed = time.monotonic() - t0

            self.assertEqual([f.frame_index for f in frames], list(range(12)))
            self.assertGreaterEqual(elapsed, 10.0 / 24.0)

            first_cap = datetime.fromisoformat(frames[0].captured_at.replace("Z", "+00:00"))
            last_cap = datetime.fromisoformat(frames[-1].captured_at.replace("Z", "+00:00"))
            cap_span_s = (last_cap - first_cap).total_seconds()
            self.assertGreaterEqual(cap_span_s, 10.0 / 24.0)


@unittest.skipUnless(HAS_JSONSCHEMA, "requer jsonschema instalado para validar envelope EV-SINAL")
class TestFifoOrchestratorPipelineIntegration(unittest.TestCase):
    def test_end_to_end_fifo_with_mp4_videos_and_real_pipeline(self) -> None:
        from detector.inference import P2InferenceClient
        from detector.publishing import ValidatedStdoutPublisher

        backend = LifecycleTrackingP2Backend()
        cmds = FakeCommandSource()
        pub = ValidatedStdoutPublisher(verbose=False)

        with tempfile.TemporaryDirectory() as tmp:
            videos_dir = Path(tmp)
            for name in ("INV1.mp4", "VER5.mp4"):
                path = videos_dir / name
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (320, 240))
                self.assertTrue(writer.isOpened())
                for _ in range(2):
                    writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
                writer.release()

            cmds.push(
                parse_control_command({"action": "START", "squad": "INV1"}),
                parse_control_command({"action": "START", "squad": "VER5"}),
            )
            orch = FifoInferenceOrchestrator(
                command_source=cmds,
                publisher=pub,
                videos_dir=videos_dir,
                backend_mode="p2",
                client_factory=lambda _cfg, _imgsz: P2InferenceClient(p2_backend=backend),
            )
            orch.step(wait_when_idle=False)
            orch.step(wait_when_idle=False)

        self.assertEqual(
            backend.events,
            [
                ("load", "app-sports-1.2.0"),
                ("release", "app-sports-1.2.0"),
                ("load", "app-plates-1.0.0"),
                ("release", "app-plates-1.0.0"),
            ],
        )
        self.assertEqual(len(pub.published_messages), 4)
        self.assertEqual(
            [(m["source_id"], m["artifact_version"], m["sequence"]) for m in pub.published_messages],
            [
                ("INV1", "app-sports-1.2.0-fp16", 0),
                ("INV1", "app-sports-1.2.0-fp16", 1),
                ("VER5", "app-plates-1.0.0-fp16", 0),
                ("VER5", "app-plates-1.0.0-fp16", 1),
            ],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
