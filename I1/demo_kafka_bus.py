"""
demo_kafka_bus.py — Utilitário de demonstração local e inspeção dos barramentos Kafka do I1.

Permite:
  - listen    : escutar em tempo real as detecções em 'ods.i1.detections' (e opcionalmente comandos)
  - send      : enviar um comando JSON (START, STOP, HEARTBEAT) para 'ods.i1.command'
  - demo-fifo : disparar uma sequência de múltiplas equipes (VER5 -> INV1 -> VER3) para provar a fila FIFO
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detector.config import BROKER_ENV_VAR
from detector.orchestrator import (
    DEFAULT_COMMAND_TOPIC,
    DEFAULT_DETECTIONS_TOPIC,
    ensure_kafka_topics,
    parse_control_command,
    resolve_app_profile,
)

DEFAULT_LOCAL_BROKER = "localhost:9092"


def build_command_payload(
    squad: str,
    action: str = "START",
    max_frames: int | None = 5,
    ttl_seconds: float | None = None,
    force: bool = False,
    source: str | None = None,
    source_id: str | None = None,
    raw_json: str | None = None,
) -> dict[str, Any]:
    """Monta e valida um payload JSON para o tópico 'ods.i1.command'."""
    if raw_json:
        cmd = parse_control_command(raw_json)
        data = json.loads(raw_json)
        if not isinstance(data, dict):
            raise ValueError("JSON de comando deve ser um objeto.")
        return data

    payload: dict[str, Any] = {
        "action": action.strip().upper(),
        "squad": squad.strip(),
    }
    if max_frames is not None and max_frames > 0:
        payload["max_frames"] = max_frames
    if ttl_seconds is not None and ttl_seconds > 0:
        payload["ttl_seconds"] = ttl_seconds
    if force:
        payload["force"] = True
    if source:
        payload["source"] = source
    if source_id:
        payload["source_id"] = source_id

    parse_control_command(payload)
    return payload


def format_detection_summary(msg: dict[str, Any]) -> str:
    """Formata um evento ods.i1.detections de forma legível para demonstração no terminal."""
    payload = msg.get("payload", {})
    dets = payload.get("detections", [])
    det_desc = ", ".join(
        f"{d.get('class')}({d.get('confidence', 0):.2f})@{d.get('bbox')}"
        for d in dets
    ) or "nenhum objeto"
    return (
        f"[DETECÇÃO] equipe/fonte={msg.get('source_id')} | "
        f"modelo={msg.get('artifact_version')} | "
        f"seq={msg.get('sequence')} frame={payload.get('frame_index')} | "
        f"objetos={len(dets)} [{det_desc}]"
    )


def _parse_iso_seconds(ts: str | None) -> float | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _percentile(sorted_vals: list[float], q: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def compute_benchmark_metrics(
    messages: list[dict[str, Any]],
    recv_times: list[float] | None = None,
) -> dict[str, Any]:
    """Calcula métricas reais de FPS de publicação/recepção, lacunas e latência E2E."""
    recv_list = recv_times or []
    latencies_ms: list[float] = []
    pub_times: list[float] = []
    sequences: list[int] = []
    artifact_version = "desconhecido"
    frames_with_detections = 0
    total_detections = 0

    for msg in messages:
        art = msg.get("artifact_version")
        if isinstance(art, str) and art:
            artifact_version = art

        seq = msg.get("sequence")
        if seq is not None:
            try:
                sequences.append(int(seq))
            except (TypeError, ValueError):
                pass

        payload = msg.get("payload") if isinstance(msg.get("payload"), dict) else {}
        dets = payload.get("detections") if isinstance(payload.get("detections"), list) else []
        if dets:
            frames_with_detections += 1
            total_detections += len(dets)

        cap_s = _parse_iso_seconds(msg.get("captured_at") or payload.get("captured_at"))
        pub_s = _parse_iso_seconds(msg.get("published_at"))
        if pub_s is not None:
            pub_times.append(pub_s)
        if cap_s is not None and pub_s is not None:
            latencies_ms.append((pub_s - cap_s) * 1000.0)

    sequence_gaps = sum(
        b - a - 1 for a, b in zip(sequences, sequences[1:]) if b > a + 1
    )

    published_fps: float | None = None
    if len(pub_times) >= 2 and pub_times[-1] > pub_times[0]:
        published_fps = (len(pub_times) - 1) / (pub_times[-1] - pub_times[0])

    steady_fps: float | None = published_fps
    if len(pub_times) >= 3 and pub_times[-1] > pub_times[1]:
        steady_fps = (len(pub_times) - 2) / (pub_times[-1] - pub_times[1])

    consumer_fps: float | None = None
    if len(recv_list) >= 2 and recv_list[-1] > recv_list[0]:
        consumer_fps = (len(recv_list) - 1) / (recv_list[-1] - recv_list[0])

    sorted_lat = sorted(latencies_ms)
    return {
        "frames_received": len(messages),
        "artifact_version": artifact_version,
        "sequence_gaps": sequence_gaps,
        "frames_with_detections": frames_with_detections,
        "total_detections": total_detections,
        "published_fps": published_fps,
        "steady_fps": steady_fps,
        "consumer_fps": consumer_fps,
        "latency_avg_ms": (sum(sorted_lat) / len(sorted_lat)) if sorted_lat else None,
        "latency_p50_ms": _percentile(sorted_lat, 0.50) if sorted_lat else None,
        "latency_p95_ms": _percentile(sorted_lat, 0.95) if sorted_lat else None,
        "latency_max_ms": sorted_lat[-1] if sorted_lat else None,
    }


def format_benchmark_report(squad: str, metrics: dict[str, Any]) -> str:
    """Formata o relatório final do benchmark de latência e FPS em português."""
    def _fmt_num(val: float | None, suffix: str) -> str:
        return f"{val:.2f}{suffix}" if val is not None else "n/d"

    lines = [
        "",
        f"=== RESULTADO BENCHMARK I1 ({squad}) ===",
        f"Modelo ativo           : {metrics.get('artifact_version')}",
        f"Frames recebidos       : {metrics.get('frames_received')} "
        f"(lacunas de seq: {metrics.get('sequence_gaps')})",
        f"Detecções              : {metrics.get('total_detections')} em "
        f"{metrics.get('frames_with_detections')} frame(s)",
        f"FPS publicado (total)  : {_fmt_num(metrics.get('published_fps'), ' FPS')}",
        f"FPS regime permanente  : {_fmt_num(metrics.get('steady_fps'), ' FPS')} "
        "(após frame 0 / warmup)",
        f"FPS recebido no Kafka  : {_fmt_num(metrics.get('consumer_fps'), ' FPS')}",
        f"Latência E2E média     : {_fmt_num(metrics.get('latency_avg_ms'), ' ms')}",
        f"Latência E2E p50 / p95 : "
        f"{_fmt_num(metrics.get('latency_p50_ms'), ' ms')} / "
        f"{_fmt_num(metrics.get('latency_p95_ms'), ' ms')}",
        f"Latência E2E máxima    : {_fmt_num(metrics.get('latency_max_ms'), ' ms')}",
    ]
    return "\n".join(lines)


def _produce_commands(broker: str, topic: str, payloads: list[dict[str, Any]], delay_s: float = 0.0) -> None:
    from confluent_kafka import Producer

    producer = Producer(
        {
            "bootstrap.servers": broker,
            "message.timeout.ms": 5000,
            "socket.timeout.ms": 3000,
        }
    )
    errors: list[str] = []

    def _on_delivery(err: Any, _msg: Any) -> None:
        if err is not None:
            errors.append(str(err))

    for idx, payload in enumerate(payloads):
        cmd = parse_control_command(payload)
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        producer.produce(topic, key=cmd.profile.squad.encode("utf-8"), value=raw, on_delivery=_on_delivery)
        producer.poll(0)
        print(
            f"[ENVIO {idx + 1}/{len(payloads)}] tópico='{topic}' <- "
            f"{json.dumps(payload, ensure_ascii=False)}"
        )
        if delay_s > 0 and idx < len(payloads) - 1:
            time.sleep(delay_s)

    remaining = producer.flush(5.0)
    if remaining > 0 or errors:
        raise RuntimeError(
            f"Falha ao enviar para '{broker}' (pendentes={remaining}, erros={errors})."
        )
    print(f"[OK] {len(payloads)} comando(s) entregue(s) no broker '{broker}'.")


def _listen_bus(
    broker: str,
    detections_topic: str,
    command_topic: str,
    include_commands: bool,
    full_json: bool,
    from_beginning: bool,
) -> None:
    from confluent_kafka import Consumer

    topics = [detections_topic]
    if include_commands:
        topics.append(command_topic)

    ensure_kafka_topics(broker, topics)

    group_id = f"ods-i1-bus-listener-{int(time.time())}"
    consumer = Consumer(
        {
            "bootstrap.servers": broker,
            "group.id": group_id,
            "auto.offset.reset": "earliest" if from_beginning else "latest",
            "enable.auto.commit": False,
        }
    )
    consumer.subscribe(topics)

    running = True

    def _stop(_sig: int, _frame: Any) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    print(
        f"[LISTENER] Escutando tópicos {topics} em '{broker}' "
        f"(Ctrl+C para sair)..."
    )
    try:
        while running:
            msg = consumer.poll(0.5)
            if msg is None:
                continue
            err = msg.error()
            if err is not None:
                if err.name() not in {"_PARTITION_EOF", "UNKNOWN_TOPIC_OR_PART"}:
                    print(f"[LISTENER ERRO] {err}", file=sys.stderr)
                continue
            topic = msg.topic()
            raw_text = msg.value().decode("utf-8", errors="replace") if msg.value() else ""
            if full_json:
                print(f"[{topic}] {raw_text}", flush=True)
                continue
            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError:
                print(f"[{topic}] {raw_text}", flush=True)
                continue
            if topic == detections_topic:
                print(format_detection_summary(parsed), flush=True)
            else:
                print(f"[COMANDO -> {topic}] {json.dumps(parsed, ensure_ascii=False)}", flush=True)
    finally:
        consumer.close()


def _run_benchmark(
    broker: str,
    detections_topic: str,
    command_topic: str,
    squad: str,
    max_frames: int | None,
    ttl_seconds: float | None,
    force: bool,
    source: str | None,
    source_id: str | None,
    timeout_s: float,
) -> None:
    from confluent_kafka import Consumer

    target_profile = resolve_app_profile(squad)
    target_squad = target_profile.squad
    ensure_kafka_topics(broker, [command_topic, detections_topic])

    group_id = f"ods-i1-benchmark-{int(time.time())}"
    assigned = False

    def _on_assign(_consumer: Any, _partitions: Any) -> None:
        nonlocal assigned
        assigned = True

    consumer = Consumer(
        {
            "bootstrap.servers": broker,
            "group.id": group_id,
            "auto.offset.reset": "latest",
            "enable.auto.commit": False,
        }
    )
    consumer.subscribe([detections_topic], on_assign=_on_assign)

    running = True

    def _stop(_sig: int, _frame: Any) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    try:
        assign_deadline = time.monotonic() + 5.0
        while running and not assigned and time.monotonic() < assign_deadline:
            consumer.poll(0.1)

        payload = build_command_payload(
            squad=target_squad,
            action="START",
            max_frames=max_frames,
            ttl_seconds=ttl_seconds,
            force=force,
            source=source,
            source_id=source_id,
        )
        print(
            f"[BENCHMARK] Iniciando medição para '{target_squad}' "
            f"(alvo={max_frames or 'sem limite'} frames, timeout={timeout_s:.1f}s)...",
            flush=True,
        )
        _produce_commands(broker, command_topic, [payload])

        collected_msgs: list[dict[str, Any]] = []
        recv_times: list[float] = []
        active_session_id: str | None = None
        deadline = time.monotonic() + timeout_s

        while running and time.monotonic() < deadline:
            if max_frames is not None and len(collected_msgs) >= max_frames:
                break
            msg = consumer.poll(0.2)
            if msg is None:
                continue
            err = msg.error()
            if err is not None:
                if err.name() not in {"_PARTITION_EOF", "UNKNOWN_TOPIC_OR_PART"}:
                    print(f"[BENCHMARK ERRO] {err}", file=sys.stderr)
                continue

            now_mono = time.monotonic()
            raw_text = msg.value().decode("utf-8", errors="replace") if msg.value() else ""
            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError:
                continue

            if parsed.get("source_id") != target_squad:
                continue

            msg_session = parsed.get("session_id")
            seq = parsed.get("sequence")
            if seq == 0 and isinstance(msg_session, str) and msg_session != active_session_id:
                collected_msgs = [parsed]
                recv_times = [now_mono]
                active_session_id = msg_session
            elif active_session_id is None or msg_session == active_session_id:
                if isinstance(msg_session, str):
                    active_session_id = msg_session
                collected_msgs.append(parsed)
                recv_times.append(now_mono)

            if len(collected_msgs) % 25 == 0 or len(collected_msgs) == 1:
                print(
                    f"[BENCHMARK] {target_squad}: {len(collected_msgs)}"
                    f"{f'/{max_frames}' if max_frames else ''} frames coletados...",
                    flush=True,
                )

        metrics = compute_benchmark_metrics(collected_msgs, recv_times)
        print(format_benchmark_report(target_squad, metrics), flush=True)
    finally:
        consumer.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ferramenta de teste e demonstração do barramento Kafka do I1 (envio e recepção)."
    )
    parser.add_argument(
        "--role",
        choices=["listen", "send", "demo-fifo", "benchmark"],
        required=True,
        help="'listen' escuta; 'send' envia 1 comando; 'demo-fifo' dispara fila; 'benchmark' mede FPS/latência",
    )
    parser.add_argument(
        "--broker",
        type=str,
        default=os.getenv(BROKER_ENV_VAR, DEFAULT_LOCAL_BROKER),
        help=f"host:porta do broker Kafka (padrão: {DEFAULT_LOCAL_BROKER} ou {BROKER_ENV_VAR})",
    )
    parser.add_argument("--command-topic", type=str, default=DEFAULT_COMMAND_TOPIC)
    parser.add_argument("--detections-topic", type=str, default=DEFAULT_DETECTIONS_TOPIC)
    parser.add_argument("--squad", type=str, default="VER5", help="Equipe/aplicação (INV1, VER1, VER3, VER5, VER6)")
    parser.add_argument("--action", choices=["START", "STOP", "HEARTBEAT"], default="START")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Quadros por requisição (0 = sem limite; padrão: 150 no benchmark, 5 nos demais)",
    )
    parser.add_argument("--timeout", type=float, default=45.0, help="Timeout em segundos no --role benchmark")
    parser.add_argument("--ttl-seconds", type=float, default=None)
    parser.add_argument("--force", action="store_true", help="Preempção imediata no orquestrador")
    parser.add_argument("--source", type=str, default=None, help="Fonte explícita opcional (ex: /tmp/video.mp4)")
    parser.add_argument("--source-id", type=str, default=None)
    parser.add_argument("--json", type=str, default=None, help="JSON bruto para envio direto no --role send")
    parser.add_argument(
        "--fifo-squads",
        nargs="+",
        default=["VER5", "INV1", "VER3"],
        help="Sequência de equipes enviadas no --role demo-fifo",
    )
    parser.add_argument("--include-commands", action="store_true", help="No listen, mostra também ods.i1.command")
    parser.add_argument("--full-json", action="store_true", help="No listen, imprime o JSON completo recebido")
    parser.add_argument("--from-beginning", action="store_true", help="No listen, lê mensagens antigas do tópico")

    args = parser.parse_args()
    default_frames = 150 if args.role == "benchmark" else 5
    raw_max_frames = default_frames if args.max_frames is None else args.max_frames
    max_frames = raw_max_frames if raw_max_frames > 0 else None

    if args.role == "listen":
        _listen_bus(
            broker=args.broker,
            detections_topic=args.detections_topic,
            command_topic=args.command_topic,
            include_commands=args.include_commands,
            full_json=args.full_json,
            from_beginning=args.from_beginning,
        )
        return

    if args.role == "benchmark":
        _run_benchmark(
            broker=args.broker,
            detections_topic=args.detections_topic,
            command_topic=args.command_topic,
            squad=args.squad,
            max_frames=max_frames,
            ttl_seconds=args.ttl_seconds,
            force=args.force,
            source=args.source,
            source_id=args.source_id,
            timeout_s=args.timeout,
        )
        return

    if args.role == "send":
        payload = build_command_payload(
            squad=args.squad,
            action=args.action,
            max_frames=max_frames if args.action == "START" else None,
            ttl_seconds=args.ttl_seconds,
            force=args.force,
            source=args.source,
            source_id=args.source_id,
            raw_json=args.json,
        )
        _produce_commands(args.broker, args.command_topic, [payload])
        return

    payloads = [
        build_command_payload(
            squad=squad,
            action="START",
            max_frames=max_frames,
            ttl_seconds=args.ttl_seconds,
            source=args.source,
        )
        for squad in args.fifo_squads
    ]
    _produce_commands(args.broker, args.command_topic, payloads, delay_s=0.15)


if __name__ == "__main__":
    main()
