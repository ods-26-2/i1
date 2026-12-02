"""
demo_kafka_bus.py — Utilitário de demonstração local e inspeção dos barramentos Kafka do I1.

Permite:
  - listen    : escutar em tempo real as detecções em 'ods.i1.detections' (e opcionalmente comandos)
  - send      : enviar um comando JSON (START, STOP, HEARTBEAT) para 'ods.i1.command'
  - demo-fifo : disparar uma sequência de múltiplas equipes (VER5 -> INV1 -> VER3) para provar a fila FIFO
"""

from __future__ import annotations

import argparse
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ferramenta de teste e demonstração do barramento Kafka do I1 (envio e recepção)."
    )
    parser.add_argument(
        "--role",
        choices=["listen", "send", "demo-fifo"],
        required=True,
        help="'listen' escuta detecções/comandos; 'send' envia 1 comando; 'demo-fifo' dispara fila de 3 equipes",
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
    parser.add_argument("--max-frames", type=int, default=5, help="Quadros por requisição (0 = sem limite)")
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
    max_frames = args.max_frames if args.max_frames > 0 else None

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
