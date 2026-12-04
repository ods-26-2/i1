# Squad MOD-1 — Componente I1 (Detecção por Quadro)
**Disciplina:** Oficina de Desenvolvimento de Software (ODS 2026/2 — UFSJ)  
**Especificação:** Interfaces 1.0 (Arquitetura 6c Oficial)  
**Integrantes:** Felipe Girardi Siqueira (Líder), Thiago Mateus de Almeida Dias Orsini, Eduardo Monteiro Costa Pires

Os artefatos de modelo consumidos por este componente são produzidos pela Frente B5, no repositório
[`ods-26-2/b5`](https://github.com/ods-26-2/b5). Múltiplos artefatos de diferentes aplicações (`app-plates`, `app-epi`, etc.) podem coexistir em `I1/artifacts/<artifact_id>/<artifact_version>/` (enquanto os `.engine` compilados para TensorRT na Jetson ficam em `/opt/ods/engines` via `P2_ENGINE_DIR`).

Instruções completas de execução (como o `I1` é invocado em produção por `P3`, como adicionar artefatos de novas aplicações, Docker, mock producer, Degrau A, P2, Kafka e contrato de saída) em [`HOW_TO_RUN.md`](HOW_TO_RUN.md).

---

## 1. Estrutura do Repositório

```text
.
├── I1/
│   ├── artifacts/
│   │   ├── app-epi/1.0.0/           # Pacote MODEL B5 para EPI
│   │   ├── app-industry/1.1.0/      # Pacote MODEL B5 para Indústria (substitui 1.0.0)
│   │   ├── app-plates/1.0.0/        # Pacote MODEL B5 para Placas + fixtures
│   │   └── app-sports/1.2.0/        # Pacote MODEL B5 para Esporte
│   ├── detector/
│   │   ├── config.py                # AppConfig e leitura automática de metadados de B5
│   │   ├── contracts.py             # Envelope EV-SINAL, ods.p4.frame e exceções de P2
│   │   ├── ingestion.py             # P4R1/SHM e conversão BGR, RGB, GRAY, NV12 e RG10
│   │   ├── inference.py             # Cliente da API fechada P2 (load, infer, info, release)
│   │   ├── postprocessing.py        # Filtro de confiança, NMS por classe e bbox inteira
│   │   ├── publishing.py            # Validador B1 acoplado, deduplicação UUIDv4, Stdout/Kafka
│   │   ├── schema_validation.py     # Validador gerado do JSON Schema oficial
│   │   ├── pipeline.py              # Pipeline por quadro, controle de sessão (B2) e telemetria
│   │   └── orchestrator.py          # Orquestrador FIFO multi-aplicação (ods.i1.command)
│   ├── tests/
│   │   ├── test_contract_schema.py  # Contrato: schema, exemplos, mock e publicador (sem GPU/torch)
│   │   ├── test_p4_ingestion.py     # Parser P4R1, formatos de buffer, vídeo MP4 e NativeP2Backend
│   │   ├── test_session.py          # Sessão e sequence em replay (T6)
│   │   ├── test_error_handling.py   # Representação de erro (T7)
│   │   ├── test_orchestrator.py     # Fila FIFO, lease/TTL, STOP e preempção multi-aplicação
│   │   └── test_i1_sprint3.py       # Suíte de auditoria da Sprint 3 (inclui Degrau A)
│   ├── mock_producer.py             # Produtor falso gerado dos exemplos do schema (B4 e consumidores)
│   ├── run_detector.py              # CLI para execução de um único artefato/fonte
│   └── run_orchestrator.py          # Daemon FIFO que escuta ods.i1.command e alterna modelos no P2
├── schemas/
│   ├── ods.i1.detections.v1.0.schema.json # Contrato formal JSON Schema (Draft 2020-12)
│   └── examples/{valid,invalid}/    # Mensagens de exemplo para B1 e para a CI de B4
├── .github/workflows/i1-tests.yml   # CI a cada push: contrato (leve) e pipeline completo
├── requirements-contract.txt        # Dependências da suíte de contrato
├── requirements-jetson.txt          # Dependências para .venv na Jetson com p2[trt] (GPU)
├── requirements.txt                 # Dependências do pipeline completo (Degrau A / CPU)
├── docs/diagrams/
├── Dockerfile                       # Imagem leve CPU (testes, mock e Degrau A)
├── Dockerfile.jetson                # Imagem L4T/JetPack com TensorRT e p2[trt,cpu] para GPU na Jetson
├── docker-compose.yaml
├── .dockerignore
├── HOW_TO_RUN.md                    # Instruções sobre como executar o componente
└── STATUS_SPRINT3.md                # Relatório de acompanhamento das 21 tarefas da Sprint 3
```
