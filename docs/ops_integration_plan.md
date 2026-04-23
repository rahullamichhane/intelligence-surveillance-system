## Ops & Integration Roadmap

### 1. Containerization & Runtime Layout
- **Dockerfile (GPU-ready)**  
  - Multi-stage build: base image (`nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04`) + Python deps (requirements, Mediapipe extra).  
  - Add lightweight `entrypoint.sh` that handles model downloads, migrations, env validation.
- **docker-compose.yml**  
  - `surveillance-worker`: CV loop (main.py) with GPU passthrough.  
  - `api-gateway`: FastAPI/Flask REST + WebSocket server.  
  - `redis` (or `nats`) for pub/sub of detections + alerts.  
  - `prometheus`, `loki`, `grafana` optional services for monitoring.  
  - `.env` file for secrets (DB URL, Twilio keys, Slack tokens).
- **CI hooks**  
  - GitHub Actions building/pushing tagged images.  
  - Smoke-test container (`python -m pytest tests/quick`).

### 2. Observability
- **Structured logging**  
  - Switch to `structlog` or JSON logging.  
  - Standard fields: `camera_id`, `track_id`, `event_type`, `severity`, `lat`, `lon`.  
  - Route logs to stdout for container pickup; Loki/Grafana dashboard.
- **Metrics (Prometheus)**  
  - Exporter module (FastAPI `/metrics`).  
  - Key metrics: `frame_fps`, `detector_latency_ms`, `alerts_total{type}`, `queue_depth`, `gpu_utilization`.  
  - Alert rules in Prometheus for FPS drop, backlog growth, high CPU/GPU.
- **Tracing (optional)**  
  - Use OpenTelemetry to instrument detection → alert path for distributed debugging.

### 3. Alert Routing Engine
- **Rule model**  
  - Store in DB (camera/time range/conditions/actions).  
  - Author via API + UI.  
  - Evaluate in alert manager service.
- **Channels**  
  - SMS (Twilio), Email (SES), Slack/MS Teams (webhooks), Webhooks (custom), MQTT/Modbus for sirens.  
  - Add retries + exponential backoff per channel.  
  - Track delivery status & ack timestamps.
- **Escalations**  
  - Timer per alert; escalate to next contact if not acknowledged.  
  - Integrate with PagerDuty/Opsgenie using REST API.  
  - UI to view/override escalation policies.

### 4. Security & Config Management
- Secrets via `.env` → docker secrets → Vault (production).  
- TLS termination via nginx/Traefik sidecar.  
- Role-based access for API (OAuth/JWT) with audit logging.  
- Backup + retention plan for logs, snapshots, watchlist embeddings.

### 5. Implementation Order
1. **Dockerfile & compose stack** (GPU support, Redis, API).  
2. **Structured logging + metrics exporter**; wire Prometheus & Loki.  
3. **Alert routing micro-service** with SMS/Slack + escalation timers.  
4. **Secrets management & CI/CD hardening**.  
5. **Optional**: distributed tracing, automated canary deployments.

