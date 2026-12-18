# 6G Digital Twin and Intelligent Optimization Simulator

A real-time 6G network digital twin that combines 3GPP-inspired channel modeling, reinforcement-learning-based optimization, intrusion detection, federated learning, and a browser dashboard.

## Features

- 6G/urban macro network simulation with mobility and handover modeling
- Digital twin synchronization and what-if analysis
- Stable-Baselines3 PPO load-balancing agent
- PyTorch intrusion detection for DDoS and jamming scenarios
- Federated averaging across simulated edge nodes
- FastAPI and WebSocket streaming dashboard
- Docker Compose deployment and SQLite telemetry storage

## Requirements

- Python 3.10+
- Docker Desktop or Docker Engine (optional)

## Run locally

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python server.py
```

Open `http://localhost:8000`. The simulation starts paused; use the dashboard controls to begin and configure a run.

To run the non-server demonstration:

```powershell
python main.py
```

## Run with Docker

```powershell
docker compose up --build
```

The dashboard will be available at `http://localhost:8000`, with runtime data persisted under `data/`.

## Project layout

- `simulator/` - physical network, channel, mobility, and topology simulation
- `digital_twin/` - mirror state, predictions, health, and what-if engine
- `ai_engine/` - PPO optimization and intrusion detection
- `edge_intelligence/` - federated edge learning
- `dashboard/` - browser-based monitoring interface
- `server.py` - FastAPI API and WebSocket server
- `database_manager.py` - SQLite telemetry and incident persistence

## API

- `GET /` - dashboard
- `POST /command` - simulation commands
- `GET /api/runs` - recent simulation runs
- `GET /api/metrics/{run_id}` - metrics for a run
- `GET /api/incidents` - detected incidents
- `WebSocket /ws` - live telemetry stream

## Documentation

See [PROJECT_REPORT.md](PROJECT_REPORT.md) and [METHODOLOGY.md](METHODOLOGY.md) for project context and architecture.

## Contributing

Contributions are welcome. Please open an issue before substantial changes, keep changes focused, and verify both local startup and Docker startup.

## License

No license is currently specified. A license should be added before third-party reuse or redistribution.
