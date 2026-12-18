import asyncio
import numpy as np
import json
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import threading
import os
from pathlib import Path

from simulator.network import Network6GSimulator
from digital_twin.twin import DigitalTwinEngine
from ai_engine.rl_agent import RLAgentManager
from edge_intelligence.federated import FederatedLearningCoordinator
import database_manager

app = FastAPI()
PROJECT_ROOT = Path(__file__).resolve().parent

@app.on_event("startup")
def startup_event():
    database_manager.init_db()

def json_safe(obj):
    if isinstance(obj, np.bool_):
        return bool(obj)

    if isinstance(obj, np.integer):
        return int(obj)

    if isinstance(obj, np.floating):
        return float(obj)

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    return str(obj)

# ── Initialize all layers once ────────────────────────────────────────────────
sim = Network6GSimulator(num_base_stations=5, num_edge_servers=3, num_ues=10)
twin = DigitalTwinEngine(sim)
agent = RLAgentManager(sim, twin)
fl = FederatedLearningCoordinator(sim, twin)
agent.load()

# ── Simulation control state ──────────────────────────────────────────────────
sim_state = {
    "running": False,
    "ai_enabled": False,
    "twin_enabled": False,
    "traffic_multiplier": 1.0,
    "num_ues": 10,
    "scenario": "normal",
    "auto_mitigation": False,
    "current_run_id": None
}

# ── Scenario presets ──────────────────────────────────────────────────────────
SCENARIOS = {
    "normal":   {"traffic_multiplier": 1.0},
    "surge":    {"traffic_multiplier": 2.8},
    "failure":  {"traffic_multiplier": 2.0},
    "handover": {"traffic_multiplier": 1.5},
    "night":    {"traffic_multiplier": 0.3},
}

# ── Serve the HTML frontend ───────────────────────────────────────────────────
@app.get("/")
def index():
    return FileResponse(PROJECT_ROOT / "dashboard" / "index.html")

# ── Command endpoint — frontend sends commands here ───────────────────────────
@app.post("/command")
async def command(payload: dict):
    cmd = payload.get("cmd")

    if cmd == "toggle_sim":
        sim_state["running"] = not sim_state["running"]
        if sim_state["running"]:
            sim_state["current_run_id"] = database_manager.start_run(
                scenario=sim_state["scenario"],
                ai_enabled=sim_state["ai_enabled"],
                twin_enabled=sim_state["twin_enabled"]
            )
        else:
            sim_state["current_run_id"] = None

    elif cmd == "toggle_twin":
        sim_state["twin_enabled"] = not sim_state["twin_enabled"]
        sim.ai_enabled = False
        sim_state["ai_enabled"] = False
        if sim_state["running"]:
            sim_state["current_run_id"] = database_manager.start_run(
                scenario=sim_state["scenario"],
                ai_enabled=sim_state["ai_enabled"],
                twin_enabled=sim_state["twin_enabled"]
            )

    elif cmd == "toggle_ai":
        if sim_state["twin_enabled"]:
            sim_state["ai_enabled"] = not sim_state["ai_enabled"]
            sim.ai_enabled = sim_state["ai_enabled"]
            if sim_state["running"]:
                sim_state["current_run_id"] = database_manager.start_run(
                    scenario=sim_state["scenario"],
                    ai_enabled=sim_state["ai_enabled"],
                    twin_enabled=sim_state["twin_enabled"]
                )

    elif cmd == "set_traffic":
        val = float(payload.get("value", 1.0))
        sim.traffic_multiplier = val
        sim_state["traffic_multiplier"] = val

    elif cmd == "set_ues":
        val = int(payload.get("value", 10))
        sim_state["num_ues"] = val
        sim.set_num_ues(val)

    elif cmd == "set_scenario":
        s = payload.get("scenario", "normal")
        sim_state["scenario"] = s
        preset = SCENARIOS.get(s, {})
        sim.traffic_multiplier = preset.get("traffic_multiplier", 1.0)
        # Failure scenario kills one BS
        if s == "failure":
            list(sim.base_stations.values())[0].is_active = False
        else:
            for bs in sim.base_stations.values():
                bs.is_active = True
        if sim_state["running"]:
            sim_state["current_run_id"] = database_manager.start_run(
                scenario=s,
                ai_enabled=sim_state["ai_enabled"],
                twin_enabled=sim_state["twin_enabled"]
            )

    elif cmd == "restore":
        for bs in sim.base_stations.values():
            bs.is_active = True
        sim.traffic_multiplier = sim_state["traffic_multiplier"]

    elif cmd == "move_node":
        node_id = payload.get("node_id")
        x = float(payload.get("x", 250))
        y = float(payload.get("y", 250))
        sim.update_node_position(node_id, x, y)
        sim.rebuild_topology()
        if sim_state["twin_enabled"]:
            twin.sync()

    elif cmd == "add_node":
        node_type = payload.get("type", "base_station")
        x = float(payload.get("x", 250))
        y = float(payload.get("y", 250))
        sim.add_node(node_type, x, y)
        sim.rebuild_topology()
        if sim_state["twin_enabled"]:
            twin.sync()

    elif cmd == "trigger_attack":
        node_id = payload.get("node_id")
        attack_type = payload.get("type") # "ddos" or "jamming"
        if node_id in sim.base_stations:
            sim.base_stations[node_id].attack_state = attack_type
            if sim_state["twin_enabled"]:
                twin.sync()

    elif cmd == "restore_node":
        node_id = payload.get("node_id")
        sim.restore_node(node_id)
        if sim_state["twin_enabled"]:
            twin.sync()

    elif cmd == "toggle_mitigation":
        sim_state["auto_mitigation"] = not sim_state["auto_mitigation"]
        sim.auto_mitigation = sim_state["auto_mitigation"]

    return {"ok": True, "state": sim_state}

# ── API endpoints for data analytics & logs ──────────────────────────────────
@app.get("/api/runs")
def get_runs():
    return database_manager.get_recent_runs()

@app.get("/api/metrics/{run_id}")
def get_run_metrics(run_id: int):
    return database_manager.get_metrics_for_run(run_id)

@app.get("/api/incidents")
def get_incidents():
    return database_manager.get_incidents()

# ── WebSocket — streams real simulation data to frontend ──────────────────────
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("Frontend connected via WebSocket")
    last_logged_tick = -1

    try:
        while True:
            if sim_state["running"]:
                # Auto-initialize database run if not active
                if sim_state["current_run_id"] is None:
                    sim_state["current_run_id"] = database_manager.start_run(
                        scenario=sim_state["scenario"],
                        ai_enabled=sim_state["ai_enabled"],
                        twin_enabled=sim_state["twin_enabled"]
                    )

                # 1. AI action
                if sim_state["ai_enabled"]:
                    obs = sim.get_state_vector()
                    action = agent.get_action(obs)
                    sim.apply_ai_action(action)

                # 2. Step simulator
                result = sim.step()

                # 3. Sync twin
                if sim_state["twin_enabled"]:
                    twin.sync()

                # 4. FL round every 10 ticks
                fl_result = None
                if sim_state["twin_enabled"] and sim.tick % 10 == 0 and fl.is_ready():
                    fl_result = fl.run_round()

                # Log metrics to DB
                if sim_state["current_run_id"] is not None and sim.tick > last_logged_tick:
                    active_bs = [bs for bs in sim.base_stations.values() if bs.is_active]
                    avg_latency = np.mean([bs.latency for bs in active_bs]) if active_bs else 0.0
                    avg_throughput = np.mean([bs.total_throughput for bs in active_bs]) if active_bs else 0.0
                    avg_load = np.mean([bs.current_load for bs in active_bs]) if active_bs else 0.0
                    health = twin.get_network_health() if sim_state["twin_enabled"] else 0.0
                    handovers = result.get("handovers", 0) if (result and isinstance(result, dict)) else 0
                    
                    database_manager.log_metrics(
                        run_id=sim_state["current_run_id"],
                        tick=sim.tick,
                        avg_latency=float(avg_latency),
                        avg_throughput=float(avg_throughput),
                        avg_load=float(avg_load),
                        health=float(health),
                        handovers=int(handovers)
                    )

                    # Log classified security incidents
                    if sim_state["twin_enabled"]:
                        for bs_id, bs in sim.base_stations.items():
                            bs_twin = twin.bs_twins.get(bs_id)
                            if bs_twin and bs_twin.threat_level != "NORMAL":
                                database_manager.log_incident(
                                    run_id=sim_state["current_run_id"],
                                    tick=sim.tick,
                                    node_id=bs_id,
                                    attack_type=bs.attack_state or "normal_anomaly",
                                    threat_level=bs_twin.threat_level,
                                    confidence=float(bs_twin.threat_confidence),
                                    mitigated=bool(sim_state["auto_mitigation"] and bs.attack_state)
                                )
                    
                    last_logged_tick = sim.tick

            # 5. Build payload for frontend (runs regardless of running state)
            topo = sim.get_topology_data()
            fl_summary = fl.get_summary()

            # UE positions
            ue_data = [
                {
                    "id": ue_id,
                    "x": ue.x,
                    "y": ue.y,
                    "connected_bs": ue.connected_bs
                }
                for ue_id, ue in sim.ues.items()
            ]

            # Twin predictions and security stats per BS
            predictions = {}
            for bs_id, bs in sim.base_stations.items():
                bs_twin = twin.bs_twins.get(bs_id)
                predictions[bs_id] = {
                    "predicted_load": bs_twin.predicted_load if (sim_state["twin_enabled"] and bs_twin) else 0.0,
                    "predicted_latency": bs_twin.predicted_latency if (sim_state["twin_enabled"] and bs_twin) else 0.0,
                    "anomaly": twin.detect_anomaly(bs_id) if (sim_state["twin_enabled"] and bs_twin) else False,
                    "attack_state": bs.attack_state,
                    "threat_level": bs_twin.threat_level if (sim_state["twin_enabled"] and bs_twin) else "NORMAL",
                    "threat_confidence": bs_twin.threat_confidence if (sim_state["twin_enabled"] and bs_twin) else 1.0
                }

            # Safely calculate KPIs
            active_bs = [bs for bs in sim.base_stations.values() if bs.is_active]
            avg_latency = np.mean([bs.latency for bs in active_bs]) if active_bs else 0.0
            avg_throughput = np.mean([bs.total_throughput for bs in active_bs]) if active_bs else 0.0
            avg_load = np.mean([bs.current_load for bs in active_bs]) if active_bs else 0.0
            step_handovers = result["handovers"] if (sim_state["running"] and 'result' in locals() and result) else 0

            payload = {
                "tick": sim.tick,
                "running": sim_state["running"],
                "ai_enabled": sim_state["ai_enabled"],
                "twin_enabled": sim_state["twin_enabled"],
                "nodes": topo["nodes"],
                "edges": topo["edges"],
                "ues": ue_data,
                "kpi": {
                    "avg_latency": avg_latency,
                    "avg_throughput": avg_throughput,
                    "avg_load": avg_load,
                    "handovers": step_handovers,
                    "health": twin.get_network_health() if sim_state["twin_enabled"] else 0
                },
                "fl": {
                    "round": int(fl_summary["fl_round"]),
                    "avg_loss": float(fl_summary.get("avg_loss", 0)),
                    "converged": bool(fl_summary.get("converged", False))
                },
                "predictions": predictions,
                "sim_area": sim.area_size,
                "traffic_multiplier": sim.traffic_multiplier,
                "num_ues": sim.num_ues,
                "auto_mitigation": sim_state["auto_mitigation"]
            }

            await websocket.send_text(json.dumps(payload, default=json_safe))
            await asyncio.sleep(0.3)   # ~3 ticks/second

    except WebSocketDisconnect:
        print("Frontend disconnected")

if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host=host, port=port, log_level="warning")