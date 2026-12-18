import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import time
from ai_engine.ids import IntrusionDetectionSystem

# ── Twin Node State Snapshots ─────────────────────────────────────────────────

@dataclass
class BaseStationTwinState:
    node_id: str
    x: float
    y: float
    current_load: float = 0.0
    latency: float = 0.0
    total_throughput: float = 0.0
    connected_ues: int = 0
    is_active: bool = True
    timestamp: float = field(default_factory=time.time)

    # Predicted future state (filled by AI predictor)
    predicted_load: float = 0.0
    predicted_latency: float = 0.0
    anomaly_score: float = 0.0
    threat_level: str = "NORMAL"
    threat_confidence: float = 1.0
@dataclass
class EdgeServerTwinState:
    node_id: str
    x: float
    y: float
    current_compute_load: float = 0.0
    latency: float = 0.0
    is_active: bool = True
    timestamp: float = field(default_factory=time.time)

    predicted_compute_load: float = 0.0
    predicted_latency: float = 0.0
    anomaly_score: float = 0.0

@dataclass
class UETwinState:
    ue_id: str
    x: float
    y: float
    connected_bs: Optional[str] = None
    sinr: float = 0.0
    throughput: float = 0.0
    is_active: bool = True
    timestamp: float = field(default_factory=time.time)

# ── Digital Twin Engine ───────────────────────────────────────────────────────

class DigitalTwinEngine:
    def __init__(self, simulator):
        """
        The twin holds a real-time mirror of the simulator state.
        It never modifies the simulator — it only reads from it.
        """
        self.simulator = simulator
        self.tick = 0

        # Initialize and train the PyTorch-based IDS in-memory
        self.ids = IntrusionDetectionSystem()
        self.ids.train()

        # Twin state stores — mirrors of every network node
        self.bs_twins: Dict[str, BaseStationTwinState] = {}
        self.es_twins: Dict[str, EdgeServerTwinState] = {}
        self.ue_twins: Dict[str, UETwinState] = {}

        # Historical state for each node (last 100 ticks)
        self.bs_history: Dict[str, List[dict]] = {}
        self.es_history: Dict[str, List[dict]] = {}

        # Global KPI history from twin's perspective
        self.kpi_log: List[dict] = []

        # Sync lag tracking — how outdated is our twin?
        self.last_sync_tick = -1
        self.sync_latency_ms = 0.0

        # Initialize twin state from simulator
        self._initialize_twins()

    def _initialize_twins(self):
        """Create twin objects for every node in the simulator"""
        for bs_id, bs in self.simulator.base_stations.items():
            self.bs_twins[bs_id] = BaseStationTwinState(
                node_id=bs_id, x=bs.x, y=bs.y
            )
            self.bs_history[bs_id] = []

        for es_id, es in self.simulator.edge_servers.items():
            self.es_twins[es_id] = EdgeServerTwinState(
                node_id=es_id, x=es.x, y=es.y
            )
            self.es_history[es_id] = []

        for ue_id, ue in self.simulator.ues.items():
            self.ue_twins[ue_id] = UETwinState(
                ue_id=ue_id, x=ue.x, y=ue.y
            )

    def sync(self):
        """
        Pull current state from simulator into twin.
        This is the core of the digital twin — continuous state mirroring.
        Called every simulation tick.
        """
        sync_start = time.time()
        self.tick = self.simulator.tick

        # Sync base station twins
        for bs_id, bs in self.simulator.base_stations.items():
            if bs_id not in self.bs_twins:
                self.bs_twins[bs_id] = BaseStationTwinState(
                    node_id=bs_id, x=bs.x, y=bs.y
                )
                self.bs_history[bs_id] = []
            twin = self.bs_twins[bs_id]
            twin.x = bs.x
            twin.y = bs.y
            twin.current_load = bs.current_load
            twin.latency = bs.latency
            twin.total_throughput = bs.total_throughput
            twin.connected_ues = len(bs.connected_ues)
            twin.is_active = bs.is_active
            twin.timestamp = time.time()

            # Run IDS classification on the base station metrics
            connected_ues = [self.simulator.ues[ue_id] for ue_id in bs.connected_ues if ue_id in self.simulator.ues]
            if bs.attack_state == "jamming":
                avg_sinr = -10.0
                avg_throughput = 0.0
            else:
                avg_sinr = np.mean([ue.sinr for ue in connected_ues]) if connected_ues else 25.0
                avg_throughput = np.mean([ue.throughput for ue in connected_ues]) if connected_ues else 2000.0
            ue_ratio = len(connected_ues) / max(self.simulator.num_ues, 1)

            threat_level, confidence = self.ids.classify_node(
                bs.current_load,
                bs.latency,
                avg_sinr,
                avg_throughput,
                ue_ratio
            )
            twin.threat_level = threat_level
            twin.threat_confidence = confidence

            # Store snapshot in history (keep last 100 ticks)
            self.bs_history[bs_id].append({
                "tick": self.tick,
                "load": bs.current_load,
                "latency": bs.latency,
                "throughput": bs.total_throughput,
                "connected_ues": len(bs.connected_ues)
            })
            if len(self.bs_history[bs_id]) > 100:
                self.bs_history[bs_id].pop(0)

        # Sync edge server twins
        for es_id, es in self.simulator.edge_servers.items():
            if es_id not in self.es_twins:
                self.es_twins[es_id] = EdgeServerTwinState(
                    node_id=es_id, x=es.x, y=es.y
                )
                self.es_history[es_id] = []
            twin = self.es_twins[es_id]
            twin.x = es.x
            twin.y = es.y
            twin.current_compute_load = es.current_compute_load
            twin.latency = es.latency
            twin.is_active = es.is_active
            twin.timestamp = time.time()

            self.es_history[es_id].append({
                "tick": self.tick,
                "compute_load": es.current_compute_load,
                "latency": es.latency
            })
            if len(self.es_history[es_id]) > 100:
                self.es_history[es_id].pop(0)

        # Sync UE twins
        for ue_id, ue in self.simulator.ues.items():
            if ue_id not in self.ue_twins:
                self.ue_twins[ue_id] = UETwinState(
                    ue_id=ue_id, x=ue.x, y=ue.y
                )
            twin = self.ue_twins[ue_id]
            twin.x = ue.x
            twin.y = ue.y
            twin.connected_bs = ue.connected_bs
            twin.sinr = ue.sinr
            twin.throughput = ue.throughput
            twin.is_active = ue.is_active
            twin.timestamp = time.time()

        # Clean up removed UEs from twin
        ue_ids_to_remove = [ue_id for ue_id in self.ue_twins if ue_id not in self.simulator.ues]
        for ue_id in ue_ids_to_remove:
            del self.ue_twins[ue_id]

        # Track sync performance
        self.sync_latency_ms = (time.time() - sync_start) * 1000
        self.last_sync_tick = self.tick

        # Log global KPIs
        self._log_kpis()

    def _log_kpis(self):
        """Record network-wide KPIs from twin's perspective"""
        active_bs = [t for t in self.bs_twins.values() if t.is_active]
        if not active_bs:
            return

        avg_latency = np.mean([t.latency for t in active_bs])
        avg_load = np.mean([t.current_load for t in active_bs])
        avg_throughput = np.mean([t.total_throughput for t in active_bs])
        overloaded = sum(1 for t in active_bs if t.current_load > 0.8)

        self.kpi_log.append({
            "tick": self.tick,
            "avg_latency": round(avg_latency, 3),
            "avg_load": round(avg_load, 3),
            "avg_throughput": round(avg_throughput, 2),
            "overloaded_nodes": overloaded,
            "sync_latency_ms": round(self.sync_latency_ms, 4),
            "ai_enabled": self.simulator.ai_enabled
        })

        if len(self.kpi_log) > 500:
            self.kpi_log.pop(0)

    def predict_load(self, bs_id, steps_ahead=5):
        """
        Simple moving average prediction of future load.
        Will be replaced by LSTM in Layer 3.
        For now gives the twin predictive capability.
        """
        history = self.bs_history.get(bs_id, [])
        if len(history) < 3:
            return None

        recent_loads = [h["load"] for h in history[-10:]]
        predicted = np.mean(recent_loads)

        # Store prediction back into twin
        if bs_id in self.bs_twins:
            self.bs_twins[bs_id].predicted_load = predicted
            self.bs_twins[bs_id].predicted_latency = 1.0 + predicted ** 2 * 20

        return predicted

    def detect_anomaly(self, bs_id, threshold=2.0):
        """
        IDS & Z-score based anomaly detection.
        Flags nodes behaving unexpectedly or classified as under threat.
        """
        twin = self.bs_twins.get(bs_id)
        if twin and twin.threat_level != "NORMAL":
            return True

        history = self.bs_history.get(bs_id, [])
        if len(history) < 10:
            return False

        loads = [h["load"] for h in history]
        mean = np.mean(loads)
        std = np.std(loads)

        if std == 0:
            return False

        current_load = self.bs_twins[bs_id].current_load
        z_score = abs(current_load - mean) / std

        self.bs_twins[bs_id].anomaly_score = round(z_score, 3)
        return z_score > threshold

    def what_if(self, bs_id, hypothetical_load):
        """
        What-if analysis — query the twin with a hypothetical state.
        'What would latency be if load on BS_2 was 0.9?'
        Does NOT touch the real simulator.
        """
        predicted_latency = 1.0 + hypothetical_load ** 2 * 20
        predicted_throughput = self.bs_twins[bs_id].total_throughput * (1 - hypothetical_load)
        return {
            "bs_id": bs_id,
            "hypothetical_load": hypothetical_load,
            "predicted_latency_ms": round(predicted_latency, 3),
            "predicted_throughput_mbps": round(predicted_throughput, 2)
        }

    def get_network_health(self):
        """
        Returns a single 0-100 health score for the entire network.
        Used in dashboard header.
        """
        active_bs = [t for t in self.bs_twins.values() if t.is_active]
        if not active_bs:
            return 0

        avg_load = np.mean([t.current_load for t in active_bs])
        avg_latency = np.mean([t.latency for t in active_bs])

        # Health degrades with load and latency
        load_penalty = avg_load * 50
        latency_penalty = min(avg_latency / 25.0, 1.0) * 50
        health = 100 - load_penalty - latency_penalty
        return round(max(0, health), 1)

    def get_twin_summary(self):
        """Returns a readable summary of current twin state"""
        return {
            "tick": self.tick,
            "network_health": self.get_network_health(),
            "active_base_stations": sum(1 for t in self.bs_twins.values() if t.is_active),
            "active_edge_servers": sum(1 for t in self.es_twins.values() if t.is_active),
            "active_ues": sum(1 for t in self.ue_twins.values() if t.is_active),
            "sync_latency_ms": self.sync_latency_ms,
            "last_sync_tick": self.last_sync_tick
        }