import simpy
import networkx as nx
import numpy as np
import random

# ── Constants (3GPP TR 38.901 simplified 6G parameters) ──────────────────────
CARRIER_FREQUENCY_GHZ = 28        # mmWave / sub-THz band
BANDWIDTH_MHZ = 400               # 6G channel bandwidth
TX_POWER_DBM = 30                 # Base station transmit power
NOISE_FIGURE_DB = 7               # Receiver noise figure
THERMAL_NOISE_DBM = -90           # Thermal noise floor
MAX_QUEUE_SIZE = 100              # Max packets per node queue
SIMULATION_TICK = 1.0             # Seconds per simulation step

# ── Path Loss Model (3GPP TR 38.901 UMa) ─────────────────────────────────────
def calculate_path_loss(distance_m):
    """
    Urban Macro (UMa) path loss model from 3GPP TR 38.901
    Valid for distances 10m to 5000m
    """
    if distance_m < 10:
        distance_m = 10
    d = distance_m
    f = CARRIER_FREQUENCY_GHZ
    path_loss_db = 32.4 + 20 * np.log10(f) + 30 * np.log10(d)
    return path_loss_db

def calculate_sinr(distance_m, interference_dbm=-95):
    """
    Calculate Signal-to-Interference-plus-Noise Ratio
    Returns SINR in dB
    """
    path_loss = calculate_path_loss(distance_m)
    received_power_dbm = TX_POWER_DBM - path_loss
    noise_and_interference = 10 * np.log10(
        10 ** (THERMAL_NOISE_DBM / 10) + 10 ** (interference_dbm / 10)
    )
    sinr_db = received_power_dbm - noise_and_interference
    return sinr_db

def calculate_throughput(sinr_db, bandwidth_mhz=BANDWIDTH_MHZ):
    """
    Shannon capacity theorem: C = B * log2(1 + SNR)
    Returns throughput in Mbps
    """
    sinr_linear = 10 ** (sinr_db / 10)
    throughput_mbps = bandwidth_mhz * np.log2(1 + sinr_linear)
    return round(throughput_mbps, 2)

# ── Node Definitions ──────────────────────────────────────────────────────────
class BaseStation:
    def __init__(self, node_id, x, y, coverage_radius=200):
        self.node_id = node_id
        self.x = x
        self.y = y
        self.coverage_radius = coverage_radius
        self.connected_ues = []
        self.current_load = 0.0        # 0.0 to 1.0
        self.queue_length = 0
        self.is_active = True
        self.total_throughput = 0.0    # Mbps
        self.latency = 0.0             # ms
        self.attack_state = None       # None, 'ddos', or 'jamming'

    def get_position(self):
        return (self.x, self.y)

class EdgeServer:
    def __init__(self, node_id, x, y, compute_capacity=100):
        self.node_id = node_id
        self.x = x
        self.y = y
        self.compute_capacity = compute_capacity   # arbitrary units
        self.current_compute_load = 0.0
        self.connected_base_stations = []
        self.is_active = True
        self.latency = 0.0
        self.processed_tasks = 0

class UserEquipment:
    def __init__(self, ue_id, x, y, speed=1.5):
        self.ue_id = ue_id
        self.x = x
        self.y = y
        self.speed = speed             # m/s
        self.connected_bs = None
        self.sinr = 0.0
        self.throughput = 0.0
        self.is_active = True
        self.direction = random.uniform(0, 2 * np.pi)   # radians

    def move(self, area_size=500):
        """Random waypoint mobility model"""
        self.x += self.speed * np.cos(self.direction)
        self.y += self.speed * np.sin(self.direction)

        # Bounce off boundaries
        if self.x < 0 or self.x > area_size:
            self.direction = np.pi - self.direction
            self.x = max(0, min(area_size, self.x))
        if self.y < 0 or self.y > area_size:
            self.direction = -self.direction
            self.y = max(0, min(area_size, self.y))

# ── Core Network Simulator ────────────────────────────────────────────────────
class Network6GSimulator:
    def __init__(self, num_base_stations=5, num_edge_servers=3, num_ues=10, area_size=500):
        self.area_size = area_size
        self.num_base_stations = num_base_stations
        self.num_edge_servers = num_edge_servers
        self.num_ues = num_ues

        self.base_stations = {}
        self.edge_servers = {}
        self.ues = {}
        self.topology = nx.Graph()

        self.tick = 0
        self.traffic_multiplier = 1.0    # controlled by dashboard slider
        self.ai_enabled = False           # toggled by dashboard
        self.current_ai_factors = {}
        self.auto_mitigation = False      # toggled by dashboard

        self.kpi_history = {
            "tick": [],
            "avg_latency": [],
            "avg_throughput": [],
            "avg_load": [],
            "handovers": []
        }
        self.handover_count = 0

        self._build_topology()

    def _build_topology(self):
        """Create network nodes and connect them"""

        # Place base stations in a grid-like pattern with some randomness
        positions = [
            (125, 125), (375, 125), (250, 250),
            (125, 375), (375, 375)
        ]
        for i in range(self.num_base_stations):
            x, y = positions[i]
            x += random.uniform(-20, 20)
            y += random.uniform(-20, 20)
            bs = BaseStation(f"BS_{i}", x, y)
            self.base_stations[bs.node_id] = bs
            self.topology.add_node(bs.node_id, type="base_station", pos=(x, y))

        # Place edge servers
        edge_positions = [(150, 250), (250, 150), (350, 350)]
        for i in range(self.num_edge_servers):
            x, y = edge_positions[i]
            es = EdgeServer(f"ES_{i}", x, y)
            self.edge_servers[es.node_id] = es
            self.topology.add_node(es.node_id, type="edge_server", pos=(x, y))

        # Connect each base station to nearest edge server
        for bs_id, bs in self.base_stations.items():
            nearest_es = min(
                self.edge_servers.values(),
                key=lambda es: np.hypot(bs.x - es.x, bs.y - es.y)
            )
            dist = np.hypot(bs.x - nearest_es.x, bs.y - nearest_es.y)
            latency = dist / 1000 * 10    # rough latency in ms
            self.topology.add_edge(bs_id, nearest_es.node_id, latency=latency, weight=latency)
            nearest_es.connected_base_stations.append(bs_id)

        # Connect base stations to neighbors within 300m
        bs_list = list(self.base_stations.values())
        for i in range(len(bs_list)):
            for j in range(i + 1, len(bs_list)):
                dist = np.hypot(bs_list[i].x - bs_list[j].x, bs_list[i].y - bs_list[j].y)
                if dist < 300:
                    latency = dist / 1000 * 5
                    self.topology.add_edge(
                        bs_list[i].node_id, bs_list[j].node_id,
                        latency=latency, weight=latency
                    )

        # Spawn UEs at random positions
        for i in range(self.num_ues):
            x = random.uniform(0, self.area_size)
            y = random.uniform(0, self.area_size)
            ue = UserEquipment(f"UE_{i}", x, y)
            self.ues[ue.ue_id] = ue

    def set_num_ues(self, num_ues):
        """Dynamically adjust the number of active UEs in the simulation"""
        num_ues = max(1, num_ues)
        current_count = len(self.ues)

        if num_ues < current_count:
            # Remove excess UEs
            ue_ids = list(self.ues.keys())
            ue_ids_to_remove = ue_ids[num_ues:]
            for ue_id in ue_ids_to_remove:
                # Remove from connected base stations
                ue = self.ues[ue_id]
                if ue.connected_bs and ue.connected_bs in self.base_stations:
                    bs = self.base_stations[ue.connected_bs]
                    if ue_id in bs.connected_ues:
                        bs.connected_ues.remove(ue_id)
                del self.ues[ue_id]
        elif num_ues > current_count:
            # Spawn new UEs
            for i in range(current_count, num_ues):
                ue_id = f"UE_{i}"
                # Find unique ID if there is any collision/gap
                idx = i
                while ue_id in self.ues:
                    idx += 1
                    ue_id = f"UE_{idx}"
                x = random.uniform(0, self.area_size)
                y = random.uniform(0, self.area_size)
                ue = UserEquipment(ue_id, x, y)
                self.ues[ue_id] = ue

        self.num_ues = num_ues

    def _get_distance(self, ue, bs):
        return np.hypot(ue.x - bs.x, ue.y - bs.y)

    def _connect_ues_to_best_bs(self):
        """Connect each UE to the base station with best SINR"""
        handovers = 0
        for ue in self.ues.values():
            if not ue.is_active:
                continue
            best_bs = None
            best_sinr = -999
            for bs in self.base_stations.values():
                if not bs.is_active:
                    continue
                # If auto-mitigation is ON and BS is compromised, reject connections
                if self.auto_mitigation and bs.attack_state is not None:
                    continue
                dist = self._get_distance(ue, bs)
                sinr = calculate_sinr(dist)
                # If jammed and not mitigated, signal drops to -10 dB
                if bs.attack_state == "jamming":
                    sinr = -10.0
                if sinr > best_sinr:
                    best_sinr = sinr
                    best_bs = bs

            if best_bs and ue.connected_bs != best_bs.node_id:
                # Handover happened
                if ue.connected_bs is not None:
                    handovers += 1
                    old_bs = self.base_stations.get(ue.connected_bs)
                    if old_bs and ue.ue_id in old_bs.connected_ues:
                        old_bs.connected_ues.remove(ue.ue_id)
                ue.connected_bs = best_bs.node_id
                if ue.ue_id not in best_bs.connected_ues:
                    best_bs.connected_ues.append(ue.ue_id)
            
            if best_bs:
                ue.sinr = best_sinr
                ue.throughput = calculate_throughput(best_sinr)
            else:
                # Disconnect from current base station if it's no longer reachable/mitigated
                if ue.connected_bs is not None:
                    old_bs = self.base_stations.get(ue.connected_bs)
                    if old_bs and ue.ue_id in old_bs.connected_ues:
                        old_bs.connected_ues.remove(ue.ue_id)
                ue.connected_bs = None
                ue.sinr = -99.0
                ue.throughput = 0.0
        return handovers

    def _update_base_station_metrics(self):
        """Calculate load and latency for each base station"""
        for bs in self.base_stations.values():
            if not bs.is_active:
                bs.current_load = 0.0
                bs.latency = 0.0
                continue
            
            # If DDoS attack is active, simulate saturated load and latency
            if bs.attack_state == "ddos":
                bs.current_load = 1.0
                bs.latency = 25.0
                bs.total_throughput = sum(
                    self.ues[ue_id].throughput
                    for ue_id in bs.connected_ues
                    if ue_id in self.ues
                )
                continue

            num_connected = len(bs.connected_ues)
            # Load increases with traffic multiplier
            raw_load = (num_connected / max(self.num_ues, 1)) * self.traffic_multiplier
            
            # Apply AI factor if enabled and action is present
            if self.ai_enabled and hasattr(self, 'current_ai_factors') and bs.node_id in self.current_ai_factors:
                raw_load *= self.current_ai_factors[bs.node_id]

            bs.current_load = min(raw_load, 1.0)

            # Latency model: base 1ms + congestion penalty
            congestion_penalty = bs.current_load ** 2 * 20
            bs.latency = 1.0 + congestion_penalty

            # Throughput = sum of connected UE throughputs
            bs.total_throughput = sum(
                self.ues[ue_id].throughput
                for ue_id in bs.connected_ues
                if ue_id in self.ues
            )

    def _update_edge_server_metrics(self):
        """Update edge server compute load"""
        for es in self.edge_servers.values():
            connected_bs_loads = [
                self.base_stations[bs_id].current_load
                for bs_id in es.connected_base_stations
                if bs_id in self.base_stations
            ]
            if connected_bs_loads:
                es.current_compute_load = min(np.mean(connected_bs_loads) * self.traffic_multiplier, 1.0)
            es.latency = 0.5 + es.current_compute_load * 10

    def apply_ai_action(self, action):
        """
        Apply RL agent action to the network.
        Action is a dict: {bs_id: load_shift_factor}
        AI redistributes load across base stations.
        """
        if not self.ai_enabled:
            self.current_ai_factors = {}
            return
        self.current_ai_factors = action

    def step(self):
        """Advance simulation by one tick"""
        self.tick += 1

        # Move UEs (increase speed during handover scenario to speed up events)
        ue_speed = 6.0 if self.traffic_multiplier == 1.5 else 1.5
        for ue in self.ues.values():
            ue.speed = ue_speed
            ue.move(self.area_size)

        # Connect UEs to best base station
        handovers = self._connect_ues_to_best_bs()
        self.handover_count += handovers

        # Update metrics
        self._update_base_station_metrics()
        self._update_edge_server_metrics()

        # Record KPIs
        active_bs = [bs for bs in self.base_stations.values() if bs.is_active]
        avg_latency = np.mean([bs.latency for bs in active_bs]) if active_bs else 0
        avg_throughput = np.mean([bs.total_throughput for bs in active_bs]) if active_bs else 0
        avg_load = np.mean([bs.current_load for bs in active_bs]) if active_bs else 0

        self.kpi_history["tick"].append(self.tick)
        self.kpi_history["avg_latency"].append(round(avg_latency, 3))
        self.kpi_history["avg_throughput"].append(round(avg_throughput, 2))
        self.kpi_history["avg_load"].append(round(avg_load, 3))
        self.kpi_history["handovers"].append(handovers)

        return {
            "tick": self.tick,
            "avg_latency": avg_latency,
            "avg_throughput": avg_throughput,
            "avg_load": avg_load,
            "handovers": handovers
        }

    def get_state_vector(self):
        """
        Returns a flat numpy array representing current network state.
        Used as observation input for the RL agent.
        """
        state = []
        for bs in self.base_stations.values():
            state.append(bs.current_load)
            state.append(bs.latency / 25.0)      # normalize
            state.append(len(bs.connected_ues) / self.num_ues)
        for es in self.edge_servers.values():
            state.append(es.current_compute_load)
        return np.array(state, dtype=np.float32)

    def get_topology_data(self):
        """Returns node and edge data for visualization"""
        nodes = []
        for bs_id, bs in self.base_stations.items():
            nodes.append({
                "id": bs_id, "type": "base_station",
                "x": bs.x, "y": bs.y,
                "load": bs.current_load,
                "latency": bs.latency,
                "active": bs.is_active,
                "connected_ues": len(bs.connected_ues),
                "attack_state": bs.attack_state
            })
        for es_id, es in self.edge_servers.items():
            nodes.append({
                "id": es_id, "type": "edge_server",
                "x": es.x, "y": es.y,
                "load": es.current_compute_load,
                "latency": es.latency,
                "active": es.is_active,
                "connected_ues": 0
            })
        edges = []
        for u, v, data in self.topology.edges(data=True):
            edges.append({"source": u, "target": v, "latency": data.get("latency", 0)})
        return {"nodes": nodes, "edges": edges}

    def update_node_position(self, node_id, x, y):
        """Updates the position of an existing node"""
        if node_id in self.base_stations:
            bs = self.base_stations[node_id]
            bs.x, bs.y = x, y
            self.topology.nodes[node_id]['pos'] = (x, y)
        elif node_id in self.edge_servers:
            es = self.edge_servers[node_id]
            es.x, es.y = x, y
            self.topology.nodes[node_id]['pos'] = (x, y)

    def add_node(self, node_type, x, y):
        """Adds a new node (base_station or edge_server) at the specified coordinates"""
        if node_type == "base_station":
            node_id = f"BS_{len(self.base_stations)}"
            while node_id in self.base_stations:
                node_id = f"BS_{random.randint(10, 99)}"
            bs = BaseStation(node_id, x, y)
            self.base_stations[node_id] = bs
            self.topology.add_node(node_id, type="base_station", pos=(x, y))
            self.num_base_stations += 1
            return node_id
        elif node_type == "edge_server":
            node_id = f"ES_{len(self.edge_servers)}"
            while node_id in self.edge_servers:
                node_id = f"ES_{random.randint(10, 99)}"
            es = EdgeServer(node_id, x, y)
            self.edge_servers[node_id] = es
            self.topology.add_node(node_id, type="edge_server", pos=(x, y))
            self.num_edge_servers += 1
            return node_id

    def rebuild_topology(self):
        """Re-evaluates and rebuilds the topology graph links and node associations based on current positions"""
        self.topology.clear_edges()
        
        # Reset connections list in edge servers
        for es in self.edge_servers.values():
            es.connected_base_stations = []

        # Connect each base station to nearest edge server
        for bs_id, bs in self.base_stations.items():
            if not self.edge_servers:
                continue
            nearest_es = min(
                self.edge_servers.values(),
                key=lambda es: np.hypot(bs.x - es.x, bs.y - es.y)
            )
            dist = np.hypot(bs.x - nearest_es.x, bs.y - nearest_es.y)
            latency = dist / 1000 * 10    # rough latency in ms
            self.topology.add_edge(bs_id, nearest_es.node_id, latency=latency, weight=latency)
            nearest_es.connected_base_stations.append(bs_id)

        # Connect base stations to neighbors within 300m
        bs_list = list(self.base_stations.values())
        for i in range(len(bs_list)):
            for j in range(i + 1, len(bs_list)):
                dist = np.hypot(bs_list[i].x - bs_list[j].x, bs_list[i].y - bs_list[j].y)
                if dist < 300:
                    latency = dist / 1000 * 5
                    self.topology.add_edge(
                        bs_list[i].node_id, bs_list[j].node_id,
                        latency=latency, weight=latency
                    )

    def restore_node(self, node_id):
        """Restore a compromised base station back to normal status"""
        if node_id in self.base_stations:
            self.base_stations[node_id].attack_state = None
            self.base_stations[node_id].is_active = True