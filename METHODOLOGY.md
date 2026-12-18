# 6G Digital Twin & Intelligent Optimization Simulator: Methodology & Architecture

This document provides a comprehensive overview of the 6G network simulation, digital twin framework, and the deep/reinforcement learning layers implemented within the project.

---

## 1. System Architecture

The project features a modular, layered architecture designed to model 6G cell network coordination, real-time observation shadowing, optimization, and threat classification:

```mermaid
graph TD
    subgraph Simulation Layer
        Sim[Network6GSimulator] -->|3GPP Signal Modeling & Mobility| UE[User Equipments]
        Sim -->|Physical State| BS[Base Stations]
        Sim -->|Compute Load| ES[Edge Servers]
    end

    subgraph Digital Twin Layer
        Twin[Digital Twin Engine] -.->|Read-Only Mirror| Sim
        Twin -->|Anomaly Classification| IDS[Intrusion Detection System]
        Twin -->|What-If Analytics| Analysis[What-If Analysis Engine]
    end

    subgraph Optimization & Intelligence Layer
        RL[RL Agent Manager - PPO] -->|Load Balancing Actions| Sim
        FL[Federated Learning Coordinator] -->|Local Load Predictors| ES
        FL -->|FedAvg Aggregation| Central[Global Load Predictor]
        Central -.->|Forecast Updates| Twin
    end

    subgraph Service & Interface Layer
        Server[FastAPI Server] <-->|WebSockets / Command API| Dashboard[Cyberpunk HUD Dashboard]
        Server -->|Metric & Incident Logs| DB[(SQLite Database)]
    end
```

---

## 2. Component Directory Layout

* **`simulator/`**
  * [`network.py`](file:///c:/Users/danis/Desktop/Minor/simulator/network.py): Physical channel calculations (3GPP path loss, SINR, Shannon capacity), base station models, and UE mobility.
* **`digital_twin/`**
  * [`twin.py`](file:///c:/Users/danis/Desktop/Minor/digital_twin/twin.py): Passive state mirroring, historical telemetry buffering, prediction APIs, and What-If analysis sandboxing.
* **`ai_engine/`**
  * [`rl_agent.py`](file:///c:/Users/danis/Desktop/Minor/ai_engine/rl_agent.py): Gymnasium wrapper (`Network6GEnv`) and Stable-Baselines3 PPO load-balancing policy.
  * [`ids.py`](file:///c:/Users/danis/Desktop/Minor/ai_engine/ids.py): PyTorch Multi-Layer Perceptron (MLP) classification network for cyber threat detection (Normal, DDoS, Jamming).
* **`edge_intelligence/`**
  * [`federated.py`](file:///c:/Users/danis/Desktop/Minor/edge_intelligence/federated.py): Federated Learning coordination implementing local MLP predictors on edge nodes and centralized weight aggregation.
* **`dashboard/`**
  * [`index.html`](file:///c:/Users/danis/Desktop/Minor/dashboard/index.html): Responsive CSS grid dashboard with real-time canvas visualization and control panels.
* **`database_manager.py`**: SQLite logging manager for analytical metrics and security incident reports.
* **`server.py`**: Entry point for FastAPI, WebSocket stream scheduler, and API controllers.

---

## 3. Technical Implementation & Methodology

### A. Network Simulation & Physical Modeling
* **High-Frequency Channels**: Configured to model mmWave/sub-THz parameters (Carrier Frequency: $28\text{ GHz}$, Bandwidth: $400\text{ MHz}$, Transmit Power: $30\text{ dBm}$, Thermal Noise: $-90\text{ dBm}$).
* **3GPP TR 38.901 Urban Macro (UMa) Path Loss**: Signals decay as a function of 3D distance and carrier frequency:
  $$\text{Path Loss (dB)} = 32.4 + 20 \log_{10}(f_{\text{GHz}}) + 30 \log_{10}(d_{\text{meters}})$$
* **SINR & Throughput**: Throughput is dynamically updated using the Shannon capacity formula:
  $$C = B \log_2(1 + \text{SINR}_{\text{linear}})$$
* **Mobility & Handovers**: Mobile users follow a Random Waypoint Mobility model. At every tick, UEs measure SINR across all active base stations and perform a **handover** to connect to the node with the highest SINR.

### B. Digital Twin Shadowing
* **Continuous State Mirroring**: Collects data from the live simulation at each tick to maintain synchronized twin models.
* **What-If Sandbox**: Evaluates hypothetical loads on base stations to return latency and throughput projections, helping operators inspect limits before rolling out configuration updates:
  $$\text{Predicted Latency} = 1.0 + (\text{Hypothetical Load})^2 \times 20$$
* **Network Health Index**: A single index representing current network performance:
  $$\text{Health} = 100 - (\text{Avg Load} \times 50) - \left(\min\left(\frac{\text{Avg Latency}}{25.0}, 1.0\right) \times 50\right)$$

### C. Reinforcement Learning Optimization
* **Observation Space**: Flat array mapping the load, normalized latency, and connected UE ratios per base station, alongside compute loads on connected edge servers.
* **Action Space**: Continuous load balancing adjustment factors $[0.5, 1.5]$ for each base station.
* **Reward Function**: Optimizes network efficiency by penalizing high latency, base station overloading ($>80\%$), and network collapse, while rewarding throughput and balanced load distribution:
  $$\text{Reward} = -2.0 \times \text{Latency Penalty} - 3.0 \times \text{Overload Penalty} + 1.0 \times \text{Throughput Reward} + 1.0 \times \text{Balance Reward}$$
* **Model**: Proximal Policy Optimization (PPO) using a Multi-Layer Perceptron (MLP) policy network.

### D. Security & Intrusion Detection System (IDS)
* **Threat Classification Network**: A PyTorch MLP model (`EdgeIDSClassifier`) mapping 5 features (load, latency, SINR, throughput, and UE ratio) to three classes: `NORMAL`, `DDOS`, or `JAMMING`.
* **Automated Mitigation**: When a base station is flagged as compromised and mitigation is active, the simulator rejects client connections to that node, routing traffic to neighboring safe stations.

### E. Privacy-Preserving Federated Learning
* **Local Forecasting**: Edge nodes train local forecasting models (`EdgeLoadPredictor`) to predict next-tick load metrics using local rolling history.
* **FedAvg Aggregation**: Coordinates training rounds across client edge servers. Parameters are aggregated using the **Federated Averaging (FedAvg)** algorithm, weighted by data volumes:
  $$w_{\text{global}} = \sum_{k=1}^{K} \frac{n_k}{n} w_k$$
  The global model weights are then distributed back to edge nodes and used by the digital twin for predictive analytics.

---

## 4. Execution & Interaction Flow

```
[Simulation Step]
       │
       ▼
[Sync Digital Twin] ────────► [Evaluate Intrusion Classifier (MLP)]
       │                                     │
       ▼                                     ▼
[Identify Anomalies] ◄───────────────────────┘
       │
       ├────────────────► [Twin Mode / Normal Mode Checks]
       │
       ▼
[Apply AI Optimization] ◄───── [Evaluate PPO Agent (Resource Shift)]
       │
       ▼
[Log & Broadcast] ──────────► [SQLite Sync / WebSocket Push to HUD]
       │
       ▼
[FL Trigger (Every 10 Ticks)] ──► [Clients Local Train] ──► [FedAvg Update]
```

1. **Step**: The physical simulation advances. Users move and handovers are processed.
2. **Sync**: The digital twin grabs a snapshot of simulator telemetry.
3. **Classify**: The twin runs the IDS network to evaluate cyber threats.
4. **Optimize**: If AI is enabled, the PPO agent performs load balancing.
5. **Log & Push**: The backend records telemetry to the SQLite database and broadcasts JSON updates via WebSockets to the web dashboard.
6. **Federate**: Every 10 ticks, local forecasting models are retrained and aggregated.
