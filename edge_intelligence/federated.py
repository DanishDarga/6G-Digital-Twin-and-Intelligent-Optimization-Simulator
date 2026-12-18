import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List
import copy

# ── Local Model Architecture (runs on each edge node) ─────────────────────────

class EdgeLoadPredictor(nn.Module):
    """
    Lightweight neural network deployed on each edge server.
    Predicts next-tick load from recent history.
    This is the model that gets trained locally and federated.
    """
    def __init__(self, input_size=10, hidden_size=32, output_size=1):
        super(EdgeLoadPredictor, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 16),
            nn.ReLU(),
            nn.Linear(16, output_size),
            nn.Sigmoid()    # Output is normalized load 0-1
        )

    def forward(self, x):
        return self.network(x)


# ── Federated Client (one per edge node) ─────────────────────────────────────

class FederatedClient:
    """
    Represents one edge server participating in federated learning.
    Trains locally on its own data, never shares raw data.
    Only shares model weight updates with the central server.
    """
    def __init__(self, client_id, es_id, twin, input_size=10):
        self.client_id = client_id
        self.es_id = es_id
        self.twin = twin
        self.input_size = input_size

        self.model = EdgeLoadPredictor(input_size=input_size)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.loss_fn = nn.MSELoss()

        self.local_epochs = 3
        self.training_loss = 0.0
        self.round_number = 0
        self.data_points_used = 0

    def _prepare_local_data(self):
        """
        Build training data from this edge server's connected BS history.
        X = last 10 ticks of load values
        Y = next tick load (what we want to predict)
        """
        # Collect history from all BS connected to this edge server
        all_sequences = []
        for bs_id, history in self.twin.bs_history.items():
            if len(history) < self.input_size + 1:
                continue
            loads = [h["load"] for h in history]
            for i in range(len(loads) - self.input_size):
                x = loads[i:i + self.input_size]
                y = loads[i + self.input_size]
                all_sequences.append((x, y))

        if not all_sequences:
            return None, None

        X = torch.tensor([s[0] for s in all_sequences], dtype=torch.float32)
        Y = torch.tensor([[s[1]] for s in all_sequences], dtype=torch.float32)
        return X, Y

    def train_local(self):
        """
        Train on local data for a few epochs.
        This happens entirely on the edge node — no data leaves.
        """
        X, Y = self._prepare_local_data()
        if X is None or len(X) == 0:
            return 0.0

        self.model.train()
        total_loss = 0.0
        self.data_points_used = len(X)

        for epoch in range(self.local_epochs):
            self.optimizer.zero_grad()
            predictions = self.model(X)
            loss = self.loss_fn(predictions, Y)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()

        self.training_loss = total_loss / self.local_epochs
        self.round_number += 1
        return self.training_loss

    def get_weights(self):
        """Return model weights to send to central server"""
        return copy.deepcopy(self.model.state_dict())

    def set_weights(self, weights):
        """Receive aggregated weights from central server"""
        self.model.load_state_dict(copy.deepcopy(weights))

    def predict(self, recent_loads: List[float]):
        """
        Use local model to predict next load.
        Called by the digital twin for predictions.
        """
        if len(recent_loads) < self.input_size:
            return None
        x = torch.tensor(
            [recent_loads[-self.input_size:]],
            dtype=torch.float32
        )
        self.model.eval()
        with torch.no_grad():
            prediction = self.model(x)
        return float(prediction.item())


# ── Federated Server (central aggregator) ────────────────────────────────────

class FederatedServer:
    """
    Central aggregator that:
    1. Collects weight updates from all edge clients
    2. Aggregates using FedAvg algorithm
    3. Sends global model back to all clients
    Never sees raw data from any client.
    """
    def __init__(self, input_size=10):
        self.global_model = EdgeLoadPredictor(input_size=input_size)
        self.round_number = 0
        self.aggregation_history = []

    def aggregate(self, client_weights: List[Dict], client_sizes: List[int]):
        """
        FedAvg: weighted average of client model weights.
        Clients with more data points get more influence.
        """
        total_size = sum(client_sizes)
        if total_size == 0:
            return

        # Initialize aggregated weights as zeros
        aggregated = copy.deepcopy(client_weights[0])
        for key in aggregated:
            aggregated[key] = torch.zeros_like(aggregated[key])

        # Weighted sum
        for weights, size in zip(client_weights, client_sizes):
            weight_factor = size / total_size
            for key in aggregated:
                aggregated[key] += weights[key] * weight_factor

        # Update global model
        self.global_model.load_state_dict(aggregated)
        self.round_number += 1

        self.aggregation_history.append({
            "round": self.round_number,
            "num_clients": len(client_weights),
            "total_data_points": total_size
        })

        return aggregated

    def get_global_weights(self):
        return copy.deepcopy(self.global_model.state_dict())


# ── Federated Learning Coordinator ───────────────────────────────────────────

class FederatedLearningCoordinator:
    """
    Orchestrates the full federated learning loop.
    Runs on the same machine simulating a distributed system.
    """
    def __init__(self, simulator, twin):
        self.simulator = simulator
        self.twin = twin

        self.input_size = 10
        self.server = FederatedServer(input_size=self.input_size)

        # Create one client per edge server
        self.clients: Dict[str, FederatedClient] = {}
        for i, es_id in enumerate(simulator.edge_servers.keys()):
            client = FederatedClient(
                client_id=f"client_{i}",
                es_id=es_id,
                twin=twin,
                input_size=self.input_size
            )
            self.clients[es_id] = client

        self.fl_round = 0
        self.round_history = []
        self.min_ticks_required = self.input_size + 5

    def is_ready(self):
        """Check if enough history exists to start training"""
        return self.simulator.tick >= self.min_ticks_required

    def update_clients(self):
        """Ensure local clients list matches current edge servers in simulation"""
        es_ids = list(self.simulator.edge_servers.keys())
        # Add missing clients
        for es_id in es_ids:
            if es_id not in self.clients:
                i = len(self.clients)
                client = FederatedClient(
                    client_id=f"client_{i}",
                    es_id=es_id,
                    twin=self.twin,
                    input_size=self.input_size
                )
                self.clients[es_id] = client
        # Remove old clients
        client_ids_to_remove = [es_id for es_id in self.clients if es_id not in es_ids]
        for es_id in client_ids_to_remove:
            del self.clients[es_id]

    def run_round(self):
        """
        Execute one full federated learning round:
        1. Broadcast global model to all clients
        2. Each client trains locally
        3. Clients send weights back
        4. Server aggregates (FedAvg)
        5. Broadcast updated global model
        """
        if not self.is_ready():
            return None

        self.update_clients()
        self.fl_round += 1
        global_weights = self.server.get_global_weights()

        # Step 1: Send global model to all clients
        for client in self.clients.values():
            client.set_weights(global_weights)

        # Step 2 & 3: Local training + collect weights
        client_weights = []
        client_sizes = []
        client_losses = {}

        for es_id, client in self.clients.items():
            loss = client.train_local()
            client_weights.append(client.get_weights())
            client_sizes.append(max(client.data_points_used, 1))
            client_losses[es_id] = round(loss, 6)

        # Step 4: Aggregate
        self.server.aggregate(client_weights, client_sizes)

        # Step 5: Distribute updated global model
        new_global = self.server.get_global_weights()
        for client in self.clients.values():
            client.set_weights(new_global)

        # Update twin predictions using federated model
        self._update_twin_predictions()

        result = {
            "fl_round": self.fl_round,
            "client_losses": client_losses,
            "avg_loss": round(np.mean(list(client_losses.values())), 6),
            "num_clients": len(self.clients)
        }
        self.round_history.append(result)
        return result

    def _update_twin_predictions(self):
        """
        Use the federated model to update predictions in the digital twin.
        This is where FL and Digital Twin connect.
        """
        for bs_id, history in self.twin.bs_history.items():
            if len(history) < self.input_size:
                continue
            recent_loads = [h["load"] for h in history[-self.input_size:]]

            # Use the first available client for prediction
            first_client = list(self.clients.values())[0]
            predicted = first_client.predict(recent_loads)

            if predicted is not None and bs_id in self.twin.bs_twins:
                self.twin.bs_twins[bs_id].predicted_load = round(predicted, 4)
                self.twin.bs_twins[bs_id].predicted_latency = round(
                    1.0 + predicted ** 2 * 20, 3
                )

    def get_summary(self):
        if not self.round_history:
            return {"fl_round": 0, "status": "not started"}
        latest = self.round_history[-1]
        return {
            "fl_round": latest["fl_round"],
            "avg_loss": latest["avg_loss"],
            "num_clients": latest["num_clients"],
            "converged": latest["avg_loss"] < 0.01
        }