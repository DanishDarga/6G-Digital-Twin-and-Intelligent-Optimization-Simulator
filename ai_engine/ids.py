import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random

# ── MLP Threat Classifier ───────────────────────────────────────────────────

class EdgeIDSClassifier(nn.Module):
    """
    Lightweight MLP classifier running in the digital twin.
    Inputs:
        0: current_load (0.0 to 1.0)
        1: latency_norm (0.0 to 1.0)
        2: sinr_norm (0.0 to 1.0)
        3: throughput_norm (0.0 to 1.0)
        4: ue_ratio (0.0 to 1.0)
    Outputs:
        3 classes: [NORMAL (0), DDOS_ATTACK (1), JAMMING_ATTACK (2)]
    """
    def __init__(self, input_size=5, hidden_size=16, output_size=3):
        super(EdgeIDSClassifier, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 8),
            nn.ReLU(),
            nn.Linear(8, output_size)
        )

    def forward(self, x):
        return self.network(x)


# ── Intrusion Detection System Manager ────────────────────────────────────────

class IntrusionDetectionSystem:
    def __init__(self):
        self.model = EdgeIDSClassifier()
        self.is_trained = False
        self.classes = ["NORMAL", "DDOS", "JAMMING"]

    def normalize_inputs(self, load, latency, avg_sinr, avg_throughput, ue_ratio):
        """Scale inputs to 0.0 - 1.0 range for the PyTorch model"""
        latency_norm = min(max(latency / 25.0, 0.0), 1.0)
        # Map SINR range [-20dB, 30dB] to [0.0, 1.0]
        sinr_norm = min(max((avg_sinr + 20.0) / 50.0, 0.0), 1.0)
        throughput_norm = min(max(avg_throughput / 5000.0, 0.0), 1.0)
        
        return [
            min(max(load, 0.0), 1.0),
            latency_norm,
            sinr_norm,
            throughput_norm,
            min(max(ue_ratio, 0.0), 1.0)
        ]

    def generate_synthetic_data(self, samples_per_class=400):
        """Generates synthetic network metrics representing Normal, DDoS, and Jamming states"""
        X = []
        Y = []

        # Helper to simulate capacity: C = B * log2(1 + SNR)
        def calc_throughput(sinr_db):
            sinr_linear = 10 ** (sinr_db / 10.0)
            return 400.0 * np.log2(1.0 + sinr_linear)

        for _ in range(samples_per_class):
            # Class 0: Normal
            load = random.uniform(0.1, 0.6)
            latency = 1.0 + (load ** 2) * 20.0 + random.uniform(-0.5, 0.5)
            sinr = random.uniform(12.0, 28.0)
            throughput = calc_throughput(sinr) * random.uniform(0.8, 1.2)
            ue_ratio = random.uniform(0.05, 0.4)
            X.append(self.normalize_inputs(load, latency, sinr, throughput, ue_ratio))
            Y.append(0)

            # Class 1: DDoS Attack
            load = random.uniform(0.85, 1.0)
            latency = 1.0 + (load ** 2) * 20.0 + random.uniform(1.0, 5.0)
            sinr = random.uniform(8.0, 24.0)
            throughput = calc_throughput(sinr) * random.uniform(0.6, 1.0)
            ue_ratio = random.uniform(0.6, 1.0)
            X.append(self.normalize_inputs(load, latency, sinr, throughput, ue_ratio))
            Y.append(1)

            # Class 2: Jamming Attack
            load = random.uniform(0.0, 0.3)
            latency = random.uniform(8.0, 18.0) # High latency relative to low load due to loss/timeouts
            sinr = random.uniform(-15.0, 3.0) # Jammed SINR
            throughput = calc_throughput(sinr) * random.uniform(0.0, 0.3)
            ue_ratio = random.uniform(0.0, 0.2)
            X.append(self.normalize_inputs(load, latency, sinr, throughput, ue_ratio))
            Y.append(2)

        return torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.long)

    def train(self, epochs=100, lr=0.01):
        """Train the classifier dynamically in-memory"""
        print("[IDS] Generating synthetic training dataset...")
        X, Y = self.generate_synthetic_data()

        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        print(f"[IDS] Training EdgeIDSClassifier for {epochs} epochs...")
        self.model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            outputs = self.model(X)
            loss = criterion(outputs, Y)
            loss.backward()
            optimizer.step()

        self.is_trained = True
        print("[IDS] Training complete. Model is ready.")

    def classify_node(self, load, latency, avg_sinr, avg_throughput, ue_ratio):
        """
        Runs inference to classify the threat state of a base station.
        Returns:
            label (str): "NORMAL", "DDOS", or "JAMMING"
            confidence (float): Probability score of the classified label (0.0 to 1.0)
        """
        if not self.is_trained:
            return "NORMAL", 1.0

        features = self.normalize_inputs(load, latency, avg_sinr, avg_throughput, ue_ratio)
        x = torch.tensor([features], dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():
            logits = self.model(x)
            probabilities = torch.softmax(logits, dim=1)[0]
            confidence, predicted_idx = torch.max(probabilities, dim=0)

        return self.classes[predicted_idx.item()], float(confidence.item())
