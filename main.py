from simulator.network import Network6GSimulator
from digital_twin.twin import DigitalTwinEngine
from ai_engine.rl_agent import RLAgentManager
from edge_intelligence.federated import FederatedLearningCoordinator

sim = Network6GSimulator(num_base_stations=5, num_edge_servers=3, num_ues=10)
twin = DigitalTwinEngine(sim)
agent = RLAgentManager(sim, twin)
fl = FederatedLearningCoordinator(sim, twin)

# Load pre-trained agent if exists, else train
if not agent.load():
    agent.train(total_timesteps=10000)

print("\n=== Running Full System (50 ticks) ===\n")

sim.ai_enabled = True
sim.traffic_multiplier = 1.0

for tick in range(50):
    # 1. Get AI action and apply it
    obs = sim.get_state_vector()
    action = agent.get_action(obs)
    sim.apply_ai_action(action)

    # 2. Step simulator
    result = sim.step()

    # 3. Sync digital twin
    twin.sync()

    # 4. Run federated learning round every 10 ticks
    fl_result = None
    if tick % 10 == 0 and fl.is_ready():
        fl_result = fl.run_round()

    # Print summary every 10 ticks
    if tick % 10 == 0:
        health = twin.get_network_health()
        fl_summary = fl.get_summary()
        print(f"Tick {result['tick']:03d} | "
              f"Health: {health}% | "
              f"Latency: {result['avg_latency']:.2f}ms | "
              f"Load: {result['avg_load']:.1%} | "
              f"FL Round: {fl_summary['fl_round']} | "
              f"FL Loss: {fl_summary.get('avg_loss', 'N/A')}")

print("\n=== Twin Predictions (FL-powered) ===")
for bs_id, twin_state in twin.bs_twins.items():
    print(f"{bs_id} | current_load={twin_state.current_load:.3f} | "
          f"predicted_load={twin_state.predicted_load:.3f} | "
          f"predicted_latency={twin_state.predicted_latency:.2f}ms")