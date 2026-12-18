import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
import os

# ── Custom Gymnasium Environment wrapping the Digital Twin ────────────────────

class Network6GEnv(gym.Env):
    """
    Custom RL environment where:
    - The Digital Twin is the world model
    - State  = current network metrics (load, latency, UE count per node)
    - Action = load balancing factors per base station
    - Reward = low latency + high throughput + no overloaded nodes
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, simulator, twin):
        super().__init__()
        self.simulator = simulator
        self.twin = twin

        self.num_bs = len(simulator.base_stations)
        self.num_es = len(simulator.edge_servers)

        # Observation space: state vector from simulator
        # 3 values per BS (load, latency_norm, ue_ratio) + 1 per ES (compute_load)
        obs_size = self.num_bs * 3 + self.num_es
        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(obs_size,),
            dtype=np.float32
        )

        # Action space: one continuous value per BS
        # Each value is a load shift factor between 0.5 and 1.5
        # < 1.0 means offload (reduce load), > 1.0 means accept more load
        self.action_space = spaces.Box(
            low=0.5, high=1.5,
            shape=(self.num_bs,),
            dtype=np.float32
        )

        self.max_steps = 200
        self.current_step = 0
        self.bs_ids = list(simulator.base_stations.keys())

    def _get_obs(self):
        return self.simulator.get_state_vector()

    def _get_info(self):
        return {
            "tick": self.simulator.tick,
            "health": self.twin.get_network_health(),
            "avg_latency": np.mean([
                bs.latency for bs in self.simulator.base_stations.values()
            ])
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0

        # Reset simulator state (keep topology, reset metrics)
        for bs in self.simulator.base_stations.values():
            bs.current_load = 0.0
            bs.latency = 1.0
            bs.connected_ues = []
            bs.is_active = True
        for es in self.simulator.edge_servers.values():
            es.current_compute_load = 0.0
        for ue in self.simulator.ues.values():
            ue.connected_bs = None

        # Run a few ticks to warm up state before agent starts
        self.simulator.ai_enabled = False
        for _ in range(5):
            self.simulator.step()
            self.twin.sync()
        self.simulator.ai_enabled = True

        return self._get_obs(), self._get_info()

    def step(self, action):
        self.current_step += 1

        # Convert action array to dict for simulator
        action_dict = {
            self.bs_ids[i]: float(action[i])
            for i in range(self.num_bs)
        }

        # Apply AI action to simulator
        self.simulator.apply_ai_action(action_dict)

        # Advance simulation one tick
        self.simulator.step()
        self.twin.sync()

        # Get new observation
        obs = self._get_obs()

        # ── Reward Function ───────────────────────────────────────────────────
        # Goal: minimize latency, maximize throughput, avoid overload

        active_bs = [bs for bs in self.simulator.base_stations.values() if bs.is_active]

        avg_latency = np.mean([bs.latency for bs in active_bs])
        avg_load = np.mean([bs.current_load for bs in active_bs])
        avg_throughput = np.mean([bs.total_throughput for bs in active_bs])

        # Latency penalty — normalized to 0-1 range (max expected latency 25ms)
        latency_penalty = avg_latency / 25.0

        # Overload penalty — heavily penalize any BS above 80% load
        overload_penalty = sum(
            1.0 for bs in active_bs if bs.current_load > 0.8
        ) / len(active_bs)

        # Throughput reward — normalized
        throughput_reward = min(avg_throughput / 5000.0, 1.0)

        # Load balance reward — reward uniform distribution of load
        loads = [bs.current_load for bs in active_bs]
        load_std = np.std(loads)
        balance_reward = 1.0 - min(load_std * 2, 1.0)

        # Final reward
        reward = (
            -2.0 * latency_penalty
            - 3.0 * overload_penalty
            + 1.0 * throughput_reward
            + 1.0 * balance_reward
        )

        # Termination conditions
        terminated = False
        truncated = self.current_step >= self.max_steps

        # Terminate early if network collapses (all nodes overloaded)
        if avg_load > 0.95:
            terminated = True
            reward -= 10.0  # large penalty for collapse

        info = self._get_info()
        info["reward"] = reward
        info["avg_load"] = avg_load

        return obs, reward, terminated, truncated, info

    def render(self, mode="human"):
        info = self._get_info()
        print(f"Tick {info['tick']} | Health: {info['health']}% | "
              f"Avg Latency: {info['avg_latency']:.2f}ms")


# ── RL Agent Manager ──────────────────────────────────────────────────────────

class RLAgentManager:
    def __init__(self, simulator, twin):
        self.simulator = simulator
        self.twin = twin
        self.env = Network6GEnv(simulator, twin)
        self.model = None
        self.model_path = "data/ppo_6g_agent"
        self.is_trained = False
        self.training_rewards = []

    def validate_env(self):
        """Check environment is correctly defined"""
        print("Validating environment...")
        check_env(self.env, warn=True)
        print("Environment is valid.")

    def train(self, total_timesteps=10000, progress_bar=True):
        """
        Train PPO agent on the 6G network environment.
        10000 timesteps takes about 1-2 minutes on CPU.
        """
        print(f"Training PPO agent for {total_timesteps} timesteps...")

        self.model = PPO(
            policy="MlpPolicy",
            env=self.env,
            learning_rate=3e-4,
            n_steps=512,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            verbose=1,
            tensorboard_log="data/tensorboard_logs"
        )

        self.model.learn(
            total_timesteps=total_timesteps,
            progress_bar=progress_bar
        )

        self.is_trained = True
        self.save()
        print("Training complete. Model saved.")

    def save(self):
        os.makedirs("data", exist_ok=True)
        self.model.save(self.model_path)
        print(f"Model saved to {self.model_path}")

    def load(self):
        if os.path.exists(self.model_path + ".zip"):
            self.model = PPO.load(self.model_path, env=self.env)
            self.is_trained = True
            print(f"Model loaded from {self.model_path}")
            return True
        print("No saved model found. Train first.")
        return False

    def get_action(self, obs=None):
        """
        Get action from trained agent for current network state.
        Called every tick when AI is enabled in dashboard.
        """
        # Safe fallback: PPO model expects exactly 5 base stations and 3 edge servers
        if len(self.simulator.base_stations) != 5 or len(self.simulator.edge_servers) != 3:
            return {bs_id: 1.0 for bs_id in self.simulator.base_stations}

        if not self.is_trained or self.model is None:
            # Return neutral action (no change) if not trained
            return {bs_id: 1.0 for bs_id in self.simulator.base_stations}

        if obs is None:
            obs = self.simulator.get_state_vector()

        action, _ = self.model.predict(obs, deterministic=True)

        return {
            list(self.simulator.base_stations.keys())[i]: float(action[i])
            for i in range(len(self.simulator.base_stations))
        }

    def evaluate(self, num_episodes=3):
        """
        Run evaluation episodes and return average reward.
        Used to compare AI vs baseline performance.
        """
        if not self.is_trained:
            print("Agent not trained yet.")
            return

        print(f"\nEvaluating agent over {num_episodes} episodes...")
        episode_rewards = []

        for ep in range(num_episodes):
            obs, _ = self.env.reset()
            total_reward = 0
            done = False

            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = self.env.step(action)
                total_reward += reward
                done = terminated or truncated

            episode_rewards.append(total_reward)
            print(f"Episode {ep + 1} | Total Reward: {total_reward:.2f} | "
                  f"Final Health: {info['health']}%")

        avg_reward = np.mean(episode_rewards)
        print(f"\nAverage Reward: {avg_reward:.2f}")
        return avg_reward