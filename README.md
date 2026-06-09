# RL AMD Trainer

Reinforcement learning training framework on AMD Instinct GPUs. Train PPO, SAC, DQN and more with vectorized environments and ROCm-accelerated simulation.

## Supported Algorithms

- **PPO (Proximal Policy Optimization)** — On-policy, stable gradient updates
- **SAC (Soft Actor-Critic)** — Off-policy, maximum entropy framework
- **DQN (Deep Q-Network)** — Value-based with experience replay
- **A2C (Advantage Actor-Critic)** — Synchronous on-policy parallel training

## Features

- **Vectorized Environments on GPU** — Run thousands of parallel environments on a single GPU
- **ROCm-Optimized Custom CUDA Kernels via HIP** — Fused environment step kernels for CDNA3
- **Distributed RL with RCCL** — Multi-GPU rollout collection and gradient aggregation
- **Gymnasium Compatible** — Drop-in replacement for any Gymnasium environment
- **Auto Hyperparameter Tuning** — Built-in Optuna integration
- **Checkpointing and Resumption** — Save and resume from any training step

## Installation

```bash
pip install rl-amd-trainer

# Or install from source
git clone https://github.com/syakielnaru/rl-amd-trainer.git
cd rl-amd-trainer
pip install -e ".[atari,mujoco]"
```

### Prerequisites

- AMD ROCm 6.0+ (tested on MI300X, MI250X)
- PyTorch 2.3+ with ROCm support
- Gymnasium 0.29+
- Python 3.10+

## Quick Start

### Train CartPole with PPO (5 Lines)

```python
from rl_amd_trainer import PPO, make_vec_env

env = make_vec_env("CartPole-v1", num_envs=64, device="cuda")
agent = PPO(env, hidden_dim=256, learning_rate=3e-4)
agent.train(total_timesteps=100_000)
agent.evaluate(num_episodes=100)
agent.save("ppo_cartpole")
```

### SAC on Continuous Control

```python
from rl_amd_trainer import SAC, make_vec_env

env = make_vec_env("HalfCheetah-v4", num_envs=32, device="cuda")
agent = SAC(env, hidden_dim=512, buffer_size=1_000_000, gamma=0.99)
agent.train(total_timesteps=1_000_000, eval_every=10_000)
```

### Distributed PPO Across 4 GPUs

```python
from rl_amd_trainer import PPO, make_vec_env, DistributedTrainer

env = make_vec_env("BreakoutNoFrameskip-v4", num_envs=256, device="cuda")
agent = PPO(env, cnn_policy=True, learning_rate=2.5e-4)
dist = DistributedTrainer(agent, num_gpus=4)
dist.train(total_timesteps=10_000_000)
```

## Benchmarks

### PPO Training on Atari Breakout

| GPU | SPS (steps/sec) | Time to 10M steps | Mean Reward |
|-----|-----------------|-------------------|-------------|
| MI300X (ROCm) | — | — | — |
| A100 80GB (CUDA) | — | — | — |
| MI250X (ROCm) | — | — | — |

*Benchmarks will be updated with real measurements. Contributions welcome!*

## Citation

```bibtex
@software{rl_amd_trainer,
  title={RL AMD Trainer: Reinforcement Learning on AMD GPUs},
  author={Bram Abram},
  year={2026},
  url={https://github.com/syakielnaru/rl-amd-trainer}
}
```

## License

MIT License
