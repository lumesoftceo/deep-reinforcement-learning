# Tyre Curing Process Optimization using Deep Reinforcement Learning

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A proof-of-concept demonstrating how Deep Reinforcement Learning (DRL) can optimize the tyre vulcanization/curing process for energy efficiency, cycle time reduction, and quality consistency.

**Industry Application**: Tyre Manufacturing | **Technology**: Deep RL (SAC/PPO) | **Framework**: Gymnasium + Stable-Baselines3

## 🎯 Business Problem

Tyre curing (vulcanization) is one of the most energy-intensive steps in tyre manufacturing:
- **Energy Cost**: Curing accounts for ~30% of total manufacturing energy
- **Quality Sensitivity**: Under-curing leads to weak tyres; over-curing degrades rubber properties
- **Process Variability**: Rubber compound variations, ambient conditions, and mold wear require adaptive control

Traditional PID controllers use fixed profiles that cannot adapt to these variations.

## 💡 Solution: DRL-Based Adaptive Control

A DRL agent learns optimal temperature-pressure-time profiles by:
- Observing current cure state (temperature, degree of cure, energy consumed)
- Taking actions (adjust heater power, pressure)
- Maximizing reward (quality + energy efficiency + speed)

## 📊 Expected Benefits

| Metric | Baseline | DRL-Optimized | Improvement |
|--------|----------|---------------|-------------|
| Energy per cycle | 100 units | 90-95 units | 5-10% |
| Cycle time | 100% | 92-97% | 3-8% |
| Quality consistency | σ = 5% | σ = 2% | 60% |

## 🏗️ Project Structure

```
tyre-curing-drl/
├── README.md
├── requirements.txt
├── setup.py
├── src/
│   ├── __init__.py
│   ├── environment/
│   │   ├── __init__.py
│   │   ├── curing_env.py          # Custom Gym environment
│   │   └── curing_physics.py      # Thermodynamic simulation
│   ├── agents/
│   │   ├── __init__.py
│   │   └── train.py               # DRL training script
│   ├── baselines/
│   │   ├── __init__.py
│   │   └── pid_controller.py      # Traditional PID baseline
│   └── utils/
│       ├── __init__.py
│       └── visualization.py       # Plotting utilities
├── configs/
│   └── default_config.yaml        # Hyperparameters
├── notebooks/
│   └── analysis.ipynb             # Results analysis
├── scripts/
│   ├── train.py                   # Training entrypoint
│   ├── evaluate.py                # Evaluation script
│   └── demo.py                    # Interactive demo
└── results/
    └── .gitkeep
```

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/lume-software/tyre-curing-drl.git
cd tyre-curing-drl
pip install -r requirements.txt
pip install -e .
```

### Train the Agent

```bash
python scripts/train.py --config configs/default_config.yaml
```

### Evaluate Performance

```bash
python scripts/evaluate.py --model results/best_model.zip --episodes 100
```

### Interactive Demo

```bash
python scripts/demo.py
```

## 🔬 Technical Details

### Environment Specification

- **State Space** (6 dimensions):
  - Current temperature (normalized)
  - Target temperature
  - Degree of cure (0-1)
  - Time elapsed (normalized)
  - Energy consumed (normalized)
  - Pressure level

- **Action Space** (2 continuous):
  - Heater power adjustment (-1 to +1)
  - Pressure adjustment (-1 to +1)

- **Reward Function**:
  ```
  R = w1 * quality_score + w2 * energy_efficiency + w3 * time_bonus - w4 * penalties
  ```

### Algorithm

We use **Soft Actor-Critic (SAC)** for its:
- Sample efficiency
- Stability with continuous actions
- Entropy regularization for exploration

## 📈 Results

Training curves and comparison plots are generated in `results/` after training.

## 🏭 Deployment Considerations

For production deployment at manufacturing facilities:
1. **Digital Twin Integration**: Connect to plant historian for real process data
2. **Safety Constraints**: Add hard limits on temperature/pressure
3. **Gradual Rollout**: Shadow mode → Single press → Plant-wide
4. **Continuous Learning**: Online adaptation to new rubber compounds

## 📄 License

MIT License - see [LICENSE](LICENSE) file.

## 👥 Authors

**Lume Software Private Limited**  
Mumbai, India  
[Contact for enterprise solutions]

---

*This POC demonstrates Lume Software's capabilities in applying cutting-edge AI/ML to industrial process optimization.*
