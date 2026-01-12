"""
Training script for Tyre Curing DRL Agent

Uses Stable-Baselines3 with SAC algorithm for continuous control.
"""

import os
import argparse
import yaml
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC, PPO, TD3
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback,
    CallbackList
)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.environment.curing_env import TyreCuringEnv


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_env(config: dict, seed: int = None):
    """Create the training environment."""
    env = TyreCuringEnv(
        max_steps=config['env']['max_steps'],
        target_cure_degree=config['env']['target_cure_degree'],
        target_temp=config['env']['target_temp'],
        energy_weight=config['env']['energy_weight'],
        time_weight=config['env']['time_weight'],
        quality_weight=config['env']['quality_weight']
    )
    env = Monitor(env)
    if seed is not None:
        env.reset(seed=seed)
    return env


def get_algorithm(algo_name: str):
    """Get algorithm class by name."""
    algorithms = {
        'sac': SAC,
        'ppo': PPO,
        'td3': TD3
    }
    return algorithms.get(algo_name.lower(), SAC)


def train(config: dict, output_dir: str):
    """
    Train the DRL agent.
    
    Args:
        config: Training configuration
        output_dir: Directory to save results
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f"{output_dir}/checkpoints", exist_ok=True)
    os.makedirs(f"{output_dir}/logs", exist_ok=True)
    
    # Save config
    with open(f"{output_dir}/config.yaml", 'w') as f:
        yaml.dump(config, f)
    
    print("=" * 60)
    print("Tyre Curing DRL Training")
    print("=" * 60)
    print(f"Algorithm: {config['training']['algorithm']}")
    print(f"Total timesteps: {config['training']['total_timesteps']:,}")
    print(f"Output directory: {output_dir}")
    print("=" * 60)
    
    # Create vectorized environment
    n_envs = config['training'].get('n_envs', 4)
    
    def make_env(rank):
        def _init():
            env = create_env(config, seed=config['training']['seed'] + rank)
            return env
        return _init
    
    if n_envs > 1:
        env = SubprocVecEnv([make_env(i) for i in range(n_envs)])
    else:
        env = DummyVecEnv([make_env(0)])
    
    # Create evaluation environment
    eval_env = DummyVecEnv([make_env(100)])
    
    # Get algorithm class
    AlgoClass = get_algorithm(config['training']['algorithm'])
    
    # Create model
    model = AlgoClass(
        policy="MlpPolicy",
        env=env,
        learning_rate=config['training']['learning_rate'],
        buffer_size=config['training'].get('buffer_size', 100000),
        batch_size=config['training'].get('batch_size', 256),
        gamma=config['training'].get('gamma', 0.99),
        tau=config['training'].get('tau', 0.005),
        ent_coef=config['training'].get('ent_coef', 'auto'),
        verbose=1,
        tensorboard_log=f"{output_dir}/logs",
        seed=config['training']['seed'],
        device='auto'
    )
    
    # Setup callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=output_dir,
        log_path=f"{output_dir}/logs",
        eval_freq=config['training'].get('eval_freq', 5000),
        n_eval_episodes=config['training'].get('n_eval_episodes', 10),
        deterministic=True,
        render=False
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=config['training'].get('checkpoint_freq', 10000),
        save_path=f"{output_dir}/checkpoints",
        name_prefix="curing_model"
    )
    
    callbacks = CallbackList([eval_callback, checkpoint_callback])
    
    # Train
    print("\nStarting training...")
    model.learn(
        total_timesteps=config['training']['total_timesteps'],
        callback=callbacks,
        progress_bar=True
    )
    
    # Save final model
    model.save(f"{output_dir}/final_model")
    print(f"\nTraining complete! Model saved to {output_dir}/final_model.zip")
    
    # Cleanup
    env.close()
    eval_env.close()
    
    return model


def main():
    parser = argparse.ArgumentParser(description='Train Tyre Curing DRL Agent')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/default_config.yaml',
        help='Path to config file'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output directory (default: results/run_<timestamp>)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Override random seed'
    )
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Override seed if provided
    if args.seed is not None:
        config['training']['seed'] = args.seed
    
    # Set output directory
    if args.output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"results/run_{timestamp}"
    else:
        output_dir = args.output
    
    # Train
    train(config, output_dir)


if __name__ == "__main__":
    main()
