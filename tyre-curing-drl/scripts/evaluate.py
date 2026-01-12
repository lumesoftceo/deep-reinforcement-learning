"""
Evaluation script for comparing DRL agent against baseline controllers.

Generates comparison plots and performance metrics.
"""

import os
import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from stable_baselines3 import SAC
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.environment.curing_env import TyreCuringEnv
from src.baselines.pid_controller import PIDController, FixedProfileController


def evaluate_agent(
    env: TyreCuringEnv,
    agent,
    n_episodes: int = 100,
    deterministic: bool = True,
    desc: str = "Evaluating"
) -> List[Dict]:
    """
    Evaluate an agent over multiple episodes.
    
    Args:
        env: Environment to evaluate in
        agent: Agent with predict() method or callable
        n_episodes: Number of evaluation episodes
        deterministic: Use deterministic actions
        desc: Progress bar description
        
    Returns:
        List of episode results
    """
    results = []
    
    for _ in tqdm(range(n_episodes), desc=desc):
        obs, info = env.reset()
        done = False
        episode_reward = 0
        
        while not done:
            if hasattr(agent, 'predict'):
                action, _ = agent.predict(obs, deterministic=deterministic)
            else:
                action = agent(obs, env)
            
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward
        
        summary = env.get_episode_summary()
        summary['episode_reward'] = episode_reward
        results.append(summary)
    
    return results


def compute_statistics(results: List[Dict]) -> Dict:
    """Compute aggregate statistics from evaluation results."""
    success_rate = np.mean([r['success'] for r in results])
    
    successful_results = [r for r in results if r['success']]
    if successful_results:
        avg_energy = np.mean([r['total_energy'] for r in successful_results])
        std_energy = np.std([r['total_energy'] for r in successful_results])
        avg_steps = np.mean([r['total_steps'] for r in successful_results])
        std_steps = np.std([r['total_steps'] for r in successful_results])
    else:
        avg_energy = std_energy = avg_steps = std_steps = float('nan')
    
    return {
        'success_rate': success_rate * 100,
        'avg_energy': avg_energy,
        'std_energy': std_energy,
        'avg_steps': avg_steps,
        'std_steps': std_steps,
        'avg_reward': np.mean([r['episode_reward'] for r in results]),
        'avg_cure_degree': np.mean([r['final_cure_degree'] for r in results])
    }


def plot_comparison(
    drl_results: List[Dict],
    pid_results: List[Dict],
    fixed_results: List[Dict],
    output_dir: str
):
    """Generate comparison plots."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    colors = ['#2ecc71', '#3498db', '#e74c3c']  # Green, Blue, Red
    
    # 1. Energy Comparison Box Plot
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    
    # Energy distribution
    energy_data = [
        [r['total_energy'] for r in drl_results if r['success']],
        [r['total_energy'] for r in pid_results if r['success']],
        [r['total_energy'] for r in fixed_results if r['success']]
    ]
    
    ax = axes[0]
    bp = ax.boxplot(energy_data, labels=['DRL (SAC)', 'PID', 'Fixed Profile'],
                    patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel('Energy Consumed (kJ)')
    ax.set_title('Energy Efficiency Comparison')
    
    # Cycle time distribution
    time_data = [
        [r['total_steps'] for r in drl_results if r['success']],
        [r['total_steps'] for r in pid_results if r['success']],
        [r['total_steps'] for r in fixed_results if r['success']]
    ]
    
    ax = axes[1]
    bp = ax.boxplot(time_data, labels=['DRL (SAC)', 'PID', 'Fixed Profile'],
                    patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel('Cycle Time (steps)')
    ax.set_title('Cycle Time Comparison')
    
    # Success rate bar chart
    ax = axes[2]
    success_rates = [
        np.mean([r['success'] for r in drl_results]) * 100,
        np.mean([r['success'] for r in pid_results]) * 100,
        np.mean([r['success'] for r in fixed_results]) * 100
    ]
    bars = ax.bar(['DRL (SAC)', 'PID', 'Fixed Profile'], success_rates, color=colors)
    ax.set_ylabel('Success Rate (%)')
    ax.set_title('Cure Success Rate')
    ax.set_ylim(0, 105)
    for bar, rate in zip(bars, success_rates):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{rate:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/comparison_boxplots.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Sample Episode Trajectories
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Get a successful episode from each
    drl_episode = next((r for r in drl_results if r['success']), drl_results[0])
    pid_episode = next((r for r in pid_results if r['success']), pid_results[0])
    fixed_episode = next((r for r in fixed_results if r['success']), fixed_results[0])
    
    # Temperature trajectories
    ax = axes[0, 0]
    for episode, label, color in [
        (drl_episode, 'DRL', colors[0]),
        (pid_episode, 'PID', colors[1]),
        (fixed_episode, 'Fixed', colors[2])
    ]:
        temps = [h['temperature'] for h in episode['history']]
        ax.plot(temps, label=label, color=color, linewidth=2)
    ax.axhline(y=160, color='gray', linestyle='--', label='Target')
    ax.set_xlabel('Step')
    ax.set_ylabel('Temperature (°C)')
    ax.set_title('Temperature Profile')
    ax.legend()
    
    # Cure degree trajectories
    ax = axes[0, 1]
    for episode, label, color in [
        (drl_episode, 'DRL', colors[0]),
        (pid_episode, 'PID', colors[1]),
        (fixed_episode, 'Fixed', colors[2])
    ]:
        cures = [h['cure_degree'] for h in episode['history']]
        ax.plot(cures, label=label, color=color, linewidth=2)
    ax.axhline(y=0.95, color='gray', linestyle='--', label='Target')
    ax.set_xlabel('Step')
    ax.set_ylabel('Degree of Cure')
    ax.set_title('Cure Progress')
    ax.legend()
    
    # Cumulative energy
    ax = axes[1, 0]
    for episode, label, color in [
        (drl_episode, 'DRL', colors[0]),
        (pid_episode, 'PID', colors[1]),
        (fixed_episode, 'Fixed', colors[2])
    ]:
        energies = [h['energy'] for h in episode['history']]
        ax.plot(energies, label=label, color=color, linewidth=2)
    ax.set_xlabel('Step')
    ax.set_ylabel('Cumulative Energy (kJ)')
    ax.set_title('Energy Consumption')
    ax.legend()
    
    # Pressure trajectories
    ax = axes[1, 1]
    for episode, label, color in [
        (drl_episode, 'DRL', colors[0]),
        (pid_episode, 'PID', colors[1]),
        (fixed_episode, 'Fixed', colors[2])
    ]:
        pressures = [h['pressure'] for h in episode['history']]
        ax.plot(pressures, label=label, color=color, linewidth=2)
    ax.set_xlabel('Step')
    ax.set_ylabel('Pressure (bar)')
    ax.set_title('Pressure Profile')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/trajectory_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Plots saved to {output_dir}/")


def print_results_table(
    drl_stats: Dict,
    pid_stats: Dict,
    fixed_stats: Dict
):
    """Print formatted results table."""
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)
    
    headers = ['Metric', 'DRL (SAC)', 'PID', 'Fixed Profile']
    rows = [
        ['Success Rate (%)', f"{drl_stats['success_rate']:.1f}", 
         f"{pid_stats['success_rate']:.1f}", f"{fixed_stats['success_rate']:.1f}"],
        ['Avg Energy (kJ)', f"{drl_stats['avg_energy']:.1f} ± {drl_stats['std_energy']:.1f}",
         f"{pid_stats['avg_energy']:.1f} ± {pid_stats['std_energy']:.1f}",
         f"{fixed_stats['avg_energy']:.1f} ± {fixed_stats['std_energy']:.1f}"],
        ['Avg Cycle Time', f"{drl_stats['avg_steps']:.1f} ± {drl_stats['std_steps']:.1f}",
         f"{pid_stats['avg_steps']:.1f} ± {pid_stats['std_steps']:.1f}",
         f"{fixed_stats['avg_steps']:.1f} ± {fixed_stats['std_steps']:.1f}"],
        ['Avg Final Cure', f"{drl_stats['avg_cure_degree']:.3f}",
         f"{pid_stats['avg_cure_degree']:.3f}", f"{fixed_stats['avg_cure_degree']:.3f}"],
    ]
    
    # Print table
    col_widths = [20, 18, 18, 18]
    header_line = " | ".join(h.center(w) for h, w in zip(headers, col_widths))
    print(header_line)
    print("-" * len(header_line))
    
    for row in rows:
        print(" | ".join(val.center(w) for val, w in zip(row, col_widths)))
    
    # Calculate improvements
    print("\n" + "-" * 70)
    print("IMPROVEMENTS vs Fixed Profile Baseline:")
    
    if not np.isnan(fixed_stats['avg_energy']) and not np.isnan(drl_stats['avg_energy']):
        energy_improvement = (fixed_stats['avg_energy'] - drl_stats['avg_energy']) / fixed_stats['avg_energy'] * 100
        time_improvement = (fixed_stats['avg_steps'] - drl_stats['avg_steps']) / fixed_stats['avg_steps'] * 100
        
        print(f"  • Energy Reduction (DRL vs Fixed): {energy_improvement:.1f}%")
        print(f"  • Cycle Time Reduction (DRL vs Fixed): {time_improvement:.1f}%")
    
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description='Evaluate Tyre Curing Models')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--episodes', type=int, default=100, help='Number of evaluation episodes')
    parser.add_argument('--output', type=str, default='results/evaluation', help='Output directory')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()
    
    np.random.seed(args.seed)
    
    # Create environment
    env = TyreCuringEnv(max_steps=200)
    
    # Load trained DRL agent
    print(f"Loading model from {args.model}...")
    drl_agent = SAC.load(args.model)
    
    # Create baseline controllers
    pid_controller = PIDController()
    fixed_controller = FixedProfileController()
    
    # Evaluate all agents
    print("\nEvaluating agents...")
    drl_results = evaluate_agent(env, drl_agent, args.episodes, desc="DRL Agent")
    
    env.reset(seed=args.seed)  # Reset with same seed for fair comparison
    pid_results = evaluate_agent(env, pid_controller, args.episodes, desc="PID Controller")
    
    env.reset(seed=args.seed)
    fixed_results = evaluate_agent(env, fixed_controller, args.episodes, desc="Fixed Profile")
    
    # Compute statistics
    drl_stats = compute_statistics(drl_results)
    pid_stats = compute_statistics(pid_results)
    fixed_stats = compute_statistics(fixed_results)
    
    # Print results
    print_results_table(drl_stats, pid_stats, fixed_stats)
    
    # Generate plots
    plot_comparison(drl_results, pid_results, fixed_results, args.output)
    
    # Save detailed results
    results_df = pd.DataFrame({
        'agent': ['DRL'] * len(drl_results) + ['PID'] * len(pid_results) + ['Fixed'] * len(fixed_results),
        'success': [r['success'] for r in drl_results + pid_results + fixed_results],
        'energy': [r['total_energy'] for r in drl_results + pid_results + fixed_results],
        'steps': [r['total_steps'] for r in drl_results + pid_results + fixed_results],
        'cure_degree': [r['final_cure_degree'] for r in drl_results + pid_results + fixed_results]
    })
    results_df.to_csv(f'{args.output}/detailed_results.csv', index=False)
    print(f"\nDetailed results saved to {args.output}/detailed_results.csv")


if __name__ == "__main__":
    main()
