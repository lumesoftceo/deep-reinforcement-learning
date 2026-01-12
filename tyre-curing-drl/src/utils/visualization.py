"""
Visualization utilities for Tyre Curing DRL.

Provides functions for plotting training curves, episode trajectories,
and interactive dashboards.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import List, Dict, Optional
import pandas as pd


def plot_training_curves(
    log_path: str,
    save_path: Optional[str] = None,
    window: int = 100
):
    """
    Plot training curves from tensorboard logs or CSV.
    
    Args:
        log_path: Path to log directory or CSV file
        save_path: Path to save figure
        window: Moving average window
    """
    # Try loading from CSV
    try:
        df = pd.read_csv(f"{log_path}/progress.csv")
    except:
        print(f"Could not load logs from {log_path}")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Episode reward
    if 'rollout/ep_rew_mean' in df.columns:
        ax = axes[0, 0]
        rewards = df['rollout/ep_rew_mean'].values
        ax.plot(rewards, alpha=0.3, color='blue')
        ax.plot(pd.Series(rewards).rolling(window).mean(), color='blue', linewidth=2)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Mean Episode Reward')
        ax.set_title('Training Reward')
        ax.grid(True, alpha=0.3)
    
    # Episode length
    if 'rollout/ep_len_mean' in df.columns:
        ax = axes[0, 1]
        lengths = df['rollout/ep_len_mean'].values
        ax.plot(lengths, alpha=0.3, color='green')
        ax.plot(pd.Series(lengths).rolling(window).mean(), color='green', linewidth=2)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Mean Episode Length')
        ax.set_title('Episode Duration')
        ax.grid(True, alpha=0.3)
    
    # Actor/Critic loss
    if 'train/actor_loss' in df.columns:
        ax = axes[1, 0]
        ax.plot(df['train/actor_loss'].values, label='Actor', alpha=0.7)
        if 'train/critic_loss' in df.columns:
            ax.plot(df['train/critic_loss'].values, label='Critic', alpha=0.7)
        ax.set_xlabel('Training Step')
        ax.set_ylabel('Loss')
        ax.set_title('Training Losses')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Entropy
    if 'train/ent_coef' in df.columns:
        ax = axes[1, 1]
        ax.plot(df['train/ent_coef'].values, color='purple')
        ax.set_xlabel('Training Step')
        ax.set_ylabel('Entropy Coefficient')
        ax.set_title('Entropy (Exploration)')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved training curves to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_episode(
    history: List[Dict],
    title: str = "Episode Trajectory",
    save_path: Optional[str] = None
):
    """
    Plot detailed trajectory for a single episode.
    
    Args:
        history: List of step dictionaries from environment
        title: Plot title
        save_path: Path to save figure
    """
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.25)
    
    steps = [h['step'] for h in history]
    temps = [h['temperature'] for h in history]
    pressures = [h['pressure'] for h in history]
    cures = [h['cure_degree'] for h in history]
    energies = [h['energy'] for h in history]
    
    # Temperature profile
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(steps, temps, 'r-', linewidth=2, label='Actual')
    ax.axhline(y=160, color='gray', linestyle='--', label='Target')
    ax.fill_between(steps, 150, 170, alpha=0.2, color='green', label='Optimal Zone')
    ax.set_xlabel('Step')
    ax.set_ylabel('Temperature (°C)')
    ax.set_title('Temperature Profile')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Pressure profile
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(steps, pressures, 'b-', linewidth=2, label='Actual')
    ax.axhline(y=15, color='gray', linestyle='--', label='Target')
    ax.set_xlabel('Step')
    ax.set_ylabel('Pressure (bar)')
    ax.set_title('Pressure Profile')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Cure progress
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(steps, cures, 'g-', linewidth=2)
    ax.axhline(y=0.95, color='red', linestyle='--', label='Target (95%)')
    ax.set_xlabel('Step')
    ax.set_ylabel('Degree of Cure')
    ax.set_title('Vulcanization Progress')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Energy consumption
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(steps, energies, 'purple', linewidth=2)
    ax.set_xlabel('Step')
    ax.set_ylabel('Cumulative Energy (kJ)')
    ax.set_title('Energy Consumption')
    ax.grid(True, alpha=0.3)
    
    # Actions (if available)
    if 'action' in history[0]:
        actions = [h['action'] for h in history]
        heater_actions = [a[0] for a in actions]
        pressure_actions = [a[1] for a in actions]
        
        ax = fig.add_subplot(gs[2, 0])
        ax.plot(steps, heater_actions, 'r-', alpha=0.7, label='Heater')
        ax.set_xlabel('Step')
        ax.set_ylabel('Action Value')
        ax.set_title('Heater Control Actions')
        ax.set_ylim(-1.1, 1.1)
        ax.grid(True, alpha=0.3)
        
        ax = fig.add_subplot(gs[2, 1])
        ax.plot(steps, pressure_actions, 'b-', alpha=0.7, label='Pressure')
        ax.set_xlabel('Step')
        ax.set_ylabel('Action Value')
        ax.set_title('Pressure Control Actions')
        ax.set_ylim(-1.1, 1.1)
        ax.grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=14, fontweight='bold')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved episode plot to {save_path}")
    else:
        plt.show()
    
    plt.close()


def create_dashboard(
    results: Dict,
    save_path: Optional[str] = None
):
    """
    Create a summary dashboard for presentation.
    
    Args:
        results: Dictionary with DRL, PID, and Fixed results
        save_path: Path to save figure
    """
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle('Tyre Curing Optimization - DRL Performance Dashboard', 
                 fontsize=16, fontweight='bold')
    
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
    colors = {'DRL': '#2ecc71', 'PID': '#3498db', 'Fixed': '#e74c3c'}
    
    # Key metrics cards (text boxes)
    ax = fig.add_subplot(gs[0, 0])
    ax.axis('off')
    
    metrics_text = f"""
    DRL Agent Performance
    ━━━━━━━━━━━━━━━━━━━━━
    
    Energy Savings: {results.get('energy_savings', 'N/A')}%
    
    Cycle Time Reduction: {results.get('time_savings', 'N/A')}%
    
    Success Rate: {results.get('success_rate', 'N/A')}%
    
    Consistency (σ): {results.get('consistency', 'N/A')}
    """
    ax.text(0.5, 0.5, metrics_text, transform=ax.transAxes, fontsize=12,
            verticalalignment='center', horizontalalignment='center',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    # Placeholder for other dashboard components
    ax = fig.add_subplot(gs[0, 1:])
    ax.text(0.5, 0.5, 'Training Convergence Curve\n(Populated after training)',
            ha='center', va='center', fontsize=12)
    ax.set_title('Learning Progress')
    
    ax = fig.add_subplot(gs[1, 0])
    ax.text(0.5, 0.5, 'Energy Distribution\n(Populated after evaluation)',
            ha='center', va='center', fontsize=12)
    ax.set_title('Energy Efficiency')
    
    ax = fig.add_subplot(gs[1, 1])
    ax.text(0.5, 0.5, 'Cycle Time Distribution\n(Populated after evaluation)',
            ha='center', va='center', fontsize=12)
    ax.set_title('Cycle Time')
    
    ax = fig.add_subplot(gs[1, 2])
    ax.text(0.5, 0.5, 'Quality Metrics\n(Populated after evaluation)',
            ha='center', va='center', fontsize=12)
    ax.set_title('Cure Quality')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved dashboard to {save_path}")
    else:
        plt.show()
    
    plt.close()
