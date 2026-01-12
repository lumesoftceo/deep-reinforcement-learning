#!/usr/bin/env python3
"""
Interactive Demo Script for Tyre Curing DRL

Demonstrates the trained agent's behavior with real-time visualization.
Can be run without a trained model to show baseline comparison.
"""

import argparse
import sys
from pathlib import Path
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.environment.curing_env import TyreCuringEnv
from src.baselines.pid_controller import PIDController, FixedProfileController

# Try to import stable-baselines3
try:
    from stable_baselines3 import SAC
    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False
    print("Note: stable-baselines3 not installed. Using baseline controllers only.")


def run_demo(
    model_path: str = None,
    episodes: int = 3,
    render_speed: float = 0.05,
    save_gif: bool = False
):
    """
    Run interactive demonstration.
    
    Args:
        model_path: Path to trained model (optional)
        episodes: Number of episodes to demonstrate
        render_speed: Delay between steps (seconds)
        save_gif: Whether to save animation as GIF
    """
    # Create environment
    env = TyreCuringEnv(max_steps=200)
    
    # Load agent
    if model_path and SB3_AVAILABLE:
        print(f"Loading trained model from {model_path}...")
        agent = SAC.load(model_path)
        agent_name = "DRL Agent (SAC)"
    else:
        print("Using PID controller for demonstration...")
        agent = PIDController()
        agent_name = "PID Controller"
    
    print(f"\n{'='*60}")
    print(f"Tyre Curing Optimization Demo - {agent_name}")
    print(f"{'='*60}\n")
    
    for episode in range(episodes):
        print(f"\n--- Episode {episode + 1}/{episodes} ---\n")
        
        obs, info = env.reset()
        done = False
        step = 0
        
        # Storage for plotting
        history = {
            'temp': [], 'pressure': [], 'cure': [], 
            'energy': [], 'heater': [], 'press_action': []
        }
        
        # Setup live plot
        plt.ion()
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle(f'{agent_name} - Episode {episode + 1}', fontsize=14)
        
        while not done:
            # Get action
            if hasattr(agent, 'predict'):
                action, _ = agent.predict(obs, deterministic=True)
            else:
                action = agent(obs, env)
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step += 1
            
            # Record history
            history['temp'].append(info['temperature'])
            history['pressure'].append(info['pressure'])
            history['cure'].append(info['cure_degree'])
            history['energy'].append(info['total_energy'])
            history['heater'].append(action[0])
            history['press_action'].append(action[1])
            
            # Update plots every 5 steps
            if step % 5 == 0 or done:
                for ax in axes.flat:
                    ax.clear()
                
                steps = list(range(len(history['temp'])))
                
                # Temperature
                axes[0, 0].plot(steps, history['temp'], 'r-', linewidth=2)
                axes[0, 0].axhline(160, color='gray', linestyle='--', alpha=0.7)
                axes[0, 0].set_ylabel('Temperature (°C)')
                axes[0, 0].set_title('Temperature Profile')
                axes[0, 0].set_xlim(0, 200)
                axes[0, 0].set_ylim(0, 200)
                axes[0, 0].grid(True, alpha=0.3)
                
                # Cure progress
                axes[0, 1].plot(steps, history['cure'], 'g-', linewidth=2)
                axes[0, 1].axhline(0.95, color='red', linestyle='--', alpha=0.7)
                axes[0, 1].set_ylabel('Degree of Cure')
                axes[0, 1].set_title('Vulcanization Progress')
                axes[0, 1].set_xlim(0, 200)
                axes[0, 1].set_ylim(0, 1.05)
                axes[0, 1].grid(True, alpha=0.3)
                
                # Energy
                axes[1, 0].plot(steps, history['energy'], 'purple', linewidth=2)
                axes[1, 0].set_xlabel('Step')
                axes[1, 0].set_ylabel('Energy (kJ)')
                axes[1, 0].set_title('Cumulative Energy')
                axes[1, 0].set_xlim(0, 200)
                axes[1, 0].grid(True, alpha=0.3)
                
                # Actions
                axes[1, 1].plot(steps, history['heater'], 'r-', alpha=0.7, label='Heater')
                axes[1, 1].plot(steps, history['press_action'], 'b-', alpha=0.7, label='Pressure')
                axes[1, 1].set_xlabel('Step')
                axes[1, 1].set_ylabel('Action')
                axes[1, 1].set_title('Control Actions')
                axes[1, 1].set_xlim(0, 200)
                axes[1, 1].set_ylim(-1.1, 1.1)
                axes[1, 1].legend(loc='upper right')
                axes[1, 1].grid(True, alpha=0.3)
                
                plt.tight_layout()
                plt.pause(render_speed)
            
            # Print step info
            print(f"\rStep {step:3d} | Temp: {info['temperature']:6.1f}°C | "
                  f"Cure: {info['cure_degree']*100:5.1f}% | "
                  f"Energy: {info['total_energy']:7.1f} kJ | "
                  f"{'SUCCESS!' if info.get('success') else ''}", end='')
        
        # Episode summary
        summary = env.get_episode_summary()
        print(f"\n\nEpisode Complete!")
        print(f"  Final Cure: {summary['final_cure_degree']*100:.1f}%")
        print(f"  Total Energy: {summary['total_energy']:.1f} kJ")
        print(f"  Steps Taken: {summary['total_steps']}")
        print(f"  Success: {'Yes' if summary['success'] else 'No'}")
        
        plt.ioff()
        
        if save_gif:
            plt.savefig(f'demo_episode_{episode+1}.png', dpi=100)
        
        # Wait for user
        if episode < episodes - 1:
            input("\nPress Enter to continue to next episode...")
        
        plt.close()
    
    print("\n" + "="*60)
    print("Demo Complete!")
    print("="*60)


def compare_controllers():
    """Run a quick comparison between all controllers."""
    print("\n" + "="*60)
    print("Controller Comparison (1 episode each)")
    print("="*60 + "\n")
    
    env = TyreCuringEnv(max_steps=200)
    controllers = {
        'PID': PIDController(),
        'Fixed Profile': FixedProfileController()
    }
    
    results = {}
    
    for name, controller in controllers.items():
        obs, _ = env.reset(seed=42)
        done = False
        
        while not done:
            action = controller(obs, env)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        
        summary = env.get_episode_summary()
        results[name] = summary
        
        print(f"{name}:")
        print(f"  Success: {'Yes' if summary['success'] else 'No'}")
        print(f"  Final Cure: {summary['final_cure_degree']*100:.1f}%")
        print(f"  Energy: {summary['total_energy']:.1f} kJ")
        print(f"  Steps: {summary['total_steps']}")
        print()
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description='Interactive Demo for Tyre Curing DRL'
    )
    parser.add_argument(
        '--model', type=str, default=None,
        help='Path to trained model (optional)'
    )
    parser.add_argument(
        '--episodes', type=int, default=1,
        help='Number of episodes to run'
    )
    parser.add_argument(
        '--speed', type=float, default=0.02,
        help='Render speed (seconds per frame)'
    )
    parser.add_argument(
        '--compare', action='store_true',
        help='Compare baseline controllers'
    )
    parser.add_argument(
        '--save-gif', action='store_true',
        help='Save episode as images'
    )
    
    args = parser.parse_args()
    
    if args.compare:
        compare_controllers()
    else:
        run_demo(
            model_path=args.model,
            episodes=args.episodes,
            render_speed=args.speed,
            save_gif=args.save_gif
        )


if __name__ == "__main__":
    main()
