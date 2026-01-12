"""
Tyre Curing Environment for Deep Reinforcement Learning

This environment simulates the vulcanization process where a DRL agent
learns to optimize temperature and pressure profiles for energy efficiency
while maintaining cure quality.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Tuple, Dict, Any, Optional

from .curing_physics import CuringPhysics


class TyreCuringEnv(gym.Env):
    """
    Custom Gymnasium environment for tyre curing optimization.
    
    The agent controls heater power and pressure to achieve optimal curing
    while minimizing energy consumption and cycle time.
    
    State Space (6 dimensions):
        - current_temp: Current mold temperature (normalized 0-1)
        - target_temp: Target curing temperature (normalized 0-1)
        - degree_of_cure: Vulcanization progress (0-1)
        - time_elapsed: Normalized time in cycle (0-1)
        - energy_consumed: Cumulative energy (normalized 0-1)
        - pressure: Current pressure level (normalized 0-1)
    
    Action Space (2 continuous):
        - heater_power: Power adjustment (-1 to +1)
        - pressure_adj: Pressure adjustment (-1 to +1)
    
    Reward Components:
        - Quality reward: Based on final degree of cure
        - Energy penalty: Proportional to energy consumed
        - Time bonus: For completing cure faster
        - Safety penalty: For temperature/pressure violations
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}
    
    def __init__(
        self,
        max_steps: int = 200,
        target_cure_degree: float = 0.95,
        target_temp: float = 160.0,  # Celsius
        min_temp: float = 20.0,
        max_temp: float = 200.0,
        target_pressure: float = 15.0,  # bar
        min_pressure: float = 5.0,
        max_pressure: float = 20.0,
        energy_weight: float = 0.3,
        time_weight: float = 0.2,
        quality_weight: float = 0.5,
        render_mode: Optional[str] = None
    ):
        super().__init__()
        
        self.max_steps = max_steps
        self.target_cure_degree = target_cure_degree
        self.target_temp = target_temp
        self.min_temp = min_temp
        self.max_temp = max_temp
        self.target_pressure = target_pressure
        self.min_pressure = min_pressure
        self.max_pressure = max_pressure
        
        # Reward weights
        self.energy_weight = energy_weight
        self.time_weight = time_weight
        self.quality_weight = quality_weight
        
        self.render_mode = render_mode
        
        # Initialize physics simulator
        self.physics = CuringPhysics(
            target_temp=target_temp,
            target_pressure=target_pressure
        )
        
        # Define action space: [heater_power, pressure_adjustment]
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32
        )
        
        # Define observation space
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(6,),
            dtype=np.float32
        )
        
        # Episode tracking
        self.current_step = 0
        self.temperature = min_temp
        self.pressure = min_pressure
        self.degree_of_cure = 0.0
        self.total_energy = 0.0
        self.history = []
        
    def _normalize_temp(self, temp: float) -> float:
        """Normalize temperature to [0, 1] range."""
        return (temp - self.min_temp) / (self.max_temp - self.min_temp)
    
    def _normalize_pressure(self, pressure: float) -> float:
        """Normalize pressure to [0, 1] range."""
        return (pressure - self.min_pressure) / (self.max_pressure - self.min_pressure)
    
    def _get_observation(self) -> np.ndarray:
        """Construct observation vector."""
        return np.array([
            self._normalize_temp(self.temperature),
            self._normalize_temp(self.target_temp),
            self.degree_of_cure,
            self.current_step / self.max_steps,
            min(self.total_energy / 1000.0, 1.0),  # Normalize energy
            self._normalize_pressure(self.pressure)
        ], dtype=np.float32)
    
    def _calculate_reward(self, done: bool) -> float:
        """
        Calculate reward based on current state.
        
        Reward encourages:
        - Reaching target cure degree
        - Minimizing energy consumption
        - Completing faster
        - Maintaining safe operating conditions
        """
        reward = 0.0
        
        # Step penalty to encourage faster completion
        reward -= 0.01
        
        # Energy penalty (continuous)
        step_energy = self.physics.last_energy_consumption
        reward -= self.energy_weight * (step_energy / 100.0)
        
        # Progress reward
        cure_progress = self.physics.last_cure_rate
        reward += 0.1 * cure_progress
        
        # Temperature tracking reward
        temp_error = abs(self.temperature - self.target_temp) / self.max_temp
        reward -= 0.05 * temp_error
        
        # Safety penalties
        if self.temperature > self.max_temp * 0.95:
            reward -= 0.5  # Overheating penalty
        if self.pressure > self.max_pressure * 0.95:
            reward -= 0.3  # Overpressure penalty
            
        # Terminal rewards
        if done:
            if self.degree_of_cure >= self.target_cure_degree:
                # Success bonus
                quality_score = min(self.degree_of_cure / self.target_cure_degree, 1.0)
                reward += self.quality_weight * 10.0 * quality_score
                
                # Time bonus (faster is better)
                time_ratio = 1.0 - (self.current_step / self.max_steps)
                reward += self.time_weight * 5.0 * time_ratio
                
                # Energy efficiency bonus
                baseline_energy = 800.0  # Expected baseline energy
                energy_savings = max(0, baseline_energy - self.total_energy) / baseline_energy
                reward += self.energy_weight * 5.0 * energy_savings
            else:
                # Failure penalty - didn't reach target cure
                reward -= 5.0 * (self.target_cure_degree - self.degree_of_cure)
                
        return reward
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in the environment.
        
        Args:
            action: [heater_power, pressure_adjustment] in range [-1, 1]
            
        Returns:
            observation, reward, terminated, truncated, info
        """
        self.current_step += 1
        
        # Apply actions through physics simulation
        heater_power = (action[0] + 1) / 2  # Convert to [0, 1]
        pressure_adj = action[1] * 2.0  # Convert to [-2, 2] bar change
        
        # Update physics
        self.temperature, self.pressure, self.degree_of_cure, energy = \
            self.physics.step(
                current_temp=self.temperature,
                current_pressure=self.pressure,
                current_cure=self.degree_of_cure,
                heater_power=heater_power,
                pressure_change=pressure_adj
            )
        
        # Clamp values
        self.temperature = np.clip(self.temperature, self.min_temp, self.max_temp)
        self.pressure = np.clip(self.pressure, self.min_pressure, self.max_pressure)
        self.degree_of_cure = np.clip(self.degree_of_cure, 0.0, 1.0)
        
        self.total_energy += energy
        
        # Record history
        self.history.append({
            'step': self.current_step,
            'temperature': self.temperature,
            'pressure': self.pressure,
            'cure_degree': self.degree_of_cure,
            'energy': self.total_energy,
            'action': action.copy()
        })
        
        # Check termination conditions
        terminated = self.degree_of_cure >= self.target_cure_degree
        truncated = self.current_step >= self.max_steps
        
        # Calculate reward
        reward = self._calculate_reward(terminated or truncated)
        
        # Compile info
        info = {
            'temperature': self.temperature,
            'pressure': self.pressure,
            'cure_degree': self.degree_of_cure,
            'total_energy': self.total_energy,
            'step': self.current_step,
            'success': terminated and self.degree_of_cure >= self.target_cure_degree
        }
        
        return self._get_observation(), reward, terminated, truncated, info
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)
        
        # Add some randomness to initial conditions for robustness
        if self.np_random is not None:
            temp_noise = self.np_random.uniform(-5, 5)
            pressure_noise = self.np_random.uniform(-1, 1)
        else:
            temp_noise = 0
            pressure_noise = 0
            
        self.current_step = 0
        self.temperature = self.min_temp + 5 + temp_noise  # Start slightly above ambient
        self.pressure = self.min_pressure + pressure_noise
        self.degree_of_cure = 0.0
        self.total_energy = 0.0
        self.history = []
        
        self.physics.reset()
        
        info = {
            'initial_temp': self.temperature,
            'initial_pressure': self.pressure
        }
        
        return self._get_observation(), info
    
    def render(self):
        """Render the environment state."""
        if self.render_mode == "human":
            print(f"Step: {self.current_step:3d} | "
                  f"Temp: {self.temperature:6.1f}°C | "
                  f"Pressure: {self.pressure:5.1f} bar | "
                  f"Cure: {self.degree_of_cure*100:5.1f}% | "
                  f"Energy: {self.total_energy:7.1f}")
        return None
    
    def get_episode_summary(self) -> Dict[str, Any]:
        """Get summary statistics for the episode."""
        return {
            'total_steps': self.current_step,
            'final_cure_degree': self.degree_of_cure,
            'total_energy': self.total_energy,
            'success': self.degree_of_cure >= self.target_cure_degree,
            'avg_temperature': np.mean([h['temperature'] for h in self.history]) if self.history else 0,
            'max_temperature': max([h['temperature'] for h in self.history]) if self.history else 0,
            'history': self.history
        }


# Register the environment
gym.register(
    id='TyreCuring-v0',
    entry_point='src.environment.curing_env:TyreCuringEnv',
    max_episode_steps=200
)
