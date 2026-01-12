"""
Baseline Controllers for Tyre Curing

Implements traditional control strategies for comparison with DRL.
"""

import numpy as np
from typing import Tuple


class PIDController:
    """
    PID controller for temperature regulation during curing.
    
    Uses separate PID loops for temperature and pressure control.
    This represents a well-tuned industrial baseline.
    """
    
    def __init__(
        self,
        # Temperature PID gains
        kp_temp: float = 0.8,
        ki_temp: float = 0.1,
        kd_temp: float = 0.05,
        # Pressure PID gains
        kp_pressure: float = 0.5,
        ki_pressure: float = 0.05,
        kd_pressure: float = 0.02,
        # Setpoints
        target_temp: float = 160.0,
        target_pressure: float = 15.0
    ):
        # Temperature controller
        self.kp_temp = kp_temp
        self.ki_temp = ki_temp
        self.kd_temp = kd_temp
        
        # Pressure controller
        self.kp_pressure = kp_pressure
        self.ki_pressure = ki_pressure
        self.kd_pressure = kd_pressure
        
        # Setpoints
        self.target_temp = target_temp
        self.target_pressure = target_pressure
        
        # State variables
        self.reset()
    
    def reset(self):
        """Reset controller state."""
        self.integral_temp = 0.0
        self.integral_pressure = 0.0
        self.prev_error_temp = 0.0
        self.prev_error_pressure = 0.0
        
    def __call__(self, obs: np.ndarray, env=None) -> np.ndarray:
        """
        Compute control action from observation.
        
        Args:
            obs: Environment observation [norm_temp, target_temp, cure, time, energy, pressure]
            env: Environment reference (optional, for denormalization)
            
        Returns:
            Action array [heater_power, pressure_adj]
        """
        # Denormalize observation
        if env is not None:
            current_temp = obs[0] * (env.max_temp - env.min_temp) + env.min_temp
            current_pressure = obs[5] * (env.max_pressure - env.min_pressure) + env.min_pressure
        else:
            # Approximate denormalization
            current_temp = obs[0] * 180 + 20
            current_pressure = obs[5] * 15 + 5
        
        # Temperature PID
        error_temp = self.target_temp - current_temp
        self.integral_temp += error_temp
        self.integral_temp = np.clip(self.integral_temp, -100, 100)  # Anti-windup
        derivative_temp = error_temp - self.prev_error_temp
        self.prev_error_temp = error_temp
        
        heater_output = (
            self.kp_temp * error_temp +
            self.ki_temp * self.integral_temp +
            self.kd_temp * derivative_temp
        )
        
        # Pressure PID
        error_pressure = self.target_pressure - current_pressure
        self.integral_pressure += error_pressure
        self.integral_pressure = np.clip(self.integral_pressure, -50, 50)
        derivative_pressure = error_pressure - self.prev_error_pressure
        self.prev_error_pressure = error_pressure
        
        pressure_output = (
            self.kp_pressure * error_pressure +
            self.ki_pressure * self.integral_pressure +
            self.kd_pressure * derivative_pressure
        )
        
        # Convert to action space [-1, 1]
        heater_action = np.clip(heater_output / 50.0, -1, 1)
        pressure_action = np.clip(pressure_output / 5.0, -1, 1)
        
        return np.array([heater_action, pressure_action], dtype=np.float32)


class FixedProfileController:
    """
    Fixed profile controller - traditional industrial approach.
    
    Uses a predefined temperature-time profile:
    1. Ramp-up phase: Heat to target temperature
    2. Hold phase: Maintain temperature for fixed duration
    3. Cure completion: Wait for time-based cure estimate
    """
    
    def __init__(
        self,
        ramp_rate: float = 0.8,  # Power during ramp
        hold_power: float = 0.3,  # Power during hold
        target_temp: float = 160.0,
        target_pressure: float = 15.0,
        ramp_steps: int = 60,
        hold_steps: int = 140
    ):
        self.ramp_rate = ramp_rate
        self.hold_power = hold_power
        self.target_temp = target_temp
        self.target_pressure = target_pressure
        self.ramp_steps = ramp_steps
        self.hold_steps = hold_steps
        
        self.step_count = 0
        
    def reset(self):
        """Reset controller state."""
        self.step_count = 0
        
    def __call__(self, obs: np.ndarray, env=None) -> np.ndarray:
        """
        Compute control action based on fixed profile.
        
        Args:
            obs: Environment observation
            env: Environment reference
            
        Returns:
            Action array [heater_power, pressure_adj]
        """
        self.step_count += 1
        
        # Denormalize
        if env is not None:
            current_temp = obs[0] * (env.max_temp - env.min_temp) + env.min_temp
            current_pressure = obs[5] * (env.max_pressure - env.min_pressure) + env.min_pressure
        else:
            current_temp = obs[0] * 180 + 20
            current_pressure = obs[5] * 15 + 5
        
        # Phase-based control
        if self.step_count <= self.ramp_steps:
            # Ramp-up phase: Full power until near target
            if current_temp < self.target_temp - 10:
                heater_action = self.ramp_rate
            else:
                heater_action = self.hold_power
        else:
            # Hold phase: Maintain temperature
            if current_temp < self.target_temp - 5:
                heater_action = self.hold_power + 0.2
            elif current_temp > self.target_temp + 5:
                heater_action = self.hold_power - 0.2
            else:
                heater_action = self.hold_power
        
        # Pressure control - ramp then hold
        if current_pressure < self.target_pressure - 1:
            pressure_action = 0.5
        elif current_pressure > self.target_pressure + 1:
            pressure_action = -0.3
        else:
            pressure_action = 0.0
        
        # Convert to action space
        heater_action = np.clip(heater_action * 2 - 1, -1, 1)
        pressure_action = np.clip(pressure_action, -1, 1)
        
        return np.array([heater_action, pressure_action], dtype=np.float32)


class OptimalProfileController:
    """
    Optimized fixed profile based on domain knowledge.
    
    Uses a temperature profile optimized for energy efficiency:
    - Fast initial ramp
    - Reduced power as approaching target
    - Lower holding power with cure feedback
    """
    
    def __init__(self, target_temp: float = 160.0, target_pressure: float = 15.0):
        self.target_temp = target_temp
        self.target_pressure = target_pressure
        self.step_count = 0
        
    def reset(self):
        self.step_count = 0
        
    def __call__(self, obs: np.ndarray, env=None) -> np.ndarray:
        self.step_count += 1
        
        # Extract state
        if env is not None:
            current_temp = obs[0] * (env.max_temp - env.min_temp) + env.min_temp
            current_pressure = obs[5] * (env.max_pressure - env.min_pressure) + env.min_pressure
        else:
            current_temp = obs[0] * 180 + 20
            current_pressure = obs[5] * 15 + 5
        
        cure_degree = obs[2]
        
        # Adaptive heating based on temperature error and cure state
        temp_error = self.target_temp - current_temp
        
        if temp_error > 30:
            heater_action = 1.0  # Full power
        elif temp_error > 10:
            heater_action = 0.6  # Moderate power
        elif temp_error > 0:
            heater_action = 0.3  # Low power
        else:
            heater_action = 0.1  # Minimal power, rely on reaction heat
        
        # Reduce power as cure progresses (reaction becomes exothermic)
        if cure_degree > 0.7:
            heater_action *= 0.7
        
        # Pressure control
        pressure_error = self.target_pressure - current_pressure
        pressure_action = np.clip(pressure_error * 0.3, -0.5, 0.5)
        
        # Convert to action space
        heater_action = np.clip(heater_action * 2 - 1, -1, 1)
        
        return np.array([heater_action, pressure_action], dtype=np.float32)
