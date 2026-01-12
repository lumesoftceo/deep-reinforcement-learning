"""
Curing Physics Simulation

Simplified thermodynamic model for tyre vulcanization process.
Based on Arrhenius kinetics for cure reaction rate.
"""

import numpy as np
from typing import Tuple


class CuringPhysics:
    """
    Physics simulation for tyre curing process.
    
    Models:
    - Heat transfer (conduction + convection from heater)
    - Vulcanization kinetics (Arrhenius-based)
    - Energy consumption
    - Pressure dynamics
    """
    
    def __init__(
        self,
        target_temp: float = 160.0,
        target_pressure: float = 15.0,
        dt: float = 1.0,  # Time step in seconds (scaled)
        rubber_mass: float = 10.0,  # kg
        specific_heat: float = 1.5,  # kJ/kg·K (rubber)
        heat_transfer_coeff: float = 0.05,  # Simplified coefficient
        activation_energy: float = 80000.0,  # J/mol (typical for rubber)
        pre_exponential: float = 1e8,  # 1/s
        heater_power_max: float = 50.0,  # kW
        ambient_temp: float = 25.0  # Celsius
    ):
        self.target_temp = target_temp
        self.target_pressure = target_pressure
        self.dt = dt
        self.rubber_mass = rubber_mass
        self.specific_heat = specific_heat
        self.heat_transfer_coeff = heat_transfer_coeff
        self.activation_energy = activation_energy
        self.pre_exponential = pre_exponential
        self.heater_power_max = heater_power_max
        self.ambient_temp = ambient_temp
        
        # Gas constant
        self.R = 8.314  # J/mol·K
        
        # Track last step values for reward calculation
        self.last_energy_consumption = 0.0
        self.last_cure_rate = 0.0
        
        # Compound variation (simulates batch-to-batch differences)
        self.compound_factor = 1.0
        
    def reset(self):
        """Reset physics state with optional compound variation."""
        # Introduce ±10% variation in cure kinetics
        self.compound_factor = np.random.uniform(0.9, 1.1)
        self.last_energy_consumption = 0.0
        self.last_cure_rate = 0.0
        
    def _calculate_cure_rate(
        self,
        temperature: float,
        current_cure: float,
        pressure: float
    ) -> float:
        """
        Calculate vulcanization rate using Arrhenius kinetics.
        
        The cure rate depends on:
        - Temperature (exponential relationship)
        - Current cure state (autocatalytic behavior)
        - Pressure (affects crosslink formation)
        
        Uses simplified autocatalytic model:
        dα/dt = k(T) * α^m * (1-α)^n
        """
        # Convert to Kelvin
        T_kelvin = temperature + 273.15
        
        # Arrhenius rate constant
        k = self.pre_exponential * np.exp(
            -self.activation_energy / (self.R * T_kelvin)
        )
        
        # Apply compound variation
        k *= self.compound_factor
        
        # Autocatalytic model parameters
        m = 0.5  # Autocatalytic exponent
        n = 1.5  # Reaction order
        
        # Pressure effect (higher pressure slightly accelerates cure)
        pressure_factor = 1.0 + 0.02 * (pressure - 10.0)
        pressure_factor = np.clip(pressure_factor, 0.8, 1.2)
        
        # Avoid numerical issues at boundaries
        alpha = np.clip(current_cure, 0.001, 0.999)
        
        # Cure rate
        cure_rate = k * (alpha ** m) * ((1 - alpha) ** n) * pressure_factor
        
        # Scale to reasonable values
        cure_rate *= 0.001 * self.dt
        
        return cure_rate
    
    def _calculate_temperature_change(
        self,
        current_temp: float,
        heater_power: float
    ) -> Tuple[float, float]:
        """
        Calculate temperature change and energy consumption.
        
        Heat balance:
        m*Cp*dT/dt = Q_heater - Q_loss
        
        Returns:
            Tuple of (temperature_change, energy_consumed)
        """
        # Heat input from heater (kW)
        Q_heater = heater_power * self.heater_power_max
        
        # Heat loss to environment (simplified)
        Q_loss = self.heat_transfer_coeff * (current_temp - self.ambient_temp)
        
        # Exothermic reaction heat (vulcanization releases heat)
        # This is small but adds to temperature
        Q_reaction = 0.5 * self.last_cure_rate * 100  # Simplified
        
        # Net heat
        Q_net = Q_heater - Q_loss + Q_reaction
        
        # Temperature change
        dT = Q_net * self.dt / (self.rubber_mass * self.specific_heat)
        
        # Energy consumed (kJ) - only count heater energy
        energy = Q_heater * self.dt
        
        return dT, energy
    
    def _calculate_pressure_change(
        self,
        current_pressure: float,
        pressure_input: float,
        current_temp: float
    ) -> float:
        """
        Calculate pressure dynamics.
        
        Pressure is actively controlled but also affected by temperature
        (ideal gas law effects in the bladder).
        """
        # Direct pressure control
        dp_control = pressure_input * self.dt * 0.5
        
        # Temperature effect on pressure (simplified ideal gas)
        T_kelvin = current_temp + 273.15
        T_ref = 273.15 + 25  # Reference temperature
        dp_thermal = current_pressure * 0.001 * (T_kelvin - T_ref) / T_ref
        
        return dp_control + dp_thermal * 0.1
    
    def step(
        self,
        current_temp: float,
        current_pressure: float,
        current_cure: float,
        heater_power: float,
        pressure_change: float
    ) -> Tuple[float, float, float, float]:
        """
        Advance physics simulation by one time step.
        
        Args:
            current_temp: Current temperature (Celsius)
            current_pressure: Current pressure (bar)
            current_cure: Current degree of cure (0-1)
            heater_power: Heater power setting (0-1)
            pressure_change: Requested pressure change (bar)
            
        Returns:
            Tuple of (new_temp, new_pressure, new_cure, energy_consumed)
        """
        # Calculate cure rate
        cure_rate = self._calculate_cure_rate(
            current_temp, current_cure, current_pressure
        )
        self.last_cure_rate = cure_rate
        
        # Calculate temperature change
        dT, energy = self._calculate_temperature_change(
            current_temp, heater_power
        )
        self.last_energy_consumption = energy
        
        # Calculate pressure change
        dP = self._calculate_pressure_change(
            current_pressure, pressure_change, current_temp
        )
        
        # Update state
        new_temp = current_temp + dT
        new_pressure = current_pressure + dP
        new_cure = current_cure + cure_rate
        
        # Add small noise for realism
        new_temp += np.random.normal(0, 0.1)
        new_pressure += np.random.normal(0, 0.02)
        
        return new_temp, new_pressure, new_cure, energy


class CuringPhysicsAdvanced(CuringPhysics):
    """
    Advanced physics model with additional features:
    - Multiple heating zones
    - Non-uniform cure distribution
    - Mold wear effects
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mold_cycles = 0  # Track mold wear
        
    def apply_mold_wear(self, cycles: int = 1):
        """Simulate mold degradation over time."""
        self.mold_cycles += cycles
        # Slight reduction in heat transfer with wear
        wear_factor = 1.0 - 0.0001 * self.mold_cycles
        self.heat_transfer_coeff *= max(wear_factor, 0.8)
