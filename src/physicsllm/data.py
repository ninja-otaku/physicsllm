"""Data models and formatter for PhysicsLLM training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class PhysicsResponse(BaseModel):
    """Structured response from the physics reasoning LLM."""

    answer: str
    equations: list[str] = Field(default_factory=list)
    units: str = ""
    sanity_checks: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    constraint_violations: list[str] = Field(default_factory=list)


class DataFormatter:
    """Formats question-answer-equation triples for LoRA training."""

    def format_training_pair(
        self,
        question: str,
        answer: str,
        equations: list[str],
    ) -> dict[str, Any]:
        """Create a single training pair dict.

        Args:
            question: Physics question text.
            answer: Correct answer text.
            equations: Relevant equations used in the answer.

        Returns:
            Dict with keys: question, answer, equations.
        """
        return {"question": question, "answer": answer, "equations": equations}

    def format_batch(self, pairs: list[tuple[str, str, list[str]]]) -> list[dict[str, Any]]:
        """Format a batch of (question, answer, equations) triples.

        Args:
            pairs: List of (question, answer, equations) tuples.

        Returns:
            List of formatted training pair dicts.
        """
        return [self.format_training_pair(q, a, e) for q, a, e in pairs]

    def save_jsonl(self, pairs: list[dict[str, Any]], path: str) -> None:
        """Save formatted pairs to a JSONL file.

        Args:
            pairs: List of formatted pair dicts.
            path: Output file path.
        """
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            for pair in pairs:
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    def load_jsonl(self, path: str) -> list[dict[str, Any]]:
        """Load pairs from a JSONL file.

        Args:
            path: Path to JSONL file.

        Returns:
            List of dicts loaded from file.
        """
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]


class PhysicsDataset:
    """50 hardcoded physics training examples across four domains."""

    EXAMPLES: list[tuple[str, str, list[str]]] = [
        # --- Kinematics (15 examples) ---
        (
            "A car accelerates from rest to 20 m/s in 4 seconds. What is the acceleration?",
            "The acceleration is 5 m/s^2.",
            ["a = (v - u) / t", "a = (20 - 0) / 4 = 5 m/s^2"],
        ),
        (
            "An object is thrown upward at 10 m/s. How high does it go? (g=10 m/s^2)",
            "The maximum height is 5 m.",
            ["v^2 = u^2 - 2*g*h", "h = v^2 / (2*g) = 100 / 20 = 5 m"],
        ),
        (
            "A ball rolls 100 m in 5 s at constant velocity. What is its speed?",
            "The speed is 20 m/s.",
            ["v = d / t = 100 / 5 = 20 m/s"],
        ),
        (
            "A train decelerates at 2 m/s^2 from 30 m/s. How long to stop?",
            "It takes 15 seconds to stop.",
            ["t = v / a = 30 / 2 = 15 s"],
        ),
        (
            "A projectile is launched at 45 degrees with initial speed 20 m/s. What is the range? (g=10)",
            "The range is 40 m.",
            ["R = v0^2 * sin(2*theta) / g", "R = 400 * 1 / 10 = 40 m"],
        ),
        (
            "An object in free fall for 3 s. How far does it fall? (g=10 m/s^2)",
            "It falls 45 m.",
            ["h = 0.5 * g * t^2 = 0.5 * 10 * 9 = 45 m"],
        ),
        (
            "A car travels at 60 km/h. Convert to m/s.",
            "60 km/h = 16.67 m/s.",
            ["v = 60 * 1000 / 3600 = 16.67 m/s"],
        ),
        (
            "A body moves with velocity 5 m/s and kinetic energy 100 J. Find its mass.",
            "The mass is 8 kg.",
            ["KE = 0.5 * m * v^2", "m = 2 * KE / v^2 = 200 / 25 = 8 kg"],
        ),
        (
            "Calculate the displacement after 5 s with initial velocity 3 m/s and acceleration 2 m/s^2.",
            "The displacement is 40 m.",
            ["s = u*t + 0.5*a*t^2 = 15 + 25 = 40 m"],
        ),
        (
            "A stone is dropped from 80 m. How long to hit the ground? (g=10)",
            "It takes 4 seconds.",
            ["h = 0.5 * g * t^2", "t = sqrt(2h/g) = sqrt(16) = 4 s"],
        ),
        (
            "Two cars start from the same point. Car A at 30 m/s, Car B at 20 m/s. After 10 s, how far apart?",
            "They are 100 m apart.",
            ["d = (v_A - v_B) * t = 10 * 10 = 100 m"],
        ),
        (
            "A wheel rotates at 300 rpm. What is its angular velocity in rad/s?",
            "The angular velocity is 10*pi rad/s ~= 31.4 rad/s.",
            ["omega = 2*pi*n/60 = 2*pi*300/60 = 10*pi rad/s"],
        ),
        (
            "A mass on a spring oscillates with period 2 s. What is the frequency?",
            "The frequency is 0.5 Hz.",
            ["f = 1 / T = 1 / 2 = 0.5 Hz"],
        ),
        (
            "A rocket expels gas at 500 m/s. Initial mass 1000 kg, final mass 800 kg. Find delta-v.",
            "Delta-v = 500 * ln(1000/800) ~= 111.6 m/s.",
            ["delta_v = v_e * ln(m0 / mf)"],
        ),
        (
            "An object moves in a circle of radius 2 m at 4 m/s. Find centripetal acceleration.",
            "The centripetal acceleration is 8 m/s^2.",
            ["a_c = v^2 / r = 16 / 2 = 8 m/s^2"],
        ),
        # --- Thermodynamics (13 examples) ---
        (
            "100 J of heat is added to a system and 40 J of work is done. Find change in internal energy.",
            "The internal energy increases by 60 J.",
            ["delta_U = Q - W = 100 - 40 = 60 J"],
        ),
        (
            "A Carnot engine operates between 600 K and 300 K. What is its efficiency?",
            "The efficiency is 50%.",
            ["eta = 1 - T_cold / T_hot = 1 - 300/600 = 0.5"],
        ),
        (
            "1 mol of ideal gas expands isothermally at 300 K from 1 L to 2 L. Find work done.",
            "W = nRT*ln(2) ~= 1729 J.",
            ["W = n * R * T * ln(V2/V1)"],
        ),
        (
            "A 2 kg block of ice at 0 C melts completely. How much heat is absorbed? (L=334 kJ/kg)",
            "668 kJ of heat is absorbed.",
            ["Q = m * L = 2 * 334000 = 668000 J"],
        ),
        (
            "Water at 20 C is heated to 80 C. How much energy per kg? (c=4186 J/kg/K)",
            "251,160 J/kg.",
            ["Q = m * c * delta_T = 1 * 4186 * 60 = 251160 J"],
        ),
        (
            "An ideal gas at 300 K and 1 atm occupies 22.4 L. Find n. (R=8.314)",
            "n ~= 0.9 mol.",
            ["PV = nRT", "n = PV / RT"],
        ),
        (
            "What is the entropy change when 1000 J of heat flows into a reservoir at 500 K?",
            "Delta S = 2 J/K.",
            ["delta_S = Q / T = 1000 / 500 = 2 J/K"],
        ),
        (
            "A heat pump has COP of 4. How much heat is delivered per joule of work input?",
            "4 J of heat per joule of work.",
            ["COP = Q_H / W", "Q_H = COP * W = 4 * 1 = 4 J"],
        ),
        (
            "A gas is compressed adiabatically. Gamma=1.4, initial T=300 K, volume ratio V1/V2=8. Find final T.",
            "T2 ~= 689 K.",
            ["T2 = T1 * (V1/V2)^(gamma-1)"],
        ),
        (
            "Find RMS speed of N2 molecules at 300 K. (M=0.028 kg/mol, R=8.314)",
            "v_rms ~= 517 m/s.",
            ["v_rms = sqrt(3 * R * T / M)"],
        ),
        (
            "Two objects A and B at 80 C and 20 C reach thermal equilibrium at 40 C. What is the mass ratio?",
            "Mass ratio m_A/m_B = 1 (same specific heat).",
            ["m_A * c * (80 - 40) = m_B * c * (40 - 20)"],
        ),
        (
            "A reversible engine absorbs 1000 J and exhausts 400 J. What is the efficiency?",
            "Efficiency = 60%.",
            ["eta = 1 - Q_cold / Q_hot = 1 - 400/1000 = 0.6"],
        ),
        (
            "Calculate the pressure of 2 mol of ideal gas in a 10 L container at 300 K.",
            "P ~= 4.99 atm.",
            ["PV = nRT", "P = nRT / V"],
        ),
        # --- Electromagnetism (12 examples) ---
        (
            "Two charges of 3 C and 4 C are 1 m apart. Find the Coulomb force. (k=9e9)",
            "F = 108 N.",
            ["F = k * q1 * q2 / r^2 = 9e9 * 12 / 1 = 108 N"],
        ),
        (
            "A wire carries 5 A for 2 minutes. How much charge passes?",
            "600 C.",
            ["Q = I * t = 5 * 120 = 600 C"],
        ),
        (
            "A resistor of 10 ohms has 2 A flowing through it. Find the power.",
            "P = 40 W.",
            ["P = I^2 * R = 4 * 10 = 40 W"],
        ),
        (
            "Find the magnetic force on a 2 C charge moving at 3 m/s perpendicular to a 0.5 T field.",
            "F = 3 N.",
            ["F = q * v * B * sin(theta) = 2 * 3 * 0.5 * 1 = 3 N"],
        ),
        (
            "A solenoid with 1000 turns carries 2 A. Length is 0.5 m. Find B. (mu0=4pi*1e-7)",
            "B ~= 5.03e-3 T.",
            ["B = mu0 * n * I", "n = 1000/0.5 = 2000 turns/m"],
        ),
        (
            "A capacitor of 10 uF is charged to 100 V. Find stored energy.",
            "E = 0.05 J.",
            ["E = 0.5 * C * V^2 = 0.5 * 1e-5 * 10000 = 0.05 J"],
        ),
        (
            "An EMF of 12 V is connected to a 4 ohm resistor. Find the current.",
            "I = 3 A.",
            ["I = V / R = 12 / 4 = 3 A"],
        ),
        (
            "A proton moves in a circle of radius 0.1 m in a 0.5 T magnetic field. Find its speed. (m_p=1.67e-27, q=1.6e-19)",
            "v ~= 4.79e6 m/s.",
            ["r = m * v / (q * B)", "v = q * B * r / m"],
        ),
        (
            "An inductor stores 1 J with current 2 A. Find its inductance.",
            "L = 0.5 H.",
            ["E = 0.5 * L * I^2", "L = 2*E / I^2 = 2 / 4 = 0.5 H"],
        ),
        (
            "Two parallel wires carry 3 A each separated by 0.1 m, length 1 m. Find force. (mu0=4pi*1e-7)",
            "F ~= 1.8e-5 N.",
            ["F/L = mu0 * I1 * I2 / (2*pi*d)"],
        ),
        (
            "A photon has wavelength 500 nm. Find its energy. (h=6.626e-34, c=3e8)",
            "E ~= 3.98e-19 J.",
            ["E = h * c / lambda = 6.626e-34 * 3e8 / 5e-7"],
        ),
        (
            "An AC circuit has peak voltage 311 V. Find RMS voltage.",
            "V_rms = 220 V.",
            ["V_rms = V_peak / sqrt(2) = 311 / 1.414 ~= 220 V"],
        ),
        # --- Quantum mechanics (10 examples) ---
        (
            "An electron has momentum 2e-24 kg m/s. Find its de Broglie wavelength. (h=6.626e-34)",
            "lambda ~= 3.31e-10 m.",
            ["lambda = h / p = 6.626e-34 / 2e-24"],
        ),
        (
            "A hydrogen electron transitions from n=3 to n=2. Find photon energy. (13.6 eV model)",
            "E ~= 1.89 eV.",
            ["E = 13.6 * (1/n1^2 - 1/n2^2) eV = 13.6 * (1/4 - 1/9)"],
        ),
        (
            "Find the uncertainty in position of an electron given momentum uncertainty 1e-28 kg m/s.",
            "delta_x >= 5.27e-7 m.",
            ["delta_x * delta_p >= hbar/2", "delta_x >= hbar / (2 * delta_p)"],
        ),
        (
            "A photon has energy 4 eV. Find its frequency. (h=4.136e-15 eV*s)",
            "f ~= 9.67e14 Hz.",
            ["E = h * f", "f = E / h = 4 / 4.136e-15"],
        ),
        (
            "Find the ground state energy of a particle in a 1D box of length 1e-10 m. (m=9.11e-31, h=6.626e-34)",
            "E1 ~= 37.6 eV.",
            ["E_n = n^2 * h^2 / (8 * m * L^2)"],
        ),
        (
            "What is the spin angular momentum of a spin-1/2 particle?",
            "S = hbar * sqrt(3)/2.",
            ["S = hbar * sqrt(s*(s+1))", "s = 1/2"],
        ),
        (
            "A radioactive sample has half-life 10 days. What fraction remains after 30 days?",
            "1/8 remains.",
            ["N = N0 * (1/2)^(t/t_half)", "N/N0 = (1/2)^3 = 1/8"],
        ),
        (
            "Find the Compton shift when a photon scatters at 90 degrees. (h=6.626e-34, m_e=9.11e-31, c=3e8)",
            "delta_lambda ~= 2.43e-12 m.",
            ["delta_lambda = h / (m_e * c) * (1 - cos(theta))", "cos(90) = 0"],
        ),
        (
            "A particle has wavefunction psi=A*exp(-x^2/a^2). Find normalization constant A.",
            "A = (2/(pi*a^2))^(1/4).",
            ["integral |psi|^2 dx = 1", "A^2 * sqrt(pi) * a = 1"],
        ),
        (
            "What is the Bohr radius of hydrogen?",
            "a0 ~= 5.29e-11 m.",
            ["a0 = hbar^2 / (m_e * e^2 * k_e)"],
        ),
    ]

    def __init__(self) -> None:
        self._data = self.EXAMPLES

    def get_data(self) -> list[tuple[str, str, list[str]]]:
        """Return all training examples as (question, answer, equations) tuples."""
        return list(self._data)

    def __len__(self) -> int:
        return len(self._data)
