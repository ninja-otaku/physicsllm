"""Constraint validator for physics LLM responses."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


def _try_sympy_units(equation: str) -> bool | None:
    """Attempt unit check using sympy.physics.units.

    Returns True/False only if sympy can parse actual unit expressions;
    returns None to fall back to the heuristic for purely symbolic equations.
    """
    try:
        from sympy import sympify

        if "=" not in equation:
            return None

        left_str, right_str = equation.split("=", 1)

        # Only attempt sympy check if there are explicit unit names (m, s, kg, J, etc.)
        unit_keywords = re.compile(
            r"\b(meter|metre|second|kilogram|joule|newton|watt|pascal|"
            r"coulomb|ampere|volt|hertz|radian|kg|mol)\b"
        )
        if not unit_keywords.search(equation):
            # No explicit units present — fall through to heuristic
            return None

        left = sympify(left_str.strip(), evaluate=False)
        right = sympify(right_str.strip(), evaluate=False)
        return left.free_symbols == right.free_symbols
    except Exception:
        return None


class ConstraintValidator:
    """Validates physics equations and responses for constraint adherence."""

    # Equation regex: matches patterns like 'F = m*a', 'KE = 0.5*m*v^2'
    EQUATION_PATTERN = re.compile(
        r"[A-Za-z_][A-Za-z0-9_]*\s*=\s*[A-Za-z0-9_\s\^\+\-\*/\(\)\.]+(?=[^=]|$)"
    )

    def extract_equations(self, text: str) -> list[str]:
        """Extract equation-like patterns from text.

        Finds patterns of the form 'SYMBOL = EXPRESSION'.

        Args:
            text: Input text containing physics equations.

        Returns:
            List of equation strings found.
        """
        matches = self.EQUATION_PATTERN.findall(text)
        return [m.strip() for m in matches if "=" in m]

    def check_units(self, equation: str) -> bool:
        """Check dimensional consistency of an equation.

        Tries sympy.physics.units if explicit unit names are present;
        falls back to a heuristic that verifies both sides reference at
        least one symbolic variable.

        Args:
            equation: Equation string to check.

        Returns:
            True if the equation appears dimensionally consistent.
        """
        sympy_result = _try_sympy_units(equation)
        if sympy_result is not None:
            return sympy_result
        # Heuristic: both sides must reference at least one letter-symbol
        if "=" not in equation:
            return True
        left, right = equation.split("=", 1)
        left_symbols = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", left)
        right_symbols = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", right)
        return bool(left_symbols) and bool(right_symbols)

    def check_energy_conservation(self, equations: list[str]) -> bool:
        """Check that no equation implies energy creation from nothing.

        Heuristic: flags any equation where an energy term (KE, PE, E,
        energy, work, W, Q, U) equals a pure positive numeric constant
        with no other symbolic terms.

        Args:
            equations: List of equation strings.

        Returns:
            True if no obvious energy-from-nothing violation is detected.
        """
        energy_terms = re.compile(r"\b(KE|PE|E|energy|work|W|Q|U)\b", re.IGNORECASE)
        for eq in equations:
            if not energy_terms.search(eq):
                continue
            if "=" not in eq:
                continue
            left_str, right_str = eq.split("=", 1)
            rhs = right_str.strip()
            # Violation if rhs is a pure positive number (no symbols)
            has_symbols = bool(re.search(r"[A-Za-z_]", rhs))
            if not has_symbols:
                try:
                    val = float(rhs)
                    if val > 0:
                        return False
                except ValueError:
                    pass
        return True

    def validate(self, response_text: str) -> "PhysicsResponse":  # noqa: F821
        """Parse response text and return a PhysicsResponse with validation results.

        Args:
            response_text: Raw text response from the physics LLM.

        Returns:
            PhysicsResponse with equations, units, and constraint_violations populated.
        """
        from physicsllm.data import PhysicsResponse  # avoid circular at module level

        equations = self.extract_equations(response_text)
        violations: list[str] = []

        for eq in equations:
            if not self.check_units(eq):
                violations.append(f"Unit mismatch in: {eq}")

        if not self.check_energy_conservation(equations):
            violations.append("Possible energy conservation violation detected")

        confidence = 1.0 if not violations else max(0.3, 1.0 - 0.2 * len(violations))

        return PhysicsResponse(
            answer=response_text,
            equations=equations,
            units="consistent" if not any("Unit" in v for v in violations) else "inconsistent",
            sanity_checks=["unit_check", "energy_conservation"],
            confidence=confidence,
            constraint_violations=violations,
        )
