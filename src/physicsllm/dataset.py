class PhysicsDataset:
    def __init__(self):
        self.data = [
            # Kinematics examples
            ("What is the velocity of an object if it accelerates from rest to 10 m/s in 5 seconds?", "2 m/s^2", ["v = u + at"]),
            # Thermodynamics examples
            ("If 100 J of heat is added to a system and its internal energy increases by 80 J, what is the work done?", "20 J", ["Q = ΔU + W"]),
            # Electromagnetism examples
            ("What is the force between two charges of 2C and 3C separated by 1m?", "5.4 N", ["F = k * q1 * q2 / r^2"]),
            # Quantum examples
            ("If a particle has a wavelength of 0.5 Å, what is its momentum?", "6.63e-34 kg m/s", ["p = h / λ"])
        ]

    def get_data(self):
        return self.data
