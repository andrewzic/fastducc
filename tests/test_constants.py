import unittest
from fastducc import constants

class TestConstants(unittest.TestCase):
    def test_speed_of_light(self):
        self.assertAlmostEqual(constants.c, 299792458.0)

    def test_dispersion_constant(self):
        # K_DM in s * MHz^2 * pc^-1 cm^3
        self.assertAlmostEqual(constants.K_DM, 4.148808e3, places=2)
        # Dispersion delay at DM=1 pc cm^-3, nu=1000 MHz must be 4.148808 ms (4.148808e-3 s)
        tau_s = constants.K_DM * 1.0 / (1000.0 ** 2)
        self.assertAlmostEqual(tau_s, 4.148808e-3, places=9)

if __name__ == "__main__":
    unittest.main()
