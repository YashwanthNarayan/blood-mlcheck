import copy
import math
import unittest
import generate

class OracleTests(unittest.TestCase):
    def test_deterministic_fixtures(self):
        a, b = list(generate.fixtures()), list(generate.fixtures())
        self.assertEqual(a, b)
        for c in a:
            self.assertEqual(len(c["x"]), c["rows"] * c["cols"])
            self.assertEqual(len(c["w"]), c["cols"] + 1)

    def test_decimal_roundtrip(self):
        for x in [0., -0., 1., -1., 1e-40, 1e40, math.nextafter(1., 2.)]:
            self.assertEqual(float(generate.number(x)), x)
        for x in [math.nan, math.inf, -math.inf]:
            with self.assertRaises(ValueError):
                generate.number(x)

    def test_parity_refuses_mutation_shape_and_nonfinite(self):
        e = {"prediction": [1., 2.], "loss": 3., "next": [4.]}
        generate.parity(e, copy.deepcopy(e), "float64")
        for a in [
            {"prediction": [1., 2.], "loss": 4., "next": [4.]},
            {"prediction": [1.], "loss": 3., "next": [4.]},
            {"prediction": [1., 2.], "loss": math.nan, "next": [4.]},
            {"prediction": [1., 2.], "loss": 3.},
        ]:
            with self.assertRaises(AssertionError):
                generate.parity(e, a, "float64")

    def test_known_divergence_is_not_a_match(self):
        case = generate.logits_fixtures()[-1]
        for package in generate.PACKAGES:
            output = generate.render(package, [], [(case, math.log(2))])
            if package == "torch":
                self.assertIn("known divergence", output)
                self.assertIn(".ValueMismatch", output)
                self.assertIn("assert actual == 0.0", output)
            else:
                self.assertIn(".Match", output)
                self.assertNotIn(".ValueMismatch", output)

if __name__ == "__main__":
    unittest.main()
