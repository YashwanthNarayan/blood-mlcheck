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
        cases = {c["name"]: c for c in generate.logits_fixtures()}
        for name, broken in generate.KNOWN_TORCH_LOSSES.items():
            case = cases[name]
            for package in generate.PACKAGES:
                output = generate.render(package, [], [(case, generate.analytical_loss(name))])
                self.assertIn("abs: 0.000001, rel: 0.0", output)
                if package == "torch":
                    self.assertIn("known divergence", output)
                    self.assertIn(".ValueMismatch", output)
                    self.assertIn(f"assert actual == {generate.number(broken)}", output)
                else:
                    self.assertIn(".Match", output)
                    self.assertNotIn(".ValueMismatch", output)

    def test_large_shift_preserves_binary32_gaps_and_analytic_loss(self):
        import struct
        f32 = lambda value: struct.unpack("f", struct.pack("f", value))[0]
        cases = {c["name"]: c for c in generate.logits_fixtures()}
        base = cases["spacing_safe_base"]["x"]
        shifted = cases["spacing_safe_2p24"]["x"]
        self.assertEqual([f32(x) - f32(shifted[1]) for x in shifted], base)
        self.assertEqual(generate.analytical_loss("spacing_safe_base"),
                         generate.analytical_loss("spacing_safe_2p24"))
        for name in ("equal_1", "equal_2p22", "equal_2p23", "equal_2p24"):
            self.assertEqual(generate.analytical_loss(name), math.log(2))
            self.assertEqual(cases[name]["x"][0], cases[name]["x"][1])

if __name__ == "__main__":
    unittest.main()
