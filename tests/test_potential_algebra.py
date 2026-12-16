import tempfile
import unittest
from pathlib import Path, PureWindowsPath

from lammpsparser.potential_algebra import (
    PACE,
    ZBL,
    EAMAlloy,
    LennardJones,
    ValidationError,
    token,
)


class AtomsStub:
    arrays = {}
    pbc = (True, True, True)

    def get_chemical_symbols(self):
        return ["Ni", "Al", "Ar"]

    def copy(self):
        return self


class TestPotentialAlgebra(unittest.TestCase):
    def test_potential_method_interfaces(self):
        pairwise = (
            LennardJones(epsilon=0.1, sigma=2.5, cutoff=10),
            ZBL(inner=0.5, outer=1),
        )
        many_body = (EAMAlloy(file="test.eam"), PACE(file="test.yaml"))
        for potential in pairwise:
            with self.subTest(potential=type(potential).__name__):
                self.assertIn("on_pair", dir(potential))
                self.assertIn("coefficients", dir(potential))
                self.assertNotIn("mapping", dir(potential))
                self.assertEqual(potential.on_pair("Ni", "Al").species, ("Ni", "Al"))
                self.assertEqual(
                    potential.to_lammps(AtomsStub()).pair_coeff,
                    potential.on_species("Ni", "Al", "Ar")
                    .to_lammps(AtomsStub())
                    .pair_coeff,
                )
        for potential in many_body:
            with self.subTest(potential=type(potential).__name__):
                self.assertNotIn("on_pair", dir(potential))
                self.assertNotIn("coefficients", dir(potential))
                self.assertFalse(hasattr(potential, "on_pair"))
                self.assertFalse(hasattr(potential, "coefficients"))
                self.assertIn("mapping", dir(potential))
                self.assertEqual(
                    potential.to_lammps(AtomsStub(), check_files=False).pair_coeff,
                    potential.on_species("Ni", "Al", "Ar")
                    .to_lammps(AtomsStub(), check_files=False)
                    .pair_coeff,
                )

    def test_windows_path_token(self):
        self.assertEqual(
            token(PureWindowsPath("C:/some folder/potential.eam")),
            '"C:/some folder/potential.eam"',
        )
        with self.assertRaises(ValidationError):
            token(r"C:\some\folder\potential.eam")

    def test_hybrid(self):
        e = EAMAlloy(file="test.eam")
        l = LennardJones(epsilon=0.1, sigma=2.5, cutoff=10)
        p = (
            e.on_species("Ni", "Al")
            | l.on_pair("Ni", "Ar")
            | l.on_pair("Al", "Ar")
            | l.on_pair("Ar", "Ar")
        )
        m = p.to_lammps(AtomsStub(), check_files=False)
        self.assertEqual(
            m.pair_style,
            "pair_style hybrid eam/alloy lj/cut 10.0",
        )
        self.assertTrue(m.pair_coeff[0].endswith("Al NULL Ni"))
        self.assertEqual(len(m.pair_coeff), 4)

    def test_conflict(self):
        l = LennardJones(epsilon=0.1, sigma=2.5, cutoff=10)
        with self.assertRaisesRegex(ValidationError, "Overlapping"):
            (l | l).validate(AtomsStub())

    def test_missing(self):
        l = LennardJones(epsilon=0.1, sigma=2.5, cutoff=10)
        with self.assertRaisesRegex(ValidationError, "Missing"):
            l.on_pair("Ni", "Al").validate(AtomsStub())

    def test_scaled(self):
        l = LennardJones(epsilon=0.1, sigma=2.5, cutoff=10)
        m = (0.7 * l + 0.3 * l).to_lammps(AtomsStub())
        self.assertTrue(m.pair_style.startswith("pair_style hybrid/scaled 0.7 lj/cut"))
        self.assertEqual(len(m.pair_coeff), 12)

    def test_write_input(self):
        l = LennardJones(epsilon=0.1, sigma=2.5, cutoff=10)
        m = l.on_species("Ni", "Al", "Ar").to_lammps(AtomsStub())
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "in.lammps"
            m.write_input(path)
            lines = path.read_text().splitlines()
        self.assertEqual(lines[4], m.pair_style)
        self.assertEqual(tuple(lines[5:-1]), m.pair_coeff)
        self.assertEqual(lines[-1], "run 0")

    def test_pace(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pace_file = Path(tmpdir) / "NiAl.yaml"
            pace_file.write_text("")
            pace = PACE(file=pace_file, product=True)
            m = pace.on_species("Ni", "Al", "Ar").to_lammps(AtomsStub())
            self.assertEqual(m.pair_style, "pair_style pace product")
            self.assertEqual(
                m.pair_coeff[0],
                f"pair_coeff * * {pace_file.resolve().as_posix()} Al Ar Ni",
            )

    def test_pace_extrapolation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pace_file = Path(tmpdir) / "NiAl.yaml"
            asi_file = Path(tmpdir) / "NiAl.asi"
            pace_file.write_text("")
            asi_file.write_text("")
            pace = PACE(
                file=pace_file,
                extrapolation=True,
                asi=asi_file,
            )
            m = pace.on_species("Ni", "Al", "Ar").to_lammps(AtomsStub())
            self.assertEqual(m.pair_style, "pair_style pace/extrapolation")
            self.assertEqual(
                m.pair_coeff[0],
                (
                    "pair_coeff * * "
                    f"{pace_file.resolve().as_posix()} "
                    f"{asi_file.resolve().as_posix()} Al Ar Ni"
                ),
            )


if __name__ == "__main__":
    unittest.main()
