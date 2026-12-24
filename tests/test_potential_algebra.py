import math
import tempfile
import unittest
from pathlib import Path, PureWindowsPath

from ase import Atoms
from lammpsparser.potential_algebra import (
    PACE,
    ZBL,
    EAMAlloy,
    LennardJones,
    Potentials,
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
    def test_potential_namespace(self):
        types = {
            "LennardJones": LennardJones,
            "EAMAlloy": EAMAlloy,
            "ZBL": ZBL,
            "PACE": PACE,
        }
        self.assertEqual(
            {name for name in dir(Potentials) if not name.startswith("_")}, set(types)
        )
        for name, potential_type in types.items():
            with self.subTest(name=name):
                self.assertIs(getattr(Potentials, name), potential_type)
        model = Potentials.LennardJones(epsilon=0.1, sigma=2.5, cutoff=10).to_lammps(
            Atoms("Ar")
        )
        self.assertEqual(
            model.commands, ("pair_style lj/cut 10.0", "pair_coeff 1 1 0.1 2.5")
        )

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

    def test_invalid_assignments_and_structures(self):
        l = LennardJones(epsilon=0.1, sigma=2.5, cutoff=10)
        with self.assertRaisesRegex(ValidationError, "nonempty and unique"):
            l.on_species()
        with self.assertRaisesRegex(ValidationError, "nonempty and unique"):
            l.on_species("Ni", "Ni")
        with self.assertRaisesRegex(ValidationError, "Unknown species"):
            l.on_pair("Ni", "Fe").to_lammps(AtomsStub())

        class EmptyAtoms(AtomsStub):
            def get_chemical_symbols(self):
                return []

        class CustomSpeciesAtoms(AtomsStub):
            arrays = {"species": ["Fe", "Al", "Ar"]}

        with self.assertRaisesRegex(ValidationError, "Empty structure"):
            l.to_lammps(EmptyAtoms())
        with self.assertRaisesRegex(ValidationError, "Custom species"):
            l.to_lammps(CustomSpeciesAtoms())

    def test_declared_elements_and_missing_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "Ni.eam.alloy"
            eam = EAMAlloy(file=path, elements=("Ni",))
            with self.assertRaisesRegex(ValidationError, "not supported"):
                eam.on_species("Ni", "Al").to_lammps(AtomsStub(), check_files=False)
            eam_without_elements = EAMAlloy(file=path)
            with self.assertRaisesRegex(ValidationError, "Missing potential file"):
                eam_without_elements.on_species("Ni", "Al", "Ar").to_lammps(AtomsStub())

            pace_file = Path(tmpdir) / "NiAl.yaml"
            asi_file = Path(tmpdir) / "NiAl.asi"
            pace = PACE(file=pace_file)
            with self.assertRaisesRegex(ValidationError, "Missing potential file"):
                pace.on_species("Ni", "Al", "Ar").to_lammps(AtomsStub())
            pace_file.touch()
            pace_extrapolation = PACE(
                file=pace_file,
                extrapolation=True,
                asi=asi_file,
            )
            with self.assertRaisesRegex(ValidationError, "Missing potential file"):
                pace_extrapolation.on_species("Ni", "Al", "Ar").to_lammps(AtomsStub())

    def test_pace_options_and_settings(self):
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            PACE(file="test.yaml", product=True, recursive=True)
        with self.assertRaisesRegex(ValueError, "either algorithm"):
            PACE(file="test.yaml", algorithm="product", product=True)
        with self.assertRaisesRegex(ValueError, "requires an ASI"):
            PACE(file="test.yaml", extrapolation=True)
        with self.assertRaisesRegex(ValueError, "require extrapolation"):
            PACE(file="test.yaml", asi="test.asi")

        pace = PACE(
            file="test.yaml",
            algorithm="recursive",
            chunksize=64,
            neigh="shared",
        )
        self.assertEqual(
            pace.settings(),
            ("recursive", "chunksize", 64, "neigh", "shared"),
        )
        extrapolation = PACE(
            file="test.yaml",
            extrapolation=True,
            asi="test.asi",
            product=True,
        )
        self.assertEqual(extrapolation.settings(), ())

    def test_scaled(self):
        l = LennardJones(epsilon=0.1, sigma=2.5, cutoff=10)
        m = (0.7 * l + 0.3 * l).to_lammps(AtomsStub())
        self.assertTrue(m.pair_style.startswith("pair_style hybrid/scaled 0.7 lj/cut"))
        self.assertEqual(len(m.pair_coeff), 12)
        with self.assertRaises(ValidationError):
            _ = math.inf * l 

    def test_hybrid_duplicate_styles_and_overlay(self):
        lj = LennardJones(epsilon=0.1, sigma=2.5, cutoff=10)
        shorter_lj = LennardJones(epsilon=0.2, sigma=2.0, cutoff=8)
        pairwise = (
            lj.on_pair("Ni", "Ni")
            | lj.on_pair("Ni", "Al")
            | lj.on_pair("Al", "Al")
            | shorter_lj.on_pair("Ar", "Ar")
            | shorter_lj.on_pair("Ni", "Ar")
            | shorter_lj.on_pair("Al", "Ar")
        )
        model = pairwise.to_lammps(AtomsStub())
        self.assertEqual(
            model.pair_style,
            "pair_style hybrid lj/cut 10.0 lj/cut 8.0",
        )
        self.assertTrue(any("lj/cut 1" in coeff for coeff in model.pair_coeff))
        self.assertTrue(any("lj/cut 2" in coeff for coeff in model.pair_coeff))

        zbl = ZBL(inner=0.5, outer=1)
        overlay = (
            lj.on_pair("Ni", "Ni")
            | lj.on_pair("Ni", "Al")
            | lj.on_pair("Al", "Al")
            | lj.on_pair("Ar", "Ar")
            | lj.on_pair("Al", "Ar")
            | (lj.on_pair("Ni", "Ar") + zbl.on_pair("Ni", "Ar"))
        ).to_lammps(AtomsStub())
        self.assertTrue(overlay.pair_style.startswith("pair_style hybrid/overlay "))
        self.assertEqual(len(overlay.pair_coeff), 7)
        self.assertRaises(ValueError, ZBL, inner=5, outer=4)

    def test_single_scaled_substyle_and_nonfinite_combined_weight(self):
        lj = LennardJones(epsilon=0.1, sigma=2.5, cutoff=10)
        with self.assertRaisesRegex(ValidationError, "Single scaled substyle"):
            (0.7 * lj).to_lammps(AtomsStub())
        with self.assertRaisesRegex(ValidationError, "Nonfinite"):
            (1e308 * (1e308 * lj)).to_lammps(AtomsStub())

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

    def test_write_input_without_run_zero_and_write_data(self):
        atoms = Atoms(
            "Ar",
            positions=[[0, 0, 0]],
            cell=[5, 5, 5],
            pbc=(True, False, True),
        )
        model = LennardJones(
            epsilon=0.1,
            sigma=2.5,
            cutoff=10,
        ).to_lammps(atoms)
        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "in.lammps"
            data_path = Path(tmpdir) / "structure.data"
            model.write_input(input_path, data_path.name, run_zero=False)
            model.write_data(data_path)
            input_text = input_path.read_text()
            data_text = data_path.read_text()
        self.assertIn("boundary p f p", input_text)
        self.assertIn(f"read_data {data_path.name}", input_text)
        self.assertNotIn("run 0", input_text)
        self.assertIn("Atoms", data_text)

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
