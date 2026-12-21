import importlib.util
import os
import pathlib
import sys
import types
import unittest
from io import StringIO
from shutil import rmtree
from unittest.mock import patch

import numpy as np
from ase.atoms import Atoms
from ase.build import bulk
from ase.io.lammpsdata import read_lammps_data

from lammpsparser import write_lammps_structure
from lammpsparser.structure import (
    LammpsStructure,
    UnfoldingPrism,
    structure_to_lammps,
)


class TestLammpsStructure(unittest.TestCase):
    def setUp(self):
        self.output_folder = os.path.abspath(os.path.join(__file__, "..", "structure"))
        pathlib.Path(self.output_folder).mkdir(exist_ok=True, parents=True)

    @classmethod
    def tearDownClass(cls):
        rmtree(os.path.abspath(os.path.join(__file__, "..", "structure")))

    def test_unfolding_prism(self):
        if sys.version_info[1] > 10:
            with self.assertRaises(IndexError):
                UnfoldingPrism(cell=np.array([]))
            with self.assertRaises(TypeError):
                UnfoldingPrism(cell=[[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
        structure = bulk("Al", a=4.05)
        up = UnfoldingPrism(cell=structure.cell, pbc=[False, False, False])
        up_vec = np.array([float(s) for s in up.get_lammps_prism_str()])
        ref_vec = np.array(
            [
                2.8637824638,
                2.4801083646,
                2.3382685902,
                1.4318912319,
                1.4318912319,
                0.8267027882,
            ]
        )
        self.assertTrue(np.all(np.isclose(up_vec, ref_vec)))

    def test_structure_to_lammps_with_velocity(self):
        structure = bulk("Al", a=4.05)
        structure.set_velocities([[1.0, 1.0, 1.0]])
        structure_lammps = structure_to_lammps(structure=structure)
        self.assertEqual(len(structure), len(structure_lammps))
        self.assertTrue(
            np.all(
                np.isclose(
                    np.abs(structure_lammps.cell),
                    np.array(
                        [
                            [2.8637824638055176, 0.0, 0.0],
                            [1.4318912319, 2.4801083645, 0.0],
                            [1.4318912319, 0.8267027881, 2.3382685902],
                        ]
                    ),
                )
            )
        )
        self.assertTrue(
            np.all(
                np.isclose(
                    structure_lammps.get_velocities(),
                    np.array([[1.41421356, 0.81649658, 0.57735027]]),
                )
            )
        )

    def test_structure_to_lammps_without_velocity(self):
        structure = bulk("Al", a=4.05)
        structure_lammps = structure_to_lammps(structure=structure)
        self.assertEqual(len(structure), len(structure_lammps))
        self.assertTrue(
            np.all(
                np.isclose(
                    np.abs(structure_lammps.cell),
                    np.array(
                        [
                            [2.8637824638055176, 0.0, 0.0],
                            [1.4318912319, 2.4801083645, 0.0],
                            [1.4318912319, 0.8267027881, 2.3382685902],
                        ]
                    ),
                )
            )
        )

    def test_structure_atomic_non_cubic(self):
        structure = bulk("Al", a=4.05)
        structure.set_velocities([[1.0, 1.0, 1.0]])
        write_lammps_structure(
            structure=structure,
            potential_elements=["Ni", "Al", "H"],
            file_name="lammps.data",
            units="metal",
            working_directory=self.output_folder,
        )
        path = pathlib.Path(self.output_folder) / "lammps.data"
        data = path.read_text()
        self.assertIn("xy xz yz", data)
        self.assertIn("3 atom types", data)
        self.assertIn("Masses", data)
        result = read_lammps_data(str(path))
        np.testing.assert_array_equal(result.arrays["type"], [2])
        np.testing.assert_allclose(result.get_masses(), structure.get_masses())
        np.testing.assert_allclose(result.positions, 0)
        np.testing.assert_allclose(
            result.cell, UnfoldingPrism(structure.cell).lammps_tilt
        )
        velocity = data.split("Velocities")[1].split()
        np.testing.assert_allclose(
            np.array(velocity, float), [1, 1414.213562, 816.496581, 577.350269]
        )
        np.testing.assert_allclose(structure.get_velocities(), 1)

    def test_structure_atomic_cubic(self):
        structure = bulk("Al", a=4.0, cubic=True)
        structure.set_array("type", np.ones(len(structure), dtype=int))
        structure.set_masses([28.0] * len(structure))
        path = pathlib.Path(self.output_folder) / "lammps_cubic.data"
        for force in (False, True):
            with self.subTest(force_skewed=force):
                write_lammps_structure(
                    structure,
                    ["Ni", "Al", "H"],
                    file_name=str(path),
                    force_skewed=force,
                )
                data = path.read_text()
                self.assertEqual("xy xz yz" in data, force)
                self.assertNotIn("Velocities", data)
                result = read_lammps_data(str(path))
                np.testing.assert_allclose(result.cell, structure.cell)
                np.testing.assert_allclose(result.positions, structure.positions)
                np.testing.assert_array_equal(result.arrays["type"], [2] * 4)
                np.testing.assert_allclose(result.get_masses(), 26.981538, rtol=1e-6)
                np.testing.assert_array_equal(structure.arrays["type"], [1] * 4)
                np.testing.assert_allclose(structure.get_masses(), 28.0)

    def test_unsupported_atom_styles(self):
        for style in ("full", "bond", "unknown"):
            with (
                self.subTest(style=style),
                self.assertRaisesRegex(ValueError, "Unsupported atom style"),
            ):
                write_lammps_structure(
                    bulk("Al"),
                    ["Al"],
                    atom_type=style,
                    working_directory=self.output_folder,
                )

    def test_small_tilt(self):
        atoms = bulk("Al", a=10, cubic=True)
        atoms.cell[1, 0] = 0.0015
        writer = LammpsStructure()
        writer.el_eam_lst = ["Al"]
        writer.structure = atoms
        result = read_lammps_data(StringIO(writer._string_input))
        np.testing.assert_allclose(result.cell, atoms.cell)

    def test_lammps_structure(self):
        ls = LammpsStructure()
        with self.assertRaises(ValueError):
            ls.get_lammps_id_dict(el_eam_lst=[])

    def test_lammps_structure_header(self):
        structure = bulk("Al", a=4.0, cubic=True)
        ls = LammpsStructure()
        output_str = ls.lammps_header(
            structure=structure,
            cell_dimensions="3",
            species_lammps_id_dict={"Al": 1},
            nbonds=95,
            nangles=50,
            nbond_types=10,
            nangle_types=18,
        )
        reference_str = [
            "Start File for LAMMPS ",
            "4 atoms ",
            "1 atom types ",
            "95 bonds",
            "50 angles",
            "10 bond types",
            "18 angle types",
            "",
            "3",
            "Masses",
            "",
            "  1 26.981538  # (Al) ",
            "",
            "",
        ]
        self.assertEqual(output_str.split("\n"), reference_str)

    def test_lammps_structure_potential(self):
        ls = LammpsStructure()
        ls.potential = "test"
        self.assertEqual(ls.potential, "test")

    def test_lammps_structure_no_structure(self):
        ls = LammpsStructure()
        with self.assertRaises(ValueError):
            ls.simulation_cell()
        with self.assertRaises(ValueError):
            ls.structure_atomic()
        with self.assertRaises(ValueError):
            ls.rotate_positions(structure=None)
        with self.assertRaises(ValueError):
            ls.rotate_velocities(structure=None)

    def test_skewed_cell(self):
        structure = bulk("Al")
        cell = structure.cell
        cell[0, 1] = cell[0, 0] * 0.6
        up = UnfoldingPrism(cell=cell)
        self.assertFalse(np.all(np.isclose(up.A, cell)))

    def test_unfolding_prism_bool_pbc(self):
        structure = bulk("Al", a=4.05)
        up = UnfoldingPrism(cell=structure.cell, pbc=True)
        self.assertIsNotNone(up)
        up_false = UnfoldingPrism(cell=structure.cell, pbc=False)
        self.assertIsNotNone(up_false)

    def test_unfolding_prism_folding_edge_cases(self):
        # Create a cell with a large xy component to trigger folding branches
        a = 3.52
        cell = np.array(
            [
                [a, 0.0, 0.0],
                [a * 0.6, a, 0.0],
                [0.0, a * 0.6, a],
            ]
        )
        up = UnfoldingPrism(cell=cell, pbc=(True, True, True))
        self.assertIsNotNone(up)

    def test_import_fallback_to_lammpsrun_prism(self):
        structure_path = os.path.abspath(
            os.path.join(__file__, "..", "..", "src", "lammpsparser", "structure.py")
        )
        original_import = __import__
        import_fail_count = {"lammps": 0}
        fake_lammpsrun = types.ModuleType("ase.calculators.lammpsrun")
        fake_lammpsrun.prism = object

        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "ase.calculators.lammps" and import_fail_count["lammps"] == 0:
                import_fail_count["lammps"] += 1
                raise ImportError
            return original_import(name, globals, locals, fromlist, level)

        with (
            patch.dict(
                sys.modules,
                {"ase.calculators.lammpsrun": fake_lammpsrun},
                clear=False,
            ),
            patch("builtins.__import__", side_effect=fake_import),
        ):
            spec = importlib.util.spec_from_file_location(
                "lammpsparser.structure_fallback_test", structure_path
            )
            self.assertIsNotNone(spec)
            self.assertIsNotNone(spec.loader)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

        self.assertIsNotNone(module.PrismBase)

    def test_get_velocities_input_string_two_dimensional_positions(self):
        class DummyStructure:
            def __init__(self):
                self.positions = np.array([[0.0, 0.0]])
                self._velocities = np.array([[1.0, 2.0, 3.0]])

            def __len__(self):
                return len(self.positions)

            def get_velocities(self):
                return self._velocities

            def set_velocities(self, velocities):
                self._velocities = velocities

        lmp_structure = LammpsStructure()
        lmp_structure._structure = DummyStructure()

        with patch.object(
            LammpsStructure,
            "rotate_velocities",
            return_value=[np.array([1.5, 2.5])],
        ):
            velocity_str = lmp_structure._get_velocities_input_string()

        self.assertEqual(velocity_str, "Velocities\n\n1 1.500000 2.500000\n")

    def test_structure_charge(self):
        atoms = Atoms("FeO", positions=[[0, 0, 0], [1, 2, 3]], cell=[5] * 3)
        atoms.set_initial_charges([1.25, -1.25])
        atoms.set_velocities([[0.01, 0, 0], [0, -0.02, 0]])
        for units, scale in (("metal", 1000), ("real", 1)):
            with self.subTest(units=units):
                writer = LammpsStructure(atom_type="charge", units=units)
                writer.el_eam_lst = ["O", "Fe"]
                writer.structure = atoms
                data = writer._string_input
                result = read_lammps_data(StringIO(data), units=units)
                np.testing.assert_allclose(result.get_initial_charges(), [1.25, -1.25])
                np.testing.assert_array_equal(result.arrays["type"], [2, 1])
                np.testing.assert_allclose(result.positions, atoms.positions)
                rows = np.loadtxt(StringIO(data.split("Velocities")[1]))
                np.testing.assert_allclose(rows[:, 1:], atoms.get_velocities() * scale)
                writer.structure = atoms
                self.assertEqual(data, writer._string_input)
