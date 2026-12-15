import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from ase.build import bulk

from lammpsparser.compatibility.interactiveclass import LammpsInteractive


def potential():
    return pd.Series(
        dict(
            Species=["Mg", "Al"],
            Config=["pair_style lj/cut 5.0", "pair_coeff * * 0.1 2.5"],
        )
    )


@unittest.skipUnless(
    find_spec("lammps") and find_spec("pylammpsmpi"), "requires LAMMPS and pylammpsmpi"
)
class TestSession(unittest.TestCase):
    def test_validate_before_start(self):
        with LammpsInteractive(bulk("Al"), potential()) as job:
            with self.assertRaises(ValueError):
                job.interactive_positions_setter([1, 2, 3])
            with self.assertRaises(ValueError):
                job.interactive_indices_setter([-1])
            self.assertEqual(len(job.structure), 1)

    @patch("lammpsparser.compatibility.interactiveclass._open_library")
    def test_error_cleanup(self, open_library):
        lib = open_library.return_value
        lib.command.side_effect = RuntimeError("library error")
        with self.assertRaisesRegex(RuntimeError, "library error"):
            with LammpsInteractive(bulk("Al"), potential(), cores=2) as job:
                job.run()
        job.close()
        lib.close.assert_called_once()
        self.assertEqual(open_library.call_args.kwargs["cores"], 2)


@unittest.skipUnless(
    find_spec("lammps") and find_spec("pylammpsmpi"), "requires LAMMPS and pylammpsmpi"
)
class TestPersistentLibrary(unittest.TestCase):
    def setUp(self):
        self.work = self.enterContext(tempfile.TemporaryDirectory())
        self.atoms = bulk("Al", cubic=True)
        self.job = self.enterContext(
            LammpsInteractive(
                self.atoms,
                potential(),
                self.work,
                cores=int(os.getenv("LAMMPS_TEST_CORES", "1")),
            )
        )

    def test_edit_atoms(self):
        job = self.job
        initial = job.run()
        self.assertAlmostEqual(initial["volume"], self.atoms.get_volume())
        self.assertAlmostEqual(initial["energy_pot"], initial["energy_tot"])
        np.testing.assert_allclose(initial["pressures"], initial["pressures"].T)
        positions = self.atoms.positions.copy()
        positions[0, 0] += 0.1
        job.interactive_positions_setter(positions)
        displaced = job.run()
        np.testing.assert_allclose(displaced["positions"], positions, atol=1e-12)
        self.assertGreater(displaced["energy_pot"], initial["energy_pot"])
        self.assertLess(displaced["forces"][0, 0], 0)
        job.calc_minimize(max_iter=10)
        relaxed = job.run()
        self.assertLess(relaxed["energy_pot"], displaced["energy_pot"])
        self.assertEqual(self.atoms.positions[0, 0], 0)
        self.assertEqual(list(Path(self.work).iterdir()), [])

    def test_md_continues(self):
        self.job.calc_md(n_ionic_steps=3, temperature=300)
        frame = self.job.run()
        self.assertEqual(frame["steps"], 3)
        self.assertGreater(frame["temperature"], 0)
        self.job.interactive_execute()
        self.assertEqual(self.job.interactive_fetch()["steps"], 6)
        self.job.calc_static()
        self.assertEqual(self.job.run()["steps"], 0)

    def test_cell_and_species(self):
        job = self.job
        atoms = self.atoms.copy()
        atoms[0].symbol = "Mg"
        job.interactive_structure_setter(atoms)
        np.testing.assert_array_equal(job.run()["indices"], [1, 0, 0, 0])
        job.interactive_indices_setter([0, 1, 0, 0])
        self.assertEqual(job.structure.get_chemical_symbols(), ["Al", "Mg", "Al", "Al"])
        cell = atoms.cell.array.copy()
        cell[1, 0] += 0.4
        job.interactive_cells_setter(cell)
        np.testing.assert_allclose(job.run()["cells"], cell, atol=1e-12)
        job.interactive_cells_setter(atoms.cell)
        np.testing.assert_allclose(
            job.interactive_cells_getter(), atoms.cell, atol=1e-12
        )
        velocities = np.arange(12).reshape(4, 3) * 0.0001
        job.interactive_velocities_setter(velocities)
        np.testing.assert_allclose(
            job.interactive_velocities_getter(), velocities, atol=1e-12
        )

    def test_rotated_frame(self):
        atoms = self.atoms.copy()
        atoms.positions += 0.25
        atoms.positions[0, 0] += 0.1
        self.job.structure = atoms
        reference = self.job.run()
        atoms.rotate(35, "z", rotate_cell=True)
        self.job.structure = atoms
        rotated = self.job.run()
        rotation = np.linalg.solve(self.atoms.cell.array, atoms.cell.array)
        for key in ["cells", "forces", "positions"]:
            np.testing.assert_allclose(
                rotated[key], reference[key] @ rotation, atol=1e-10
            )
        np.testing.assert_allclose(
            rotated["pressures"],
            rotation.T @ reference["pressures"] @ rotation,
            atol=1e-10,
        )
