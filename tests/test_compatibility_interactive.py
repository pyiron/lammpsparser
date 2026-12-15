import inspect
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from ase.build import bulk
from ase.constraints import FixAtoms

from lammpsparser.compatibility.data import CalcMDInput, CalcMinimizeInput
from lammpsparser.compatibility.file import lammps_file_interface_function
from lammpsparser.compatibility.interactive import (
    _create_structure,
    lammps_interactive_interface_function as run,
)

POTENTIAL = "1999--Mishin-Y--Al--LAMMPS--ipr1"
RESOURCES = str(Path(__file__).parent.resolve() / "static" / "potential")


@unittest.skipUnless(
    find_spec("lammps") and find_spec("pylammpsmpi"), "requires LAMMPS and pylammpsmpi"
)
class TestInteractive(unittest.TestCase):
    def test_signature(self):
        self.assertEqual(
            inspect.signature(run), inspect.signature(lammps_file_interface_function)
        )

    def test_charge_and_velocities(self):
        atoms = bulk("Al", cubic=True)
        atoms.set_initial_charges([1, -1, 1, -1])
        atoms.set_velocities(np.ones((4, 3)))
        lib = Mock()
        lib.get_natoms.return_value = 4
        _create_structure(lib, atoms, ["Mg", "Al"], "metal", "charge", True)
        self.assertEqual(lib.create_atoms.call_args.args[2], [2] * 4)
        np.testing.assert_allclose(lib.create_atoms.call_args.args[4], 1000)
        np.testing.assert_array_equal(
            lib.scatter_atoms.call_args.args[1], atoms.get_initial_charges()
        )
        self.assertIn("prism", lib.command.call_args.args[0][1])

    @patch("lammpsparser.compatibility.interactive._open_library")
    def test_closes_on_failure(self, library):
        library.return_value.get_natoms.return_value = 0
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "place all atoms"):
                run(d, bulk("Al"), POTENTIAL, resource_path=RESOURCES)
            library.return_value.close.assert_called_once()
            self.assertEqual(list(Path(d).iterdir()), [])


@unittest.skipUnless(
    find_spec("lammps") and find_spec("pylammpsmpi"), "requires LAMMPS and pylammpsmpi"
)
class TestLibrary(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.structure = bulk("Al", cubic=True)

    def test_static(self):
        screen, output, crashed = run(
            self.directory,
            self.structure,
            POTENTIAL,
            resource_path=RESOURCES,
        )
        self.assertFalse(crashed)
        self.assertIn("LAMMPS", screen)
        self.assertEqual(set(output), {"generic", "lammps"})
        np.testing.assert_allclose(output["generic"]["energy_pot"], [-13.44], atol=1e-5)
        np.testing.assert_allclose(
            output["generic"]["positions"][0], self.structure.positions, atol=1e-12
        )
        self.assertEqual(list(Path(self.directory).iterdir()), [])

    def test_md_and_restart(self):
        self.structure.set_constraint(FixAtoms(indices=[0]))
        params = dict(
            working_directory=self.directory,
            structure=self.structure,
            potential=POTENTIAL,
            resource_path=RESOURCES,
        )
        _, output, _ = run(
            **params,
            calc_dataclass=CalcMDInput(temperature=300, n_ionic_steps=5),
            n_print_dump=3,
            n_print_thermo=2,
            dump_final_structure=True,
            write_restart_file=True,
        )
        result = output["generic"]
        np.testing.assert_array_equal(result["steps"], [0, 2, 4, 5])
        self.assertEqual(result["forces"].shape, (3, 4, 3))
        np.testing.assert_allclose(result["forces"][:, 0], 0)
        _, resumed, _ = run(
            **params,
            calc_mode="md",
            read_restart_file=True,
            restart_file=str(Path(self.directory) / "restart.out"),
        )
        np.testing.assert_allclose(
            resumed["generic"]["positions"][0], result["positions"][-1], atol=1e-10
        )

    def test_minimize(self):
        self.structure.positions[0, 0] += 0.1
        potential = pd.Series(
            dict(
                Species=["Al"],
                Config=["pair_style lj/cut 5.0", "pair_coeff * * 0.1 2.5"],
            )
        )
        _, output, _ = run(
            self.directory,
            self.structure,
            potential,
            calc_dataclass=CalcMinimizeInput(max_iter=5),
            input_control_file={"neighbor": "1.0 bin"},
        )
        energies = output["generic"]["energy_pot"]
        self.assertLess(energies[-1], energies[0])
