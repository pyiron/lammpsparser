"""Stateful ASE calculations with a persistent pylammpsmpi worker."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ase.atoms import Atoms

from lammpsparser.compatibility.file import _prepare_calculation
from lammpsparser.compatibility.interactive import _initialize_structure, _open_library
from lammpsparser.structure import UnfoldingPrism
from lammpsparser.units import UnitConverter


class LammpsInteractive:
    """Keep one LAMMPS instance alive across evaluations.

    Supply ASE atoms, a potential accepted by the file interface and optionally
    a working directory and MPI core count. Use as a context manager or call
    :meth:`close` explicitly. The default calculation is static. Configure MD
    or minimization before calling :meth:`run`. Repeated runs continue the
    same simulation, including thermostat state. Changing calculation mode or
    replacing the structure rebuilds the box and resets the step counter.

    Getters return the current frame in the same units as the parser's generic
    output. Call run after editing atoms to refresh energies and forces.
    """

    def __init__(
        self,
        structure: Atoms,
        potential,
        working_directory: str = ".",
        *,
        cores: int = 1,
        units: str = "metal",
        resource_path: str | None = None,
        input_control_file: dict | None = None,
        force_skewed: bool = False,
    ):
        self._structure = structure.copy()
        self._directory = Path(working_directory).resolve()
        self._cores = cores
        self._units = units
        self._convert = UnitConverter(units)
        self._potential = potential
        self._resources = str(Path(resource_path).resolve()) if resource_path else None
        self._control = input_control_file
        self._force_skewed = force_skewed
        self._library = None
        self._mode = "static"
        self._kwargs: dict = {}
        self._initialized = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        """Release the worker, including after an unsuccessful calculation."""
        if self._library is not None:
            self._library.close()
            self._library = None
            self._initialized = False

    interactive_close = close

    def interactive_initialize_interface(self):
        """Open the library lazily and apply the current calculation settings."""
        if self._initialized:
            return
        commands, atoms, species, style = _prepare_calculation(
            structure=self._structure,
            potential=self._potential,
            calc_mode=self._mode,
            calc_kwargs=self._kwargs,
            units=self._units,
            resource_path=self._resources,
            input_control_file=self._control,
            dump_path=None,
        )
        if self._library is None:
            from pylammpsmpi import LammpsBase

            self._library = _open_library(
                lammps_class=LammpsBase,
                directory=self._directory,
                cores=self._cores,
            )
        else:
            self._library.command("clear")
        self._prism, remaining = _initialize_structure(
            self._library,
            commands,
            atoms,
            species,
            self._units,
            style,
            self._force_skewed,
        )
        self._species = np.asarray(species)
        self._structure = atoms
        self._library.command(remaining[:-1])
        self._execute = remaining[-1]
        self._initialized = True

    @property
    def _lmp(self):
        self.interactive_initialize_interface()
        return self._library

    def command(self, command: str):
        """Send a LAMMPS command to the active simulation in native units."""
        self._lmp.command(command)

    def _configure(self, mode, kwargs):
        if self._initialized:
            self._structure = self.structure
        self._mode, self._kwargs = mode, kwargs
        self._initialized = False

    def calc_static(self):
        """Select a zero-step evaluation."""
        self._configure("static", {})

    def calc_md(self, n_ionic_steps: int = 1, **kwargs):
        """Configure an MD segment using the file interface's MD keywords."""
        self._configure("md", dict(n_ionic_steps=n_ionic_steps, **kwargs))

    def calc_minimize(self, **kwargs):
        """Configure a minimization using the file interface's keywords."""
        self._configure("minimize", kwargs)

    def interactive_execute(self):
        """Execute one configured segment without transferring a snapshot."""
        self.interactive_initialize_interface()
        self.command(self._execute)

    def run(self) -> dict:
        """Execute and return a single frame, without a leading time axis."""
        self.interactive_execute()
        return self.interactive_fetch()

    def interactive_fetch(self) -> dict:
        """Read a snapshot directly from LAMMPS without advancing time."""
        return {
            "steps": self.interactive_steps_getter(),
            "cells": self.interactive_cells_getter(),
            "positions": self.interactive_positions_getter(),
            "forces": self.interactive_forces_getter(),
            "velocities": self.interactive_velocities_getter(),
            "indices": self.interactive_indices_getter(),
            "energy_pot": self.interactive_energy_pot_getter(),
            "energy_tot": self.interactive_energy_tot_getter(),
            "volume": self.interactive_volume_getter(),
            "temperature": self.interactive_temperatures_getter(),
            "pressures": self.interactive_pressures_getter(),
        }

    @property
    def structure(self) -> Atoms:
        """Return an independent ASE copy reflecting the live simulation."""
        atoms = self._structure.copy()
        if self._initialized:
            atoms.set_cell(self.interactive_cells_getter())
            atoms.set_positions(
                self.interactive_positions_getter(), apply_constraint=False
            )
            atoms.set_chemical_symbols(
                self._species[self._lmp.gather_atoms("type") - 1]
            )
            atoms.set_velocities(self.interactive_velocities_getter())
        return atoms

    @structure.setter
    def structure(self, structure: Atoms):
        self._structure = structure.copy()
        self._initialized = False

    def interactive_structure_setter(self, structure: Atoms):
        self.structure = structure

    def _vectors(self, name, label):
        values = self._lmp.gather_atoms(name) @ self._prism.R.T
        return self._convert.convert_array_to_pyiron_units(values, label)

    def interactive_positions_getter(self):
        return self._vectors("x", "positions")

    def interactive_forces_getter(self):
        return self._vectors("f", "forces")

    def interactive_velocities_getter(self):
        return self._vectors("v", "velocities")

    def _set_vectors(self, name, vectors, quantity):
        values = np.asarray(vectors, dtype=float)
        if values.shape != (len(self._structure), 3):
            raise ValueError("Expected one three-component vector per atom")
        self._lmp.scatter_atoms(
            name, values @ self._prism.R * self._convert.pyiron_to_lammps(quantity)
        )

    def interactive_positions_setter(self, positions):
        self._set_vectors("x", positions, "distance")

    def interactive_velocities_setter(self, velocities):
        self._set_vectors("v", velocities, "velocity")

    def interactive_cells_getter(self):
        lo, hi, xy, yz, xz, *_ = self._lmp.extract_box()
        cell = np.diag(np.subtract(hi, lo))
        cell[1, 0], cell[2, 0], cell[2, 1] = xy, xz, yz
        return self._prism.unfold_cell(cell) * self._convert.lammps_to_pyiron(
            "distance"
        )

    def interactive_cells_setter(self, cell):
        """Change the box while keeping fractional coordinates fixed."""
        prism = UnfoldingPrism(
            np.asarray(cell) * self._convert.pyiron_to_lammps("distance"), digits=15
        )
        x, y, z, xy, xz, yz = prism.get_lammps_prism_str()
        if not self._lmp.extract_setting("triclinic"):
            self.command("change_box all triclinic")
        self.command(
            f"change_box all x final 0 {x} y final 0 {y} z final 0 {z} xy final {xy} xz final {xz} yz final {yz} remap units box"
        )
        self._prism = prism

    def interactive_indices_getter(self):
        """Return zero-based indices into the initial structure's sorted species."""
        types = self._lmp.gather_atoms("type")
        symbols = np.unique(self._structure.get_chemical_symbols())
        return np.searchsorted(symbols, self._species[types - 1])

    def interactive_indices_setter(self, indices):
        symbols = np.unique(self._structure.get_chemical_symbols())
        ids = np.asarray(indices)
        if (
            ids.shape != (len(self._structure),)
            or ids.dtype.kind not in "iu"
            or np.any((ids < 0) | (ids >= len(symbols)))
        ):
            raise ValueError("Expected one valid species index per atom")
        self.interactive_initialize_interface()
        mapping = [list(self._species).index(s) + 1 for s in symbols]
        self._lmp.scatter_atoms("type", np.asarray(mapping)[ids])

    def _thermo(self, key, quantity):
        return float(self._lmp.get_thermo(key)) * self._convert.lammps_to_pyiron(
            quantity
        )

    def interactive_steps_getter(self):
        return int(self._lmp.get_thermo("step"))

    def interactive_temperatures_getter(self):
        return self._thermo("temp", "temperature")

    def interactive_volume_getter(self):
        return self._thermo("vol", "volume")

    def interactive_energy_pot_getter(self):
        return self._thermo("pe", "energy")

    def interactive_energy_tot_getter(self):
        return self._thermo("etotal", "energy")

    def interactive_pressures_getter(self):
        xx, yy, zz, xy, xz, yz = [
            self._thermo("p" + key, "pressure")
            for key in ("xx", "yy", "zz", "xy", "xz", "yz")
        ]
        pressure = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        return self._prism.R @ pressure @ self._prism.R.T
