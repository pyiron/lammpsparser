"""Run LAMMPS through the optional pylammpsmpi library."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from ase.atoms import Atoms
from ase.data import atomic_masses, atomic_numbers

from lammpsparser.compatibility.data import CalcMDInput, CalcMinimizeInput
from lammpsparser.compatibility.file import _prepare_calculation
from lammpsparser.output import parse_lammps_output
from lammpsparser.structure import LammpsStructure, UnfoldingPrism, is_skewed
from lammpsparser.units import UnitConverter


def _open_library(lammps_class, directory, cores=1, screen="none", log="none"):
    directory.mkdir(exist_ok=True, parents=True)
    return lammps_class(
        cores=cores,
        working_directory=str(directory),
        hostname_localhost=True,
        cmdargs=["-screen", str(screen), "-log", str(log)],
    )


def _create_structure(lmp, structure, species, units, atom_type, force_skewed):
    """Populate an empty LAMMPS box in ASE atom order, including momenta."""
    scale = UnitConverter(units).pyiron_to_lammps
    prism = UnfoldingPrism(structure.cell * scale("distance"), digits=15)
    x, y, z, xy, xz, yz = prism.get_lammps_prism_str()
    bounds = f"0 {x} 0 {y} 0 {z}"
    region = (
        f"prism {bounds} {xy} {xz} {yz}"
        if force_skewed or is_skewed(structure)
        else f"block {bounds}"
    )
    types = LammpsStructure.get_lammps_id_dict(species)
    lmp.command(
        [
            "atom_modify map array",
            f"region simulation {region} units box",
            f"create_box {len(species)} simulation",
            *[
                f"mass {i} {atomic_masses[atomic_numbers[symbol]] * scale('mass'):.15g}"
                for symbol, i in types.items()
            ],
        ]
    )
    velocities = structure.get_velocities() @ prism.R * scale("velocity")
    lmp.create_atoms(
        len(structure),
        list(range(1, len(structure) + 1)),
        [types[s] for s in structure.get_chemical_symbols()],
        (structure.positions @ prism.R * scale("distance")).ravel().tolist(),
        velocities.ravel().tolist(),
    )
    if lmp.get_natoms() != len(structure):
        raise ValueError("LAMMPS could not place all atoms inside the simulation box")
    if atom_type == "charge":
        lmp.scatter_atoms("q", structure.get_initial_charges() * scale("charge"))
    return prism


def _initialize_structure(
    lmp, commands, structure, species, units, atom_type, force_skewed
):
    """Replace the shared read_data command with direct atom creation."""
    index = commands.index("read_data lammps.data")
    lmp.command(commands[:index])
    prism = _create_structure(lmp, structure, species, units, atom_type, force_skewed)
    return prism, commands[index + 1 :]


def lammps_interactive_interface_function(
    working_directory: str,
    structure: Atoms,
    potential: str,
    calc_mode: str = "static",
    calc_kwargs: dict | None = None,
    calc_dataclass: CalcMDInput | CalcMinimizeInput | None = None,
    units: str = "metal",
    lmp_command: str | None = None,
    resource_path: str | None = None,
    input_control_file: dict | None = None,
    write_restart_file: bool = False,
    read_restart_file: bool = False,
    restart_file: str = "restart.out",
    dump_final_structure: bool = False,
    n_print_dump: int | None = None,
    n_print_thermo: int | None = None,
    force_skewed: bool = False,
):
    """Run a static, MD or minimization calculation using pylammpsmpi.

    Arguments and results match :func:`~lammpsparser.compatibility.file.lammps_file_interface_function`.
    The executable command is accepted for compatibility and ignored. The first
    return value is the LAMMPS screen text. Commands and atoms go directly to
    the library. Temporary native output preserves the exact dump and thermo
    schedules, including intermediate minimizer iterations. Restart files
    requested by the caller persist in the working directory.
    """
    from pylammpsmpi import LammpsBase

    directory = Path(working_directory).resolve()
    directory.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=directory) as tmp:
        commands, structure, species, atom_type = _prepare_calculation(
            structure=structure,
            potential=potential,
            calc_mode=calc_mode,
            calc_kwargs=calc_kwargs,
            calc_dataclass=calc_dataclass,
            units=units,
            resource_path=str(Path(resource_path).resolve()) if resource_path else None,
            input_control_file=input_control_file,
            write_restart_file=write_restart_file,
            read_restart_file=read_restart_file,
            restart_file=restart_file,
            dump_final_structure=dump_final_structure,
            n_print_dump=n_print_dump,
            n_print_thermo=n_print_thermo,
            dump_path=f"{Path(tmp).name}/dump.out",
        )
        screen = Path(tmp) / "screen"
        with closing(
            _open_library(
                lammps_class=LammpsBase,
                directory=directory,
                screen=screen,
                log=Path(tmp) / "log.lammps",
            )
        ) as lmp:
            if read_restart_file:
                source = Path(restart_file).resolve()
                commands[1] = f'read_restart "{source}"'
            else:
                _, commands = _initialize_structure(
                    lmp, commands, structure, species, units, atom_type, force_skewed
                )
            lmp.command(commands)
        output = parse_lammps_output(
            working_directory=tmp,
            structure=structure,
            potential_elements=species,
            units=units,
        )
        return screen.read_text(), output, False
