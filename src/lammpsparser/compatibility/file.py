from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
from dataclasses import asdict

import pandas
from ase.atoms import Atoms

from lammpsparser.compatibility.calculate import (
    calc_md,
    calc_minimize,
    calc_static,
)
from lammpsparser.compatibility.constraints import set_selective_dynamics
from lammpsparser.compatibility.data import CalcMDInput, CalcMinimizeInput
from lammpsparser.output import parse_lammps_output
from lammpsparser.potential import get_potential_by_name
from lammpsparser.potential_algebra import LammpsModel
from lammpsparser.structure import write_lammps_datafile


def lammps_file_interface_function(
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
    """
    A single function to execute a LAMMPS calculation based on the LAMMPS job interface implemented in lammpsparser

    Examples:

    >>> import os
    >>> from ase.build import bulk
    >>> from lammpsparser.compatibility.file import lammps_file_interface_function
    >>>
    >>> shell_output, parsed_output, job_crashed = lammps_file_interface_function(
    ...     working_directory=os.path.abspath("lmp_working_directory"),
    ...     structure=bulk("Al", cubic=True),
    ...     potential='2009--Mendelev-M-I--Al-Mg--LAMMPS--ipr1',
    ...     calc_mode="md",
    ...     calc_kwargs={"temperature": 500.0, "pressure": 0.0, "n_ionic_steps": 1000, "n_print": 100},
    ...     cutoff_radius=None,
    ...     units="metal",
    ...     bonds_kwargs={},
    ...      enable_h5md=False,
    ... )

    Args:
        working_directory (str): directory in which the LAMMPS calculation is executed
        structure (Atoms): ase.atoms.Atoms - atomistic structure
        potential (str): Name of the LAMMPS potential based on the NIST database and the OpenKIM database
        calc_mode (str): select mode of calculation ["static", "md", "minimize", "vcsgc"]
        calc_kwargs (dict): key-word arguments for the calculate function, the input parameters depend on the calc_mode:
          "static": No parameters
          "md": "temperature", "pressure", "n_ionic_steps", "time_step", "n_print", "temperature_damping_timescale",
                "pressure_damping_timescale", "seed", "tloop", "initial_temperature", "langevin", "delta_temp",
                "delta_press", "rotation_matrix"
          "minimize": "ionic_energy_tolerance", "ionic_force_tolerance", "max_iter", "pressure", "n_print", "style",
                      "rotation_matrix"
          "vcsgc": "mu", "ordered_element_list", "target_concentration", "kappa", "mc_step_interval", "swap_fraction",
                   "temperature_mc", "window_size", "window_moves", "temperature", "pressure", "n_ionic_steps",
                   "time_step", "n_print", "temperature_damping_timescale", "pressure_damping_timescale", "seed",
                   "initial_temperature", "langevin", "rotation_matrix"
        calc_dataclass (CalcMDInput or CalcMinimizeInput): dataclass containing the parameters for the calculation,
                                                           if calc_dataclass is provided
        cutoff_radius (float): cut-off radius for the interatomic potential
        units (str): Units for LAMMPS
        bonds_kwargs (dict): key-word arguments to create atomistic bonds:
          "species", "element_list", "cutoff_list", "max_bond_list", "bond_type_list", "angle_type_list",
        server_kwargs (dict): key-word arguments to create server object - the available parameters are:
          "user", "host", "run_mode", "queue", "qid", "cores", "threads", "new_h5", "structure_id", "run_time",
          "memory_limit", "accept_crash", "additional_arguments", "gpus", "conda_environment_name",
          "conda_environment_path"
        enable_h5md (bool): activate h5md mode for LAMMPS
        write_restart_file (bool): enable writing the LAMMPS restart file
        read_restart_file (bool): enable loading the LAMMPS restart file
        restart_file (str): file name of the LAMMPS restart file to copy
        dump_final_structure (bool): in "md" mode, append a ``write_dump`` command after the ``run`` command to capture
            the final structure in ``dump.out`` if last step is not a regular dump step. Disabled by default.
        n_print_dump (int, optional): Override the dump-file write interval (steps between successive
            ``dump`` writes), independently of ``calc_kwargs["n_print"]``. Defaults to ``None``, which
            falls back to ``calc_kwargs.get("n_print", 1)`` (the pre-existing behavior).
        n_print_thermo (int, optional): Override the thermodynamic print interval (steps between
            successive ``thermo`` output lines), independently of ``calc_kwargs["n_print"]``. Defaults
            to ``None``, which leaves ``calc_kwargs["n_print"]`` untouched (the pre-existing behavior).
            Has no effect in ``"static"`` mode, since that mode only ever performs a single step.
        executable_version (str): LAMMPS version to for the execution
        executable_path (str): path to the LAMMPS executable
        input_control_file (str|list|dict): Option to modify the LAMMPS input file directly

    Returns:
        str, dict, bool: Tuple consisting of the shell output (str), the parsed output (dict) and a boolean flag if
                         the execution raised an accepted error.
    """
    if lmp_command is None:
        lmp_command = (
            os.getenv("ASE_LAMMPSRUN_COMMAND", "mpiexec -n 1 --oversubscribe lmp_mpi")
            + " -in lmp.in"
        )

    pathlib.Path(working_directory).mkdir(exist_ok=True, parents=True)
    lmp_str_lst, structure, species, atom_type = _prepare_calculation(
        structure=structure,
        potential=potential,
        calc_mode=calc_mode,
        calc_kwargs=calc_kwargs,
        calc_dataclass=calc_dataclass,
        units=units,
        resource_path=resource_path,
        input_control_file=input_control_file,
        write_restart_file=write_restart_file,
        read_restart_file=read_restart_file,
        restart_file=restart_file,
        dump_final_structure=dump_final_structure,
        n_print_dump=n_print_dump,
        n_print_thermo=n_print_thermo,
    )
    if read_restart_file:
        shutil.copyfile(
            os.path.abspath(restart_file),
            os.path.join(working_directory, os.path.basename(restart_file)),
        )
    with pathlib.Path(os.path.join(working_directory, "lmp.in")).open("w") as f:
        f.writelines([line + "\n" for line in lmp_str_lst])

    write_lammps_datafile(
        structure=structure,
        potential_elements=species,
        bond_dict=None,
        units=units,
        file_name="lammps.data",
        working_directory=working_directory,
        atom_type=atom_type,
        force_skewed=force_skewed,
    )

    shell = subprocess.check_output(
        lmp_command,
        cwd=working_directory,
        shell=True,
        universal_newlines=True,
        env=os.environ.copy(),
    )
    output = parse_lammps_output(
        working_directory=working_directory,
        structure=structure,
        potential_elements=species,
        units=units,
        prism=None,
        dump_h5_file_name="dump.h5",
        dump_out_file_name="dump.out",
        log_lammps_file_name="log.lammps",
    )
    return shell, output, False


def _prepare_calculation(
    structure: Atoms,
    potential: str,
    calc_mode: str = "static",
    calc_kwargs: dict | None = None,
    calc_dataclass: CalcMDInput | CalcMinimizeInput | None = None,
    units: str = "metal",
    resource_path: str | None = None,
    input_control_file: dict | None = None,
    write_restart_file: bool = False,
    read_restart_file: bool = False,
    restart_file: str = "restart.out",
    dump_final_structure: bool = False,
    n_print_dump: int | None = None,
    n_print_thermo: int | None = None,
    dump_path: str = "dump.out",
):
    """Build the command sequence and resolve the structure for either backend."""
    if isinstance(potential, LammpsModel) and (
        units != "metal"
        or (
            input_control_file is not None
            and input_control_file.get("units", "metal").strip() != "metal"
        )
    ):
        raise NotImplementedError("LammpsModel requires metal units")

    if calc_dataclass is not None:
        if isinstance(calc_dataclass, CalcMDInput):
            calc_mode = "md"
            calc_kwargs = asdict(calc_dataclass)

        elif isinstance(calc_dataclass, CalcMinimizeInput):
            calc_mode = "minimize"
            calc_kwargs = asdict(calc_dataclass)
        else:
            raise TypeError(
                "calc_dataclass must be an instance of either CalcMDInput or CalcMinimizeInput"
            )
    if calc_kwargs is None:
        calc_kwargs = {}
    else:
        calc_kwargs = calc_kwargs.copy()

    dump_interval = (
        n_print_dump if n_print_dump is not None else calc_kwargs.get("n_print", 1)
    )
    if n_print_thermo is not None:
        calc_kwargs["n_print"] = n_print_thermo

    potential_lst, potential_replace, species = _get_potential(
        potential=potential, resource_path=resource_path
    )

    lmp_str_lst = []
    atom_type = "atomic"
    for line in lammps_file_initialization(
        structure=structure,
        units=units,
        read_restart_file=read_restart_file,
        restart_file=restart_file,
    ):
        if line.strip().startswith("units") and "units" in potential_replace:
            lmp_str_lst.append(potential_replace["units"])
        elif (
            line.strip().startswith("atom_style") and "atom_style" in potential_replace
        ):
            lmp_str_lst.append(potential_replace["atom_style"])
            atom_type = potential_replace["atom_style"].split()[-1]
        elif line.strip().startswith("dimension") and "dimension" in potential_replace:
            lmp_str_lst.append(potential_replace["dimension"])
        else:
            lmp_str_lst.append(line)

    dump_fields = "id type xsu ysu zsu fx fy fz vx vy vz"
    dump_format = '"%d %d %20.15g %20.15g %20.15g %20.15g %20.15g %20.15g %20.15g %20.15g %20.15g"'

    lmp_str_lst += potential_lst
    lmp_str_lst += [f"variable dumptime equal {dump_interval} "]
    lmp_str_lst += [
        f"dump 1 all custom ${{dumptime}} {dump_path} " + dump_fields,
        "dump_modify 1 sort id format line " + dump_format,
    ]

    if calc_mode == "static":
        if dump_final_structure:
            raise ValueError(
                "dump_final_structure is only applicable for molecular dynamics (md) calculations."
            )
        lmp_str_constraint_lst = [
            k + " " + v
            for k, v in set_selective_dynamics(
                structure=structure, calc_md=False
            ).items()
        ]
        lmp_str_tmp_lst = calc_static()
        lmp_str_lst = _modify_input_dict(
            input_control_file=input_control_file,
            lmp_str_lst=lmp_str_lst + lmp_str_tmp_lst[:-1] + lmp_str_constraint_lst,
        )
        lmp_str_lst.append(lmp_str_tmp_lst[-1])
    elif calc_mode == "md":
        lmp_str_constraint_lst = [
            k + " " + v
            for k, v in set_selective_dynamics(
                structure=structure, calc_md=True
            ).items()
        ]
        if "n_ionic_steps" in calc_kwargs:
            n_ionic_steps = int(calc_kwargs.pop("n_ionic_steps"))
        else:
            n_ionic_steps = 1
        if read_restart_file:
            calc_kwargs["initial_temperature"] = 0.0
        calc_kwargs["units"] = units
        lmp_str_lst += calc_md(**calc_kwargs)
        lmp_str_lst = _modify_input_dict(
            input_control_file=input_control_file,
            lmp_str_lst=lmp_str_lst + lmp_str_constraint_lst,
        )
        if read_restart_file:
            lmp_str_lst += ["reset_timestep 0"]
        lmp_str_lst += [f"run {n_ionic_steps} "]
        last_step_is_regular_dump = n_ionic_steps % dump_interval == 0
        if dump_final_structure and not last_step_is_regular_dump:
            lmp_str_lst += [
                f"write_dump all custom {dump_path} "
                + dump_fields
                + " modify sort id format line "
                + dump_format
                + " append yes"
            ]
    elif calc_mode == "minimize":
        if dump_final_structure:
            raise ValueError(
                "dump_final_structure is only applicable for molecular dynamics (md) calculations."
            )
        calc_kwargs["units"] = units
        lmp_str_constraint_lst = [
            k + " " + v
            for k, v in set_selective_dynamics(
                structure=structure, calc_md=False
            ).items()
        ]
        lmp_str_tmp_lst, structure = calc_minimize(structure=structure, **calc_kwargs)
        lmp_str_lst = _modify_input_dict(
            input_control_file=input_control_file,
            lmp_str_lst=lmp_str_lst + lmp_str_tmp_lst[:-1] + lmp_str_constraint_lst,
        )
        lmp_str_lst.append(lmp_str_tmp_lst[-1])
    else:
        raise ValueError(
            f"calc_mode must be one of: static, md or minimize, not {calc_mode}"
        )
    if write_restart_file:
        lmp_str_lst.append(f"write_restart {os.path.basename(restart_file)}")

    return lmp_str_lst, structure, species, atom_type


def lammps_file_initialization(
    structure, dimension=3, units="metal", read_restart_file=False, restart_file=None
):
    """
    Generate the LAMMPS input script preamble (units, boundary, atom_style, read_data).

    Produces the first lines of a LAMMPS input script that set up the
    simulation box.  When restarting from a binary restart file the
    ``read_restart`` command is used instead of ``read_data``.  Boundary
    conditions are derived from the ASE ``pbc`` attribute of ``structure``
    (``p`` = periodic, ``f`` = fixed).

    Args:
        structure (ase.atoms.Atoms): Structure whose periodic boundary
            conditions determine the ``boundary`` command.
        dimension (int): Spatial dimensionality (default: ``3``).
        units (str): LAMMPS unit system (default: ``"metal"``).
        read_restart_file (bool): If ``True``, emit ``read_restart`` instead
            of ``read_data`` (default: ``False``).
        restart_file (str, optional): Filename of the restart file; required
            when ``read_restart_file=True``.

    Returns:
        list[str]: LAMMPS input lines for the initialisation section.
    """
    init_commands = ["units " + units]
    boundary = " ".join(["p" if coord else "f" for coord in structure.pbc])
    if read_restart_file:
        init_commands.append(f"read_restart {os.path.basename(restart_file)}")
    else:
        init_commands += [
            "dimension " + str(dimension),
            "boundary " + boundary + "",
            "atom_style atomic",
            "read_data lammps.data",
        ]
    return init_commands


def _modify_input_dict(
    input_control_file: dict | None = None,
    lmp_str_lst: list[str] | None = None,
):
    """
    Apply user-supplied overrides to a LAMMPS input line list.

    Iterates over ``lmp_str_lst`` and replaces any line whose first token
    matches a key in ``input_control_file`` with the corresponding value.
    Keys in ``input_control_file`` that do not match any existing line are
    appended at the end.

    Args:
        input_control_file (dict, optional): Mapping from LAMMPS command
            keyword (e.g. ``"timestep"``) to the replacement value string
            (e.g. ``"0.5"``).  ``None`` (default) leaves the list unchanged.
        lmp_str_lst (list[str]): Current list of LAMMPS input lines.

    Returns:
        list[str]: Modified (or unchanged) list of LAMMPS input lines.
    """
    if lmp_str_lst is None:
        lmp_str_lst = []
    if input_control_file is not None:
        lmp_tmp_lst, keys_used = [], []
        for line in lmp_str_lst:
            ls = line.split()
            if len(ls) >= 1:  # Remove empty lines
                key = ls[0]
                if key in input_control_file:
                    lmp_tmp_lst.append(key + " " + input_control_file[key])
                    keys_used.append(key)
                else:
                    lmp_tmp_lst.append(line)
        for k, v in input_control_file.items():
            if k not in keys_used:
                lmp_tmp_lst.append(k + " " + v)

        return lmp_tmp_lst
    return lmp_str_lst


def _get_potential(potential, resource_path: str | None = None):
    """
    Resolve a potential specification to LAMMPS input lines and species list.

    Accepts a potential name string, a :class:`pandas.DataFrame`, or a
    :class:`pandas.Series` and separates the ``"Config"`` lines into those
    that override initialisation settings (``units``, ``atom_style``,
    ``dimension``) and those that are actual force-field commands
    (``pair_style``, ``pair_coeff``, …).

    Args:
        potential (str or pandas.DataFrame or pandas.Series): Potential
            specification.  A string is looked up by name using
            :func:`~lammpsparser.potential.get_potential_by_name`.
        resource_path (str, optional): Path to the ``iprpy`` resource directory
            passed to :func:`~lammpsparser.potential.get_potential_by_name`.

    Returns:
        tuple:
            - list[str]: Force-field LAMMPS input lines.
            - dict: Overrides for ``"units"``, ``"atom_style"``, and/or
              ``"dimension"`` (keys present only when the potential redefines
              them).
            - list[str]: Ordered chemical species as declared in the potential.
    """
    if isinstance(potential, str):
        potential_dataframe = get_potential_by_name(
            potential_name=potential, resource_path=resource_path
        )
    elif isinstance(potential, pandas.DataFrame):
        potential_dataframe = potential.iloc[0]
    elif isinstance(potential, pandas.Series):
        potential_dataframe = potential
    elif isinstance(potential, LammpsModel):
        potential_dataframe = pandas.Series(
            {"Species": potential.species, "Config": potential.commands}
        )
    else:
        raise TypeError()

    potential_replace = {}
    potential_lst = []
    for line in potential_dataframe["Config"]:
        if line.startswith("units"):
            potential_replace["units"] = line
        elif line.startswith("atom_style"):
            potential_replace["atom_style"] = line
        elif line.startswith("dimension"):
            potential_replace["dimension"] = line
        else:
            potential_lst.append(line)

    return potential_lst, potential_replace, potential_dataframe["Species"]
