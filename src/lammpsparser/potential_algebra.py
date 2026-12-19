"""Composable LAMMPS potential definitions in metal units.

The expression API combines pair and many-body potentials, validates that all
interactions in an atomic structure are covered, and compiles the result to
``pair_style`` and ``pair_coeff`` commands.

Use ``Potentials`` to discover the available potential types, for example
``Potentials.LennardJones(epsilon=0.1, sigma=2.5, cutoff=10)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations_with_replacement
from pathlib import Path, PurePath
from types import NotImplementedType
from typing import ClassVar, Literal

from ase.atoms import Atoms
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    model_validator,
)


class ValidationError(ValueError):
    """Raised when a potential expression cannot be compiled safely."""


def pair(a: str, b: str) -> tuple[str, str]:
    """Return a normalized, order-independent pair of species."""
    first, second = sorted((a, b))
    return first, second


def token(value: object) -> str:
    """Convert a value to a valid, quoted LAMMPS command token.

    Args:
        value: Scalar value to format as a LAMMPS token.

    Returns:
        The value represented as an unquoted or double-quoted LAMMPS token.

    Raises:
        ValidationError: If the value contains characters unsupported in an
            unquoted or double-quoted token.
    """
    s = value.as_posix() if isinstance(value, PurePath) else str(value)
    if not s or any(c in s for c in "\n\r\"'#$&\\"):
        raise ValidationError(f"Unsupported LAMMPS token: {s!r}")
    return f'"{s}"' if any(c.isspace() for c in s) else s


class Expression:
    """Base class for composable potential expressions."""

    def __or__(self, other: object) -> Expression | NotImplementedType:
        """Combine two expressions without allowing overlapping assignments."""
        if not isinstance(other, Expression):
            return NotImplemented
        return Binary(self, other, "|")

    def __add__(self, other: object) -> Expression | NotImplementedType:
        """Overlay two potential expressions."""
        if not isinstance(other, Expression):
            return NotImplemented
        return Binary(self, other, "+")

    def __mul__(self, factor: object) -> Expression | NotImplementedType:
        """Scale a potential expression by a finite numeric weight."""
        if not isinstance(factor, (int, float)):
            return NotImplemented
        if not math.isfinite(factor):
            raise ValidationError("Nonfinite weight")
        return Scale(self, float(factor))

    __rmul__ = __mul__

    def validate(self, atoms: Atoms, *, check_files: bool = True) -> None:
        """Validate the expression against an atomic structure.

        Args:
            atoms: Atomic structure containing the chemical symbols to resolve.
            check_files: Whether to require paths of file-based potentials to
                exist.
        """
        self.to_lammps(atoms, check_files=check_files)

    def to_lammps(self, atoms: Atoms, *, check_files: bool = True) -> LammpsModel:
        """Compile the expression into a LAMMPS model.

        Args:
            atoms: Atomic structure containing the chemical symbols to resolve.
            check_files: Whether to require paths of file-based potentials to
                exist.

        Returns:
            Compiled LAMMPS pair style, coefficients, and data-writer model.
        """
        return compile_expression(self, atoms, check_files=check_files)


@dataclass(frozen=True)
class Binary(Expression):
    """Binary operation combining two potential expressions."""

    left: Expression
    right: Expression
    op: str


@dataclass(frozen=True)
class Scale(Expression):
    """Potential expression scaled by a numeric weight."""

    child: Expression
    factor: float


@dataclass(frozen=True)
class Assignment(Expression):
    """Potential assigned to a pair or a multi-species subsystem."""

    potential: Potential
    species: tuple[str, ...]
    subsystem: bool


class Potential(Expression, BaseModel):
    """Base Pydantic model for a composable LAMMPS potential definition.

    Subclasses define a LAMMPS pair style, settings, pair coefficients, and,
    for many-body potentials, element mapping.  Use
    :meth:`PairwisePotential.on_pair` or :meth:`on_species` to restrict the
    interactions before calling :meth:`Expression.to_lammps`.  An unassigned
    potential applies to all species in the structure.

    The assignment operators are:

    ``|``
        Combine disjoint assignments; compilation raises
        :class:`ValidationError` if two terms cover the same interaction.

    ``+``
        Overlay assignments deliberately, for example to mix scaled or
        hybrid many-body and pairwise models.

    Examples:
        >>> lj = LennardJones(epsilon=0.1, sigma=2.5, cutoff=10)
        >>> lj.on_pair("Ni", "Ar").potential is lj
        True
        >>> atoms = Atoms("NiAr", positions=[[0, 0, 0], [2.5, 0, 0]])
        >>> lj.on_species("Ni", "Ar").to_lammps(atoms).pair_style
        'pair_style lj/cut 10.0'
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    style: ClassVar[str]
    many_body: ClassVar[bool] = False

    def on_species(self, *species: str) -> Assignment:
        """Assign this potential to a unique chemical subsystem.

        Args:
            *species: Chemical symbols belonging to the subsystem.  At least
                one symbol is required, and symbols must be unique.

        Returns:
            An :class:`Assignment` that covers all pair combinations among
            the supplied symbols.  This also works for pairwise potentials.

        Raises:
            ValidationError: If no symbols are supplied or duplicate symbols
                are present.

        Example:
            >>> eam = EAMAlloy(file="NiAl.eam.alloy")
            >>> eam.on_species("Ni", "Al").species
            ('Ni', 'Al')
        """
        if not species or len(set(species)) != len(species):
            raise ValidationError("Species must be nonempty and unique")
        return Assignment(self, species, True)

    def settings(self) -> tuple[object, ...]:
        """Return arguments for the LAMMPS ``pair_style`` command."""
        raise NotImplementedError


class PairwisePotential(Potential):
    """Base class for potentials that can be assigned to individual pairs."""

    def on_pair(self, a: str, b: str) -> Assignment:
        """Assign this pairwise potential to exactly one species pair.

        Args:
            a: Chemical symbol for the first species.
            b: Chemical symbol for the second species.

        Returns:
            A pairwise :class:`Assignment` containing ``(a, b)``. The
            compiler treats the pair as unordered.

        Example:
            >>> lj = LennardJones(epsilon=0.1, sigma=2.5, cutoff=10)
            >>> lj.on_pair("Ar", "Ni").species
            ('Ar', 'Ni')
        """
        return Assignment(self, (a, b), False)

    def coefficients(self, a: str, b: str) -> tuple[object, ...]:
        """Return coefficients for a pair of species."""
        raise NotImplementedError


class ManyBodyPotential(Potential):
    """Base class for potentials assigned to entire species subsystems."""

    many_body: ClassVar[bool] = True


class LennardJones(PairwisePotential):
    """A Lennard-Jones 12-6 pair potential using LAMMPS ``lj/cut``.

    Parameters:
        epsilon: Pair well depth in metal-energy units; must be non-negative.
        sigma: Zero-crossing distance in metal-distance units; strictly positive.
        cutoff: Pair cutoff in metal-distance units; strictly positive.

    ``LennardJones`` is pairwise: assign it with :meth:`on_pair` and combine
    assignments with ``|`` (reject overlaps) or ``+`` (allow an overlay).
    Its epsilon and sigma are identical for every pair to which it is assigned.
    Pairwise use is also why this potential has no ``mapping`` method: the
    compiler emits a coefficient for each unordered pair type instead.

    Examples:
        >>> lj = LennardJones(epsilon=0.1, sigma=2.5, cutoff=10.0)
        >>> lj.coefficients("Ni", "Ar")
        (0.1, 2.5)

        Assign all interactions in a two-species structure and compile them::

            from ase import Atoms
            atoms = Atoms("NiAr", positions=[[0, 0, 0], [2.5, 0, 0]])
            expression = (
                lj.on_pair("Ni", "Ni")
                | lj.on_pair("Ni", "Ar")
                | lj.on_pair("Ar", "Ar")
            )
            model = expression.to_lammps(atoms)
            print(model.pair_style)
            print(model.pair_coeff)

        The pair name order is normalized.  To cover all six pair types of a
        three-species structure, use one ``on_pair`` assignment per type and
        join them with ``|``.
    """

    style = "lj/cut"
    epsilon: float = Field(ge=0)
    sigma: PositiveFloat
    cutoff: PositiveFloat

    def on_pair(self, a: str, b: str) -> Assignment:
        """Assign this potential to exactly one pair of chemical species.

        Args:
            a: Chemical symbol for the first species, such as ``"Ni"``.
            b: Chemical symbol for the second species, such as ``"Ar"``.

        Returns:
            An :class:`Assignment` containing the two symbols and a pairwise
            subsystem flag.  Its order is normalized by the compiler.

        Example:
            >>> lj = LennardJones(epsilon=0.1, sigma=2.5, cutoff=10)
            >>> lj.on_pair("Ni", "Ar").species
            ('Ni', 'Ar')
        """
        return super().on_pair(a, b)

    def to_lammps(self, atoms: Atoms, *, check_files: bool = True) -> LammpsModel:
        """Compile an assigned Lennard-Jones expression for ``atoms``.

        Args:
            atoms: ASE structure whose chemical symbols determine required
                pair interactions.
            check_files: Accepted for the common potential API.  It has no
                effect because Lennard-Jones is parameter-based, not file-based.

        Returns:
            A :class:`LammpsModel` containing ``pair_style lj/cut``, pair
            coefficients, and a copy of the input structure.

        Raises:
            ValidationError: If the structure is empty, a required pair is
                missing, or assignments overlap when joined with ``|``.

        Example:
            >>> atoms = Atoms("NiAr", positions=[[0, 0, 0], [2.5, 0, 0]])
            >>> lj = LennardJones(epsilon=0.1, sigma=2.5, cutoff=10)
            >>> lj.on_species("Ni", "Ar").to_lammps(atoms).pair_style
            'pair_style lj/cut 10.0'
        """
        return super().to_lammps(atoms, check_files=check_files)

    def settings(self) -> tuple[float, ...]:
        """Return the LAMMPS ``lj/cut`` settings tuple."""
        return (self.cutoff,)

    def coefficients(self, a: str, b: str) -> tuple[float, float]:
        """Return epsilon and sigma for a pair of species.

        Args:
            a: First chemical symbol (used only for API consistency).
            b: Second chemical symbol (used only for API consistency).

        Returns:
            ``(epsilon, sigma)``; both values come from this potential instance.

        Example:
            >>> lj = LennardJones(epsilon=0.5, sigma=2.2, cutoff=8)
            >>> lj.coefficients("Fe", "Ni")
            (0.5, 2.2)
        """
        return (self.epsilon, self.sigma)


class EAMAlloy(ManyBodyPotential):
    """An embedded-atom (many-body) potential using ``eam/alloy``.

    Parameters:
        file: Path to an EAM/alloy potential file.  Compilation resolves the
            path to an absolute path and checks that it exists by default.
        elements: Optional tuple of element symbols declared to be supported
            by this file.  If supplied, every selected species is checked
            against this tuple before compilation.

    Use :meth:`on_species` to select a subsystem; EAM/alloy needs a mapping
    of structural species to elements in the potential file.  The mapping can
    include ``"NULL"`` for species outside the selected subsystem.

    Examples:
        >>> eam = EAMAlloy(file="NiAl.eam.alloy", elements=("Ni", "Al"))
        >>> eam.on_species("Ni", "Al").subsystem
        True

        In a hybrid expression, use it together with pair potentials::

            lj = LennardJones(epsilon=0.1, sigma=2.5, cutoff=10)
            expression = (
                eam.on_species("Ni", "Al")
                | lj.on_pair("Ni", "Ar")
                | lj.on_pair("Al", "Ar")
                | lj.on_pair("Ar", "Ar")
            )
    """

    style = "eam/alloy"
    file: Path
    elements: tuple[str, ...] | None = None

    def on_species(self, *species: str) -> Assignment:
        """Assign the EAM potential to a selected chemical subsystem.

        Args:
            *species: Two or more element symbols normally stored in the EAM
                file, such as ``("Ni", "Al")``.  A one-element tuple is also
                valid and creates a mapping for that element.

        Returns:
            A many-body :class:`Assignment` whose selected species are passed
            to :meth:`mapping` during compilation.

        Raises:
            ValidationError: If no species are supplied or a species name is
                repeated.

        Example:
            >>> eam = EAMAlloy(file="NiAl.eam.alloy")
            >>> eam.on_species("Ni", "Al").species
            ('Ni', 'Al')
        """
        return super().on_species(*species)

    def to_lammps(self, atoms: Atoms, *, check_files: bool = True) -> LammpsModel:
        """Compile this EAM/alloy potential against an ASE structure.

        Args:
            atoms: ASE structure whose chemical symbols determine the mapping
                order and the selected species in ``on_species``.
            check_files: If true, verify that :attr:`file` exists; set false
                when merely constructing or testing commands without a file.

        Returns:
            A compiled :class:`LammpsModel`.  The many-body term produces one
            ``pair_coeff * *`` line with the resolved file and element mapping.

        Example:
            >>> atoms = Atoms("NiAl", positions=[[0, 0, 0], [2.5, 0, 0]])
            >>> eam = EAMAlloy(file="NiAl.eam.alloy")
            >>> model = eam.on_species("Ni", "Al").to_lammps(atoms, check_files=False)
            >>> model.pair_style
            'pair_style eam/alloy'
        """
        return super().to_lammps(atoms, check_files=check_files)

    def settings(self) -> tuple[object, ...]:
        return ()

    def mapping(
        self, species: tuple[str, ...], selected: tuple[str, ...]
    ) -> tuple[object, ...]:
        """Build the EAM/alloy ``pair_coeff * *`` element mapping."""
        return (self.file.resolve(), *(s if s in selected else "NULL" for s in species))


class ZBL(PairwisePotential):
    """A Ziegler-Biersack-Littmark potential using LAMMPS ``zbl``.

    Parameters:
        inner: Start of the ZBL inner cutoff interval.  Must be non-negative
            and strictly lower than ``outer``.
        outer: End of the ZBL cutoff interval.  Must be strictly positive and
            strictly greater than ``inner``.

    ZBL derives its pair coefficients from ASE atomic numbers.  Like
    Lennard-Jones, it is pairwise and should be assigned with :meth:`on_pair`.
    The cutoff settings are shared by every ZBL coefficient in the expression.

    Example:
        >>> zbl = ZBL(inner=0.5, outer=1.0)
        >>> zbl.coefficients("Ni", "Ar")
        (28, 18)
    """

    style = "zbl"
    inner: float = Field(ge=0)
    outer: PositiveFloat

    def on_pair(self, a: str, b: str) -> Assignment:
        """Assign ZBL to one pair of chemical species.

        Args:
            a: Chemical symbol for the first species.
            b: Chemical symbol for the second species.

        Returns:
            A pairwise :class:`Assignment`.  The symbols are validated against
            the structure later, during compilation.

        Example:
            >>> ZBL(inner=0.5, outer=1.0).on_pair("Fe", "H").species
            ('Fe', 'H')
        """
        return super().on_pair(a, b)

    def to_lammps(self, atoms: Atoms, *, check_files: bool = True) -> LammpsModel:
        """Compile ZBL assignments for an ASE atomic structure.

        Args:
            atoms: Structure used to discover species and missing pair
                interactions.
            check_files: Accepted for API consistency; ZBL has no potential
                file, so this argument has no effect.

        Returns:
            A :class:`LammpsModel` containing ``pair_style zbl``, inner/outer
            cutoffs, and atomic-number coefficients for each covered pair.

        Example:
            >>> atoms = Atoms("FeH", positions=[[0, 0, 0], [1.0, 0, 0]])
            >>> zbl = ZBL(inner=0.5, outer=1.0)
            >>> zbl.on_species("Fe", "H").to_lammps(atoms).pair_style
            'pair_style zbl 0.5 1.0'
        """
        return super().to_lammps(atoms, check_files=check_files)

    @model_validator(mode="after")
    def check_cutoffs(self) -> ZBL:
        """Validate the ZBL cutoff interval."""
        if self.inner >= self.outer:
            raise ValueError("inner must be less than outer")
        return self

    def settings(self) -> tuple[float, float]:
        """Return the ZBL inner and outer cutoff settings."""
        return (self.inner, self.outer)

    def coefficients(self, a: str, b: str) -> tuple[int, int]:
        """Return ASE atomic numbers for a pair of chemical symbols.

        Args:
            a: First chemical symbol.
            b: Second chemical symbol.

        Returns:
            A pair of integer atomic numbers, as required by ``pair_coeff``.

        Raises:
            KeyError: If a symbol has no ASE atomic-number entry.

        Example:
            >>> zbl = ZBL(inner=0.5, outer=1.0)
            >>> zbl.coefficients("Ni", "Ar")
            (28, 18)
        """
        from ase.data import atomic_numbers

        return (atomic_numbers[a], atomic_numbers[b])


class PACE(ManyBodyPotential):
    """An Atomic Cluster Expansion potential using LAMMPS ``pace``.

    Parameters:
        file: Path to the PACE potential file.
        elements: Optional tuple of chemical symbols supported by the file.
        extrapolation: Enable ``pace/extrapolation`` and require ``asi``.
        asi: ASI extrapolation file used only with ``extrapolation=True``.
        algorithm: Select ``"product"`` or ``"recursive"`` basis evaluation.
        product: Legacy shorthand for the ``product`` PACE algorithm.
        recursive: Legacy shorthand for the ``recursive`` PACE algorithm.
        chunksize: Optional positive PACE/Kokkos chunk size.
        neigh: Optional neighbor-setting mode: ``"auto"``, ``"shared"``, or
            ``"global"``.

    PACE is many-body; use :meth:`on_species` to select a subsystem.  One PACE
    assignment maps the selected structural elements to a ``pair_coeff * *``
    line.  Unselected structural species are represented by ``"NULL"``.

    Examples:
        >>> pace = PACE(file="NiAl.yaml", product=True)
        >>> pace.on_species("Ni", "Al").species
        ('Ni', 'Al')

        Extrapolation requires both a PACE file and an ASI file::

            pace = PACE(
                file="NiAl.yaml",
                extrapolation=True,
                asi="NiAl.asi",
                chunksize=64,
                neigh="auto",
            )
            model = pace.on_species("Ni", "Al").to_lammps(
                atoms,
                check_files=False,
            )
    """

    style = "pace"
    file: Path
    elements: tuple[str, ...] | None = None
    extrapolation: bool = False
    asi: Path | None = None
    algorithm: Literal["product", "recursive"] | None = None
    product: bool = False
    recursive: bool = False
    chunksize: PositiveInt | None = None
    neigh: Literal["auto", "shared", "global"] | None = None

    def on_species(self, *species: str) -> Assignment:
        """Assign PACE to a selected chemical subsystem.

        Args:
            *species: Unique chemical symbols expected by the PACE potential,
                for example ``("Ni", "Al")``.

        Returns:
            A many-body :class:`Assignment` that covers all pair combinations
            inside the selected species tuple.

        Raises:
            ValidationError: If no species are supplied or names are repeated.

        Example:
            >>> pace = PACE(file="NiAl.yaml")
            >>> pace.on_species("Ni", "Al").species
            ('Ni', 'Al')
        """
        return super().on_species(*species)

    def to_lammps(self, atoms: Atoms, *, check_files: bool = True) -> LammpsModel:
        """Compile PACE assignments against an ASE atomic structure.

        Args:
            atoms: Structure whose chemical symbols determine both the mapping
                order and complete interaction coverage.
            check_files: If true, verify the PACE file and, for extrapolation,
                the ASI file.  Set false for command construction when files
                are not locally available.

        Returns:
            A :class:`LammpsModel` with ``pace`` or ``pace/extrapolation`` in
            ``pair_style`` and a single mapping ``pair_coeff * *`` command.

        Raises:
            ValidationError: If a required file is missing, extrapolation
                options are inconsistent, or selected elements are unsupported.

        Example:
            >>> atoms = Atoms("NiAl", positions=[[0, 0, 0], [2.5, 0, 0]])
            >>> pace = PACE(file="NiAl.yaml", algorithm="recursive")
            >>> pace.on_species("Ni", "Al").to_lammps(
            ...     atoms,
            ...     check_files=False,
            ... ).pair_style
            'pair_style pace recursive'
        """
        return super().to_lammps(atoms, check_files=check_files)

    @model_validator(mode="after")
    def check_pace_options(self) -> PACE:
        """Validate mutually exclusive PACE basis and extrapolation options."""
        if self.product and self.recursive:
            raise ValueError("product and recursive are mutually exclusive")
        if self.algorithm is not None and (self.product or self.recursive):
            raise ValueError("Use either algorithm or product/recursive, not both")
        if self.extrapolation and self.asi is None:
            raise ValueError("extrapolation requires an ASI file")
        if not self.extrapolation and self.asi is not None:
            raise ValueError("ASI files require extrapolation=True")
        return self

    def settings(self) -> tuple[object, ...]:
        """Return optional PACE basis algorithm and Kokkos settings."""
        if self.extrapolation:
            result: list[object] = []
        else:
            result = []
            if self.product:
                result.append("product")
            elif self.recursive:
                result.append("recursive")
            elif self.algorithm is not None:
                result.append(self.algorithm)
        if self.chunksize is not None:
            result.extend(("chunksize", self.chunksize))
        if self.neigh is not None:
            result.extend(("neigh", self.neigh))
        return tuple(result)

    def mapping(
        self, species: tuple[str, ...], selected: tuple[str, ...]
    ) -> tuple[object, ...]:
        """Map selected structure species to entries in the PACE file."""
        result: list[object] = [self.file.resolve()]
        if self.extrapolation:
            if self.asi is None:
                raise ValidationError("extrapolation requires an ASI file")
            result.append(self.asi.resolve())
        result.extend(s if s in selected else "NULL" for s in species)
        return tuple(result)


# Common capitalization aliases for user-facing imports.
Pace = PACE
ACE = PACE


class Potentials:
    """Namespace for the available potential types."""

    LennardJones = LennardJones
    EAMAlloy = EAMAlloy
    ZBL = ZBL
    PACE = PACE


@dataclass
class Term:
    """A resolved potential term and the interactions it covers."""

    potential: Potential
    pairs: set[tuple[str, str]]
    selected: tuple[str, ...]
    weight: float = 1.0


def flatten(
    expr: Expression,
    species: tuple[str, ...],
    weight: float = 1.0,
) -> list[Term]:
    """Resolve a potential expression into weighted interaction terms.

    Args:
        expr: Potential expression to resolve.
        species: Ordered chemical symbols present in the structure.
        weight: Combined scaling weight inherited from parent expressions.

    Returns:
        Resolved potential terms.

    Raises:
        ValidationError: If assignments overlap, name unknown species, or
            select species unsupported by an EAM potential.
        TypeError: If the expression contains an unsupported node.
    """
    if isinstance(expr, Scale):
        return flatten(expr.child, species, weight * expr.factor)
    if isinstance(expr, Binary):
        a = flatten(expr.left, species, weight)
        b = flatten(expr.right, species, weight)
        overlap = set().union(*(t.pairs for t in a)) & set().union(
            *(t.pairs for t in b)
        )
        if expr.op == "|" and overlap:
            raise ValidationError(
                f"Overlapping assignments: {sorted(overlap)}; use + for overlay"
            )
        return a + b
    if isinstance(expr, Potential):
        expr = expr.on_species(*species)
    if not isinstance(expr, Assignment):
        raise TypeError(expr)
    selected = expr.species
    if set(selected) - set(species):
        raise ValidationError(f"Unknown species: {set(selected) - set(species)}")
    p = expr.potential
    if (
        isinstance(p, (EAMAlloy, PACE))
        and p.elements is not None
        and set(selected) - set(p.elements)
    ):
        raise ValidationError("Species not supported by declared elements")
    pairs = (
        {pair(a, b) for a, b in combinations_with_replacement(selected, 2)}
        if expr.subsystem
        else {pair(*selected)}
    )
    return [Term(p, pairs, selected, weight)]


@dataclass(frozen=True)
class LammpsModel:
    """Compiled LAMMPS pair commands and the associated atomic structure."""

    atoms: Atoms
    species: tuple[str, ...]
    pair_style: str
    pair_coeff: tuple[str, ...]

    @property
    def commands(self) -> tuple[str, ...]:
        """Return the complete pair-style and pair-coefficient command block."""
        return (self.pair_style, *self.pair_coeff)

    def write_data(self, path: str | Path) -> None:
        """Write the atomic structure as a LAMMPS data file.

        Args:
            path: Destination path for the LAMMPS data file.
        """
        from ase.io import write

        write(
            str(path),
            self.atoms,
            format="lammps-data",
            specorder=list(self.species),
            atom_style="atomic",
            masses=True,
            units="metal",
        )

    def write_input(
        self,
        path: str | Path,
        data_file: str | Path = "structure.data",
        *,
        run_zero: bool = True,
    ) -> None:
        """Write a minimal LAMMPS input script.

        Args:
            path: Destination path for the input script.
            data_file: LAMMPS data-file name referenced by the script.
            run_zero: Whether to append ``run 0`` after reading the structure.
        """
        boundary = " ".join("p" if x else "f" for x in self.atoms.pbc)
        Path(path).write_text(
            f"units metal\natom_style atomic\nboundary {boundary}\nread_data {token(data_file)}\n"
            + "\n".join(self.commands)
            + "\n"
            + ("run 0\n" if run_zero else "")
        )

    def runtime_validate(self) -> None:
        """Write temporary files and run the model with LAMMPS once."""
        from tempfile import TemporaryDirectory

        from lammps import lammps

        with TemporaryDirectory() as d:
            data = Path(d) / "structure.data"
            script = Path(d) / "in.lammps"
            self.write_data(data)
            self.write_input(script, data)
            with lammps(cmdargs=["-screen", "none", "-log", "none"]) as lmp:
                lmp.file(str(script))


def compile_expression(
    expr: Expression,
    atoms: Atoms,
    *,
    check_files: bool = True,
) -> LammpsModel:
    """Compile a potential expression for an atomic structure.

    Args:
        expr: Potential expression or potential assignment to compile.
        atoms: Atomic structure defining the interaction species.
        check_files: Whether to verify that file-based potential paths exist.

    Returns:
        Compiled LAMMPS pair-style commands and coefficients.

    Raises:
        ValidationError: If the structure or expression is incomplete or
            internally inconsistent.
    """
    species = tuple(sorted(set(atoms.get_chemical_symbols())))
    if not species:
        raise ValidationError("Empty structure")
    if "species" in getattr(atoms, "arrays", {}) and list(
        atoms.arrays["species"]
    ) != list(atoms.get_chemical_symbols()):
        raise ValidationError(
            "Custom species require a custom data writer; not supported yet"
        )
    terms = flatten(expr, species)
    if any(not math.isfinite(t.weight) for t in terms):
        raise ValidationError("Nonfinite combined weight")
    required = {pair(a, b) for a, b in combinations_with_replacement(species, 2)}
    covered = set().union(*(t.pairs for t in terms))
    if required - covered:
        raise ValidationError(f"Missing interactions: {sorted(required - covered)}")
    # Merge pairwise terms only when settings and weight match and assignments are disjoint.
    # Distinct coefficient values are retained per pair.
    groups: list[list[Term]] = []
    for t in terms:
        p = t.potential
        if isinstance(p, EAMAlloy) and check_files and not p.file.is_file():
            raise ValidationError(f"Missing potential file: {p.file}")
        if isinstance(p, PACE) and check_files:
            if not p.file.is_file():
                raise ValidationError(f"Missing potential file: {p.file}")
            if p.extrapolation and p.asi is not None and not p.asi.is_file():
                raise ValidationError(f"Missing potential file: {p.asi}")
        for g in groups:
            first = g[0]
            if (
                not p.many_body
                and not first.potential.many_body
                and (p.style, p.settings(), t.weight)
                == (first.potential.style, first.potential.settings(), first.weight)
                and not any(t.pairs & x.pairs for x in g)
            ):
                g.append(t)
                break
        else:
            groups.append([t])
    scaled = any(t.weight != 1 for t in terms)
    overlay = sum(len(t.pairs) for t in terms) > len(covered)
    if scaled:
        mode = "hybrid/scaled"
    elif overlay:
        mode = "hybrid/overlay"
    elif len(groups) > 1:
        mode = "hybrid"
    else:
        mode = None
    if mode and len(groups) == 1:
        raise ValidationError(
            "Single scaled substyle is not supported by this compiler"
        )

    def effective_style(p: Potential) -> str:
        if isinstance(p, PACE) and p.extrapolation:
            return "pace/extrapolation"
        return p.style

    settings = ["pair_style"] + ([mode] if mode else [])
    coeff = []
    styles = [effective_style(g[0].potential) for g in groups]
    for i, g in enumerate(groups):
        t = g[0]
        p = t.potential
        style = effective_style(p)
        if scaled:
            settings.append(token(t.weight))
        settings.extend(map(token, (style, *p.settings())))
        prefix = [style] if mode else []
        if mode and styles.count(style) > 1:
            prefix.append(str(styles[: i + 1].count(style)))
        if p.many_body:
            coeff.append(
                " ".join(
                    map(
                        token,
                        (
                            "pair_coeff",
                            "*",
                            "*",
                            *prefix,
                            *p.mapping(species, t.selected),
                        ),
                    )
                )
            )
        else:
            for term in g:
                for a, b in sorted(term.pairs):
                    coeff.append(
                        " ".join(
                            map(
                                token,
                                (
                                    "pair_coeff",
                                    species.index(a) + 1,
                                    species.index(b) + 1,
                                    *prefix,
                                    *term.potential.coefficients(a, b),
                                ),
                            )
                        )
                    )
    return LammpsModel(atoms.copy(), species, " ".join(settings), tuple(coeff))
