"""Composable LAMMPS potential definitions (metal units)."""

from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations_with_replacement
from pathlib import Path
from typing import ClassVar
import math
from pydantic import BaseModel, ConfigDict, PositiveFloat, Field, model_validator


class ValidationError(ValueError):
    pass


def pair(a, b):
    return tuple(sorted((a, b)))


def token(value):
    s = str(value)
    if not s or any(c in s for c in "\n\r\"'#$&\\"):
        raise ValidationError(f"Unsupported LAMMPS token: {s!r}")
    return f'"{s}"' if any(c.isspace() for c in s) else s


class Expression:
    def __or__(self, other):
        if not isinstance(other, Expression):
            return NotImplemented
        return Binary(self, other, "|")

    def __add__(self, other):
        if not isinstance(other, Expression):
            return NotImplemented
        return Binary(self, other, "+")

    def __mul__(self, factor):
        if not isinstance(factor, (int, float)):
            return NotImplemented
        if not math.isfinite(factor):
            raise ValidationError("Nonfinite weight")
        return Scale(self, float(factor))

    __rmul__ = __mul__

    def validate(self, atoms, *, check_files=True):
        self.to_lammps(atoms, check_files=check_files)

    def to_lammps(self, atoms, *, check_files=True):
        return compile_expression(self, atoms, check_files=check_files)


@dataclass(frozen=True)
class Binary(Expression):
    left: Expression
    right: Expression
    op: str


@dataclass(frozen=True)
class Scale(Expression):
    child: Expression
    factor: float


@dataclass(frozen=True)
class Assignment(Expression):
    potential: Potential
    species: tuple[str, ...]
    subsystem: bool


class Potential(BaseModel, Expression):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    style: ClassVar[str]
    many_body: ClassVar[bool] = False

    def on_pair(self, a: str, b: str):
        if self.many_body:
            raise ValidationError("Many-body potentials require on_species()")
        return Assignment(self, (a, b), False)

    def on_species(self, *species: str):
        if not species or len(set(species)) != len(species):
            raise ValidationError("Species must be nonempty and unique")
        return Assignment(self, species, True)

    def settings(self):
        raise NotImplementedError

    def coefficients(self, a, b):
        raise NotImplementedError


class LennardJones(Potential):
    style = "lj/cut"
    epsilon: float = Field(ge=0)
    sigma: PositiveFloat
    cutoff: PositiveFloat

    def settings(self):
        return (self.cutoff,)

    def coefficients(self, a, b):
        return (self.epsilon, self.sigma)


class EAMAlloy(Potential):
    style = "eam/alloy"
    many_body = True
    file: Path
    elements: tuple[str, ...] | None = None

    def settings(self):
        return ()

    def mapping(self, species, selected):
        return (self.file.resolve(), *(s if s in selected else "NULL" for s in species))


class ZBL(Potential):
    style = "zbl"
    inner: float = Field(ge=0)
    outer: PositiveFloat

    @model_validator(mode="after")
    def check_cutoffs(self):
        if self.inner >= self.outer:
            raise ValueError("inner must be less than outer")
        return self

    def settings(self):
        return (self.inner, self.outer)

    def coefficients(self, a, b):
        from ase.data import atomic_numbers

        return (atomic_numbers[a], atomic_numbers[b])


@dataclass
class Term:
    potential: Potential
    pairs: set[tuple[str, str]]
    selected: tuple[str, ...]
    weight: float = 1.0


def flatten(expr, species, weight=1.0):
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
        raise ValidationError(f"Unknown species: {set(selected)-set(species)}")
    p = expr.potential
    if (
        isinstance(p, EAMAlloy)
        and p.elements is not None
        and set(selected) - set(p.elements)
    ):
        raise ValidationError("EAM species not supported by declared elements")
    pairs = (
        {pair(a, b) for a, b in combinations_with_replacement(selected, 2)}
        if expr.subsystem
        else {pair(*selected)}
    )
    return [Term(p, pairs, selected, weight)]


@dataclass(frozen=True)
class LammpsModel:
    atoms: object
    species: tuple[str, ...]
    pair_style: str
    pair_coeff: tuple[str, ...]

    @property
    def commands(self):
        return "\n".join((self.pair_style, *self.pair_coeff)) + "\n"

    def write_data(self, path):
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

    def write_input(self, path, data_file="structure.data", *, run_zero=True):
        boundary = " ".join("p" if x else "f" for x in self.atoms.pbc)
        Path(path).write_text(
            f"units metal\natom_style atomic\nboundary {boundary}\nread_data {token(data_file)}\n"
            + self.commands
            + ("run 0\n" if run_zero else "")
        )

    def runtime_validate(self):
        from tempfile import TemporaryDirectory
        from lammps import lammps

        with TemporaryDirectory() as d:
            data = Path(d) / "structure.data"
            script = Path(d) / "in.lammps"
            self.write_data(data)
            self.write_input(script, data)
            with lammps(cmdargs=["-screen", "none", "-log", "none"]) as lmp:
                lmp.file(str(script))


def compile_expression(expr, atoms, *, check_files=True):
    species = tuple(sorted(set(atoms.get_chemical_symbols())))
    if not species:
        raise ValidationError("Empty structure")
    if "species" in getattr(atoms, "arrays", {}):
        if list(atoms.arrays["species"]) != list(atoms.get_chemical_symbols()):
            raise ValidationError(
                "Custom species require a custom data writer; not supported yet"
            )
    terms = flatten(expr, species)
    if any(not math.isfinite(t.weight) for t in terms):
        raise ValidationError("Nonfinite combined weight")
    required = {pair(a, b) for a, b in combinations_with_replacement(species, 2)}
    covered = set().union(*(t.pairs for t in terms))
    if required - covered:
        raise ValidationError(f"Missing interactions: {sorted(required-covered)}")
    # Merge pairwise terms only when settings and weight match and assignments are disjoint.
    # Distinct coefficient values are retained per pair.
    groups = []
    for t in terms:
        p = t.potential
        if isinstance(p, EAMAlloy) and check_files and not p.file.is_file():
            raise ValidationError(f"Missing potential file: {p.file}")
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
    mode = (
        "hybrid/scaled"
        if scaled
        else "hybrid/overlay" if overlay else "hybrid" if len(groups) > 1 else None
    )
    if mode and len(groups) == 1:
        raise ValidationError(
            "Single scaled substyle is not supported by this compiler"
        )
    settings = ["pair_style"] + ([mode] if mode else [])
    coeff = []
    styles = [g[0].potential.style for g in groups]
    for i, g in enumerate(groups):
        t = g[0]
        p = t.potential
        if scaled:
            settings.append(token(t.weight))
        settings.extend(map(token, (p.style, *p.settings())))
        prefix = [p.style] if mode else []
        if mode and styles.count(p.style) > 1:
            prefix.append(str(styles[: i + 1].count(p.style)))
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
