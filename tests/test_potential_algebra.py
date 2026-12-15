import pytest

from lammpsparser.potential_algebra import (
    PACE,
    EAMAlloy,
    LennardJones,
    ValidationError,
)


class AtomsStub:
    arrays = {}

    def get_chemical_symbols(self):
        return ["Ni", "Al", "Ar"]

    def copy(self):
        return self


def test_hybrid():
    e = EAMAlloy(file="test.eam")
    l = LennardJones(epsilon=0.1, sigma=2.5, cutoff=10)
    p = (
        e.on_species("Ni", "Al")
        | l.on_pair("Ni", "Ar")
        | l.on_pair("Al", "Ar")
        | l.on_pair("Ar", "Ar")
    )
    m = p.to_lammps(AtomsStub(), check_files=False)
    assert m.pair_style == "pair_style hybrid eam/alloy lj/cut 10.0"
    assert m.pair_coeff[0].endswith("Al NULL Ni")
    assert len(m.pair_coeff) == 4


def test_conflict():
    l = LennardJones(epsilon=0.1, sigma=2.5, cutoff=10)
    with pytest.raises(ValidationError, match="Overlapping"):
        (l | l).validate(AtomsStub())


def test_missing():
    l = LennardJones(epsilon=0.1, sigma=2.5, cutoff=10)
    with pytest.raises(ValidationError, match="Missing"):
        l.on_pair("Ni", "Al").validate(AtomsStub())


def test_scaled():
    l = LennardJones(epsilon=0.1, sigma=2.5, cutoff=10)
    m = (0.7 * l + 0.3 * l).to_lammps(AtomsStub())
    assert m.pair_style.startswith("pair_style hybrid/scaled 0.7 lj/cut")
    assert len(m.pair_coeff) == 12


def test_pace(tmp_path):
    pace_file = tmp_path / "NiAl.yaml"
    pace_file.write_text("")
    pace = PACE(file=pace_file, product=True)
    m = pace.on_species("Ni", "Al", "Ar").to_lammps(AtomsStub())
    assert m.pair_style == "pair_style pace product"
    assert m.pair_coeff[0] == f"pair_coeff * * {pace_file.resolve()} Al Ar Ni"


def test_pace_extrapolation(tmp_path):
    pace_file = tmp_path / "NiAl.yaml"
    asi_file = tmp_path / "NiAl.asi"
    pace_file.write_text("")
    asi_file.write_text("")
    pace = PACE(
        file=pace_file,
        extrapolation=True,
        asi=asi_file,
    )
    m = pace.on_species("Ni", "Al", "Ar").to_lammps(AtomsStub())
    assert m.pair_style == "pair_style pace/extrapolation"
    assert m.pair_coeff[0] == (
        f"pair_coeff * * {pace_file.resolve()} " f"{asi_file.resolve()} Al Ar Ni"
    )
