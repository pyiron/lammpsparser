import pytest
from lammpsparser.potential_algebra import LennardJones, EAMAlloy, ValidationError
class AtomsStub:
    arrays={}
    def get_chemical_symbols(self): return ['Ni','Al','Ar']
    def copy(self): return self

def test_hybrid():
    e=EAMAlloy(file='test.eam')
    l=LennardJones(epsilon=.1,sigma=2.5,cutoff=10)
    p=e.on_species('Ni','Al') | l.on_pair('Ni','Ar') | l.on_pair('Al','Ar') | l.on_pair('Ar','Ar')
    m=p.to_lammps(AtomsStub(),check_files=False)
    assert m.pair_style=='pair_style hybrid eam/alloy lj/cut 10.0'
    assert m.pair_coeff[0].endswith('Al NULL Ni')
    assert len(m.pair_coeff)==4

def test_conflict():
    l=LennardJones(epsilon=.1,sigma=2.5,cutoff=10)
    with pytest.raises(ValidationError,match='Overlapping'):
        (l|l).validate(AtomsStub())

def test_missing():
    l=LennardJones(epsilon=.1,sigma=2.5,cutoff=10)
    with pytest.raises(ValidationError,match='Missing'):
        l.on_pair('Ni','Al').validate(AtomsStub())

def test_scaled():
    l=LennardJones(epsilon=.1,sigma=2.5,cutoff=10)
    m=(.7*l+.3*l).to_lammps(AtomsStub())
    assert m.pair_style.startswith('pair_style hybrid/scaled 0.7 lj/cut')
    assert len(m.pair_coeff)==12
