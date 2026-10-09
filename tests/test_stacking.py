import numpy as np
from ase import Atoms

from twod2threed import stack_layers


def make_test_layer():
    atoms = Atoms(
        "C2",
        positions=[
            [0.0, 0.0, 0.0],
            [1.4, 0.0, 0.0],
        ],
        cell=[
            [4.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [0.0, 0.0, 10.0],
        ],
        pbc=True,
    )
    return atoms


def test_stack_number_of_atoms():
    atoms = make_test_layer()
    stacked = stack_layers(atoms, num_layers=4, separation=3.0)

    assert len(stacked) == 4 * len(atoms)


def test_stack_cell_height():
    atoms = make_test_layer()
    stacked = stack_layers(atoms, num_layers=3, separation=3.0)

    assert np.isclose(stacked.cell.lengths()[2], 9.0)


def test_stack_preserves_species():
    atoms = make_test_layer()
    stacked = stack_layers(atoms, num_layers=2, separation=3.0)

    assert stacked.get_chemical_symbols() == ["C", "C", "C", "C"]
