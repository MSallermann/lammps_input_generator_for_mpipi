from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from mpipi_lammps_gen.generate_lammps_files import (
    concatenate_proteins,
    generate_lammps_data,
    rigid_transform_protein,
    write_lammps_data_file,
)
from mpipi_lammps_gen.util import sequence_to_prot_data_spiral


def test_protein_data():
    p1 = sequence_to_prot_data_spiral("AR" * 25)

    # rotate 90 degrees around x axis
    rotation_matrix = Rotation.from_rotvec([90.0, 0, 0], degrees=True).as_matrix()
    translation_vector = np.array([0, 0, 5])

    print(translation_vector.shape)

    p2 = rigid_transform_protein(
        p1, rotation_matrix=rotation_matrix, translation_vector=translation_vector
    )

    p_total = concatenate_proteins(p1, p2, connecting_vector=[3.81, 0, 0])

    lammps_data = generate_lammps_data(p_total, globular_domains=[])
    data_file = write_lammps_data_file(lammps_data)

    with Path("data_file.data").open("w") as f:
        f.write(data_file)


def test_custom_atom_type_properties_are_written():
    protein = sequence_to_prot_data_spiral("AR")
    atom_type_map = {
        "ALA": {"type": 7, "glob_type": 17, "mass": 10.5, "charge": -0.25},
        "ARG": {"type": 8, "glob_type": 18, "mass": 20.5, "charge": 0.75},
    }

    data = generate_lammps_data(
        protein, globular_domains=[], atom_type_map=atom_type_map
    )
    text = write_lammps_data_file(data)

    assert data.atoms[0].atom_type == 7
    assert data.atoms[0].q == -0.25
    assert data.masses == [
        data.MassRow(7, 10.5),
        data.MassRow(8, 20.5),
        data.MassRow(17, 10.5),
        data.MassRow(18, 20.5),
    ]
    assert "7 -0.25" in text
    assert "7 10.5" in text
    assert "# ALA" in text
    assert "# ALA_GLOB" in text


def test_custom_atom_type_properties_accept_single_letter_keys():
    protein = sequence_to_prot_data_spiral("AR")
    data = generate_lammps_data(
        protein,
        globular_domains=[],
        atom_type_map={
            "A": {"type": 7, "mass": 10.5, "charge": -0.25},
            "R": {"type": 8, "mass": 20.5, "charge": 0.75},
        },
    )

    assert [atom.atom_type for atom in data.atoms] == [7, 8]
    assert [atom.q for atom in data.atoms] == [-0.25, 0.75]
    assert "# ALA" in write_lammps_data_file(data)


def test_multiple_residues_can_share_an_atom_type():
    protein = sequence_to_prot_data_spiral("DE")
    data = generate_lammps_data(
        protein,
        globular_domains=[],
        atom_type_map={
            "D": {"type": 2, "mass": 12.0, "charge": -1.0, "name": "negative_residue"},
            "E": {"type": 2, "mass": 12.0, "charge": -1.0, "name": "negative_residue"},
        },
    )

    assert [atom.atom_type for atom in data.atoms] == [2, 2]
    assert len(data.masses) == 2
    assert "# negative_residue" in write_lammps_data_file(data)
