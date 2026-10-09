from pathlib import Path

from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer


INPUT_FILE = "final.cif"
PRIMITIVE_OUTPUT = "primitive.cif"
CONVENTIONAL_OUTPUT = "conventional.cif"


def main():
    input_path = Path(INPUT_FILE)

    if not input_path.exists():
        raise FileNotFoundError(f"Input structure not found: {input_path}")

    # Load the generated 3D structure
    structure = Structure.from_file(input_path)

    print("Input structure")
    print("----------------")
    print(f"Formula: {structure.composition.reduced_formula}")
    print(f"Number of atoms: {len(structure)}")
    print(f"Lattice: {structure.lattice}")
    print()

    # Analyze the crystal symmetry
    analyzer = SpacegroupAnalyzer(
        structure,
        symprec=1e-2,
        angle_tolerance=5.0,
    )

    print("Detected symmetry")
    print("-----------------")
    print(f"Space group: {analyzer.get_space_group_symbol()}")
    print(f"Space-group number: {analyzer.get_space_group_number()}")
    print()

    # Generate the primitive cell
    primitive = analyzer.get_primitive_standard_structure()

    # Generate the conventional standard cell
    conventional = analyzer.get_conventional_standard_structure()

    # Save structures
    primitive.to(filename=PRIMITIVE_OUTPUT)
    conventional.to(filename=CONVENTIONAL_OUTPUT)

    print("Primitive cell")
    print("--------------")
    print(f"Formula: {primitive.composition.reduced_formula}")
    print(f"Number of atoms: {len(primitive)}")
    print(f"Lattice parameters: {primitive.lattice.abc}")
    print(f"Angles: {primitive.lattice.angles}")
    print(f"Saved to: {PRIMITIVE_OUTPUT}")
    print()

    print("Conventional cell")
    print("-----------------")
    print(f"Formula: {conventional.composition.reduced_formula}")
    print(f"Number of atoms: {len(conventional)}")
    print(f"Lattice parameters: {conventional.lattice.abc}")
    print(f"Angles: {conventional.lattice.angles}")
    print(f"Saved to: {CONVENTIONAL_OUTPUT}")


if __name__ == "__main__":
    main()
