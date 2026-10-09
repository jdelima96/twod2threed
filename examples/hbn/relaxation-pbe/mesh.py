import numpy as np
import argparse
from ase.io import read

def main():
    parser = argparse.ArgumentParser(description="Calculate k-grid mesh for phonon simulations")
    parser.add_argument("--geometry", type=str, default="graphene_4x4.in", help="Path to geometry file")
    parser.add_argument("--density", type=float, default=6.0, help="Target k-point density (GIMS convention)")
    parser.add_argument("--dimension", type=int, default=3, choices=[2, 3], help="System dimensionality (2D or 3D)")
    
    args = parser.parse_args()
    
    # 1. Read the geometry file
    structure = read(args.geometry)
    
    # 2. Calculate reciprocal space vectors
    # ASE calculates the reciprocal cell matrix (2 * pi * b_i)
    reciprocal_cell = structure.cell.reciprocal()
    
    # 3. Calculate k-point mesh based on density
    mesh = []
    for reciprocal_vector in reciprocal_cell:
        # Calculate the length of reciprocal vector
        k_length = np.linalg.norm(reciprocal_vector)
        
        if k_length < 1e-5:
            # If zero (non-periodic direction/vacuum), use 1 k-point
            points = 1
        else:
            # Standard sampling formula: density mapped over reciprocal vector
            # Multiply by 2*pi due to ASE scaling convention
            points = int(np.ceil(args.density * k_length * 2 * np.pi))
        
        mesh.append(max(1, points))
    
    # 4. Adjust for vacuum (2D systems and non-periodic axes)
    for i, periodicity in enumerate(structure.pbc):
        if not periodicity:
            mesh[i] = 1
    
    # 5. Force mesh[2] = 1 for 2D systems
    if args.dimension == 2:
        mesh[2] = 1
    
    # 6. Print final result in GIMS format
    print(f"k_grid {mesh[0]} {mesh[1]} {mesh[2]}")

if __name__ == "__main__":
    main()
