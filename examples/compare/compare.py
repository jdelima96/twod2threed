from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

# Carrega o alvo teórico do artigo e o output do seu uMLIP
target = Structure.from_file("BN_mp-1639_primitive.cif")
candidate = Structure.from_file("primitive.cif")

matcher = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)
is_match = matcher.fit(target, candidate) 

if is_match:
    print("Success: The candidate structure matches the target structure.")
else:
    print("Failure: The candidate structure does not match the target structure.")