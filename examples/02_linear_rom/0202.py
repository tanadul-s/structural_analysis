from pathlib import Path
import sys
proj_dir = Path(__file__).parent.parent
sys.path.append(str(proj_dir))

import numpy as np
import pyvista as pv
from scipy.spatial.transform import Rotation

from strana.analysis.linear import LinearStructuralStatic
from strana.boundary.gravity import GravityLoad
from strana.boundary.fixture import Fixture
from strana.domain.domain import Domain
from strana.element.tet4 import Tet4
from strana.io.parameter_reader import ParameterReader
from strana.material.hookean import Hookean
from strana.logging.logger import Logger
from strana.rom.pod.pod import ProperOrthogonalDecomposition
from strana.solver.sparse_solver import DirectSolver, LUDecompositionSolver, ConjugateGradientSolver


"""
POD Reduced-Order Linear Structural Static
==========================================

Object          : beam1
Boundary Loads  : Gravity
"""

class Simulation:
    
    logger = Logger("Example")
    
    def __init__(self):
        
        # paths
        self.mesh_path = Path("data/beam1/mesh/simulated/beam1.msh")
        self.mat_param_path = Path("data/parameter/material.yaml")
        self.sci_const_path = Path("data/parameter/scientific.yaml")

        # material parameters
        mat_param = ParameterReader(self.mat_param_path)
        self.youngs_modulus = mat_param.get_value("silicone", "youngs_modulus")
        self.poissons_ratio = mat_param.get_value("silicone", "poissons_ratio")
        self.mass_density = mat_param.get_value("silicone", "mass_density")
        
        # scientific constants
        sci_const = ParameterReader(self.sci_const_path)
        self.g = sci_const.get_value("physics", "gravitational_acceleration")
        
        # simulation parameters
        self.snapshot_path = Path("results/02_linear_rom/0201/Usnap.npz")        

    def run(self):

        # (1) domain
        domain = Domain(self.mesh_path)
        
        # (2) material
        material = Hookean(youngs_modulus=self.youngs_modulus, poissons_ratio=self.poissons_ratio, mass_density=self.mass_density)
        
        # (3) element
        element = Tet4

        # (4) analysis
        full_analysis = LinearStructuralStatic(domain, material, element)
        
        
        # (5) boundary condition: fixture
        bc_fixture = Fixture(domain)
        dofsidx_fixed, vnodeidx_fixed = bc_fixture.set_by_threshold(plane="xy", direction="-", value=0.5)
        full_analysis.add_displacement(dofsidx_fixed, 0.0)
        
        # (6) equation assembly
        domain.initial.transform(goal_orientation=Rotation.from_euler("xyz", np.array([90, 0, 90]), degrees=True))
        full_analysis.assemble()
        
        # (7) boundary condition: gravity load
        bc_gravity = GravityLoad(full_analysis.mass_matrix, -self.g)
        full_analysis.add_external_load(bc_gravity.load_global)
        
        # (8) solver
        solver = LUDecompositionSolver(device="cpu")
        
        # (9) model order reduction
        Usnap = np.load(self.snapshot_path)
        Usnap = Usnap["U"].T  # (n_dofs, n_modes)
        reduced_analysis = ProperOrthogonalDecomposition(full_analysis)
        reduced_analysis.add_snapshot_displacements(Usnap, 5)
        reduced_analysis.add_solver(solver)
  
        # (10) solve
        U = reduced_analysis.solve()
        full_analysis.postprocess(U)
        basis = reduced_analysis.reduced_basis
        basis = np.sum(basis, axis=1)
        domain.deformed.vmesh.mesh["Weights"] = np.linalg.norm(basis.reshape((-1, 3)), axis=1)
        
        # (11) visualization
        plotter = pv.Plotter()
        plotter.add_mesh(domain.initial.vmesh.mesh, color="grey", opacity=0.2, show_edges=True)
        plotter.add_mesh(domain.initial.vmesh.nodes[vnodeidx_fixed], point_size=10, render_points_as_spheres=True, color="black")
        plotter.add_mesh(domain.deformed.vmesh.mesh, scalars="Displacement", opacity=0.9)
        # plotter.add_mesh(domain.deformed.vmesh.mesh, scalars="Weights", opacity=0.9)
        plotter.add_axes()
        plotter.show_grid()
        plotter.show()
        
        # (12) export results
        full_analysis.export_results("02_linear_rom/0202")


def main():
    s = Simulation()
    s.run()


if __name__ == "__main__":
    main()
