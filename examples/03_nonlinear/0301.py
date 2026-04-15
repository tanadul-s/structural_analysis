from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.spatial.transform import Rotation

from strana.analysis.nonlinear import NonlinearStructuralStatic
from strana.boundary.gravity import GravityLoad
from strana.boundary.fixture import Fixture
from strana.domain.domain import Domain
from strana.element.tet4 import Tet4
from strana.io.parameter_reader import ParameterReader
from strana.material.neohookean import NeoHookean
from strana.logging.logger import Logger
from strana.solver.sparse_solver import DirectSolver, LUDecompositionSolver, ConjugateGradientSolver




"""
Nonlinear Structural Static
===========================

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

    def run(self):

        # (1) domain
        domain = Domain(self.mesh_path)
        
        # (2) material
        material = NeoHookean(youngs_modulus=self.youngs_modulus, poissons_ratio=self.poissons_ratio, mass_density=self.mass_density)
        
        # (3) element
        element = Tet4

        # (4) analysis
        analysis = NonlinearStructuralStatic(domain, material, element)
        
        # (5) boundary condition: fixture
        bc_fixture = Fixture(domain)
        dofsidx_fixed, vnodeidx_fixed = bc_fixture.set_by_threshold(plane="xy", direction="-", value=0.5)
        analysis.add_displacement(dofsidx_fixed, 0.0)
        
        # (6) equation assembly
        domain.initial.transform(goal_orientation=Rotation.from_euler("xyz", (90, 0, 90), degrees=True))
        # domain.initial.transform(goal_orientation=Rotation.from_euler("xyz", (0, -45, 0), degrees=True))
        analysis.assemble_mass_matrix()
        
        # (7) boundary condition: gravity load
        bc_gravity = GravityLoad(analysis.mass_matrix, -self.g)
        analysis.add_external_load(bc_gravity.load_global)
        
        # (8) solve
        solver = DirectSolver(device="cpu")
        analysis.add_solver(solver)
        analysis.solve_incremental_load_step()
        analysis.postprocess()
        
        # (9) visualization
        plotter = pv.Plotter()
        plotter.add_mesh(domain.initial.vmesh.mesh, color="grey", opacity=0.2, show_edges=True)
        plotter.add_mesh(domain.initial.vmesh.nodes[vnodeidx_fixed], point_size=10, render_points_as_spheres=True, color="black")
        plotter.add_mesh(domain.deformed.vmesh.mesh, scalars="Displacement", opacity=0.9)
        plotter.add_axes()
        plotter.show_grid()
        plotter.show()
        
        # (10) export results
        analysis.export_results("03_nonlinear/0301")


def main():
    s = Simulation()
    s.run()


if __name__ == "__main__":
    main()