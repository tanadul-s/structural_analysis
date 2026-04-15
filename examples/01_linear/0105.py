from pathlib import Path
import sys
proj_dir = Path(__file__).parent.parent
sys.path.append(str(proj_dir))

import numpy as np
import pyvista as pv
from scipy.spatial.transform import Rotation

from strana.analysis.linear import LinearStructuralStatic
from strana.boundary.fixture import Fixture
from strana.boundary.gravity import GravityLoad
from strana.boundary.buoyancy import BuoyancyLoad
from strana.domain.domain import Domain
from strana.element.tet4 import Tet4
from strana.io.parameter_reader import ParameterReader
from strana.material.hookean import Hookean
from strana.logging.logger import Logger
from strana.solver.sparse_solver import LUDecompositionSolver, ConjugateGradientSolver




"""
Linear Structural Static
========================

Object              : beam1
Fluid               : Water
Boundary Loads      : Gravity, Buoyancy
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
        self.water_mass_density = mat_param.get_value("water", "mass_density")
        
        # scientific constants
        sci_const = ParameterReader(self.sci_const_path)
        self.g = sci_const.get_value("physics", "gravitational_acceleration")
        
        # simulation parameters
        self.z_fluid = 5

    def run(self):

        # (1) domain
        domain = Domain(self.mesh_path)
        
        # (2) material
        material = Hookean(youngs_modulus=self.youngs_modulus, poissons_ratio=self.poissons_ratio, mass_density=self.mass_density)
        
        # (3) element
        element = Tet4

        # (4) analysis
        analysis = LinearStructuralStatic(domain, material, element)
        
        # (5) boundary condition: fixture
        bc_fixture = Fixture(domain)
        dofsidx_fixed, vnodeidx_fixed = bc_fixture.set_by_threshold(plane="xy", direction="-", value=0.5)
        analysis.add_displacement(dofsidx_fixed, 0.0)
        
        # (6) equation assembly
        domain.initial.transform(goal_orientation=Rotation.from_euler("xyz", np.array([90, 0, 90]), degrees=True))
        analysis.assemble()
        
        # (7) solver
        solver = LUDecompositionSolver(device="cpu")
        analysis.add_solver(solver)
        
        # (8) boundary condition: gravity load
        bc_gravity = GravityLoad(analysis.mass_matrix, -self.g)
        F_grav = bc_gravity.load_global
        analysis.add_external_load(F_grav)
        analysis.solve()
        analysis.postprocess()
        
        # (9) boundary condition: buoyancy load
        bc_buoyancy = BuoyancyLoad(domain=domain, state="deformed", h_fluid=self.z_fluid, rho_fluid=self.water_mass_density, g=self.g)
        F_buoy = bc_buoyancy.load_global
        analysis.add_external_load(F_buoy)
        analysis.solve()
        analysis.postprocess()

        # (10) visualization
        plotter = pv.Plotter()
        plotter.add_mesh(domain.initial.vmesh.mesh, color="grey", opacity=0.2, show_edges=True)
        plotter.add_mesh(domain.initial.vmesh.nodes[vnodeidx_fixed], point_size=10, render_points_as_spheres=True, color="black")
        plotter.add_mesh(domain.deformed.vmesh.mesh, scalars="Displacement", opacity=0.9)
        plotter.add_mesh(domain.deformed.vmesh.nodes[bc_buoyancy.ni_sbmrg.flatten()], point_size=10, render_points_as_spheres=True, color="cyan")
        plotter.add_axes()
        plotter.show_grid()
        plotter.show()
        
        # (11) export results
        analysis.export_results("01_linear/0105")


def main():
    s = Simulation()
    s.run()


if __name__ == "__main__":
    main()
