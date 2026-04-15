from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.spatial.transform import Rotation

from strana.analysis.linear import LinearStructuralDynamic
from strana.boundary.gravity import GravityLoad
from strana.boundary.fixture import Fixture
from strana.damping.rayleigh import RayleighsDamping
from strana.domain.domain import Domain
from strana.element.tet4 import Tet4
from strana.io.parameter_reader import ParameterReader
from strana.material.hookean import Hookean
from strana.logging.logger import Logger
from strana.solver.sparse_solver import LUDecompositionSolver, ConjugateGradientSolver




"""
Linear Structural Dynamic (Online)
==================================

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
        self.dt = 0.025
        self.n_steps = 300
        
    def run(self):

        # (1) domain
        domain = Domain(self.mesh_path)
        
        # (2) material
        material = Hookean(youngs_modulus=self.youngs_modulus, poissons_ratio=self.poissons_ratio, mass_density=self.mass_density)
        
        # (3) element
        element = Tet4
        
        # (4) analysis
        analysis = LinearStructuralDynamic(domain, material, element, self.dt, self.n_steps)

        # (5) boundary condition: fixture
        bc_fixture = Fixture(domain)
        dofsidx_fixed, vnodeidx_fixed = bc_fixture.set_by_threshold(plane="xy", direction="-", value=0.5)
        analysis.add_displacement(dofsidx_fixed, 0.0)
        
        # (6) equation assembly
        domain.initial.transform(goal_orientation=Rotation.from_euler("xyz", np.array([90, 0, 90]), degrees=True))
        analysis.assemble()
        
        # (7) damping
        damping = RayleighsDamping(K=analysis.stiffness_matrix, M=analysis.mass_matrix, ratio=0.03)
        analysis.add_damping(damping)
        
        # (8) boundary condition: gravity load
        bc_gravity = GravityLoad(analysis.mass_matrix, -self.g)
        gravity_load = np.tile(bc_gravity.load_global, (self.n_steps, 1))
        analysis.add_external_load(gravity_load)
        
        # (9) solver
        solver = LUDecompositionSolver(device="cpu")
        analysis.add_solver(solver)
        
        # (10) visualization
        plotter = pv.Plotter()
        plotter.add_axes()
        plotter.add_mesh(domain.initial.vmesh.mesh, color="grey", opacity=0.1, show_edges=True)
        plotter.add_mesh(domain.initial.vmesh.nodes[vnodeidx_fixed], point_size=10, render_points_as_spheres=True, color="black")
        plotter.show(auto_close=False, interactive_update=True)
        plotter.reset_camera()
        
        dU_tol = 1.0e-4
        for n in range(self.n_steps):
            
            U = analysis.solve(n)
            analysis.postprocess(U[n])
                    
            deformed_mesh = plotter.add_mesh(domain.deformed.vmesh.mesh, scalars="Displacement", opacity=0.9)
            
            plotter.update()
            plotter.render()
            
            if n > 0:
                dUs = U[n] - U[n - 1]
                dU = np.amax(dUs[analysis.dofs_free])
                Umax = np.amax(np.linalg.norm(U[n].reshape((-1, 3)), axis=1))
                if dU <= dU_tol:
                    print(f"Converged at step {n}.")
                    plotter.show()
                    break
            
            if n < self.n_steps - 1: plotter.remove_actor(deformed_mesh)
            elif n == self.n_steps - 1: plotter.show()

            
        # (11) export results
        analysis.export_results("01_linear/0103")


def main():
    s = Simulation()
    s.run()


if __name__ == "__main__":
    main()