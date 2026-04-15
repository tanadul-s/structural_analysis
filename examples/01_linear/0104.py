from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.spatial.transform import Rotation

from strana.analysis.linear import LinearStructuralStatic
from strana.boundary.gravity import GravityLoad
from strana.boundary.fixture import Fixture
from strana.constraint.constraint import RayTracedContactConstraint
from strana.domain.domain import Domain
from strana.element.tet4 import Tet4
from strana.io.parameter_reader import ParameterReader
from strana.material.hookean import Hookean
from strana.logging.logger import Logger
from strana.solver.sparse_solver import LUDecompositionSolver, ConjugateGradientSolver



"""
Linear Structural Static
========================

Colliding Object    : beam1
Collided Object     : floor1
Boundary Loads      : Gravity, Contact
"""


class Simulation:
    
    logger = Logger("Example")
    
    def __init__(self):
        
        # paths
        self.colliding_mesh_path = Path("data/beam1/mesh/simulated/beam1.msh")
        self.collided_mesh_path = Path("data/floor1/mesh/simulated/floor1.msh")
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
        self.k_contact = 50
        
    def run(self):

        # (1) domain
        colliding_domain = Domain(self.colliding_mesh_path)
        collided_domain = Domain(self.collided_mesh_path)
        
        # (2) material
        material = Hookean(youngs_modulus=self.youngs_modulus, poissons_ratio=self.poissons_ratio, mass_density=self.mass_density)
        
        # (3) element
        element = Tet4
        
        # (4) analysis
        analysis = LinearStructuralStatic(colliding_domain, material, element)
        
        # (5) boundary condition: fixture
        bc_fixture = Fixture(colliding_domain)
        dofsidx_fixed, vnodeidx_fixed = bc_fixture.set_by_threshold(plane="xy", direction="-", value=0.5)
        analysis.add_displacement(dofsidx_fixed, 0.0)
        
        # (6) equation assembly
        colliding_domain.initial.transform(goal_orientation=Rotation.from_euler("xyz", np.array([90, 0, 90]), degrees=True))
        collided_domain.initial.transform(goal_position=np.array([30, 0, -13]))
        analysis.assemble()
        
        # (7) boundary condition: gravity load
        bc_gravity = GravityLoad(analysis.mass_matrix, -self.g)
        analysis.add_external_load(bc_gravity.load_global)
        
        # (8) solve
        solver = LUDecompositionSolver(device="cpu")
        analysis.add_solver(solver)
        analysis.solve()
        analysis.postprocess()
        
        # (9) constraint condition: contact load
        analysis.add_constraint(RayTracedContactConstraint())
        cc_contact = analysis.constraints[0]
        penetrated_distances_tol = 0.1
        n_iterations = 200
        for i in range(n_iterations):
            cc_contact.compute(
                colliding_domain=colliding_domain,
                collided_domain=collided_domain, 
                k=self.k_contact,
                vnodeidx_fixed=vnodeidx_fixed,
            )
            if not cc_contact.is_contact \
                or cc_contact.penetrated_distances.max() < penetrated_distances_tol:
                break
            elif cc_contact.is_contact:
                Fcontact = cc_contact.load_global
                analysis.add_external_load(Fcontact)
                analysis.solve()
                analysis.postprocess()
                
        # (10) visualization
        pv.global_theme.allow_empty_mesh = True
        plotter = pv.Plotter()
        plotter.add_mesh(colliding_domain.initial.vmesh.mesh, color="Grey", opacity=0.2, show_edges=True)
        plotter.add_mesh(colliding_domain.initial.vmesh.nodes[vnodeidx_fixed], point_size=10, render_points_as_spheres=True, color="Black")
        plotter.add_mesh(colliding_domain.deformed.vmesh.mesh, scalars="Displacement", opacity=0.9)
        plotter.add_mesh(collided_domain.initial.vmesh.mesh, color="SandyBrown", opacity=0.2, show_edges=True)
        plotter.add_mesh(pv.PolyData(cc_contact.colliding_points), point_size=10, render_points_as_spheres=True, color="Red")
        plotter.add_mesh(pv.PolyData(cc_contact.collided_points), point_size=10, render_points_as_spheres=True, color="Green")
        plotter.add_mesh(colliding_domain.deformed.vmesh.nodes[cc_contact.colliding_nodeidx], point_size=20, color="Yellow")
        for p1, p2 in zip(cc_contact.colliding_points, cc_contact.collided_points):
            plotter.add_mesh(pv.Line(p1, p2), color="Blue", line_width=5)
        plotter.add_axes()
        plotter.show_grid()
        plotter.show()
            
        # (11) export results
        analysis.export_results("01_linear/0104")


def main():
    s = Simulation()
    s.run()


if __name__ == "__main__":
    main()