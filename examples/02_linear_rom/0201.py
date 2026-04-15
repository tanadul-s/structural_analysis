from pathlib import Path
import itertools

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
from strana.solver.sparse_solver import LUDecompositionSolver, ConjugateGradientSolver




"""
POD Snapshot Generation of Linear Structural Static
===================================================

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

    def run(self, relative_orientation: Rotation = Rotation.from_euler("xyz", np.array([0, 0, 0]), degrees=True)):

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
        domain.initial.transform(goal_orientation=relative_orientation)
        analysis.assemble()
        
        # (7) boundary condition: gravity load
        bc_gravity = GravityLoad(analysis.mass_matrix, -self.g)
        analysis.add_external_load(bc_gravity.load_global)
        
        # (8) solve
        solver = LUDecompositionSolver(device="cpu")
        analysis.add_solver(solver)
        analysis.solve()
        analysis.postprocess()
        
        # (9) visualization
        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(domain.initial.vmesh.mesh, color="grey", opacity=0.2, show_edges=True)
        plotter.add_mesh(domain.initial.vmesh.nodes[vnodeidx_fixed], point_size=10, render_points_as_spheres=True, color="black")
        plotter.add_mesh(domain.deformed.vmesh.mesh, scalars="Displacement", opacity=0.9)
        plotter.add_axes()
        plotter.show_grid()
        plotter.show(auto_close=True)
        
        # (10) export snapshot
        analysis.export_snapshot("02_linear_rom/0201")
        
        
class SnapshotGenerator:
    
    logger = Logger("SnapshotGenerator")
    
    def __init__(self):
        
        # path
        self.snapshot_path = Path("results/02_linear_rom/0201/Usnap.npz")
        
        # simulation
        self.simulation = Simulation()
        
        # dataset parameters
        n_angles = 6
        relative_angle_range = 90
        relative_angles = np.linspace(start=-relative_angle_range, stop=relative_angle_range, num=n_angles)
        self.angles_cmbn = itertools.product(relative_angles, relative_angles)

    def run(self):
        for i, (r1, r2) in enumerate(self.angles_cmbn):
            orientation = Rotation.from_euler("xyz", np.array([r1, r2, 0]), degrees=True)
            self.simulation.run(orientation)
            self.logger.loginfo(f"Simulation {i}:\tR = {np.array([r1, r2, 0])}\t[bold]done![/bold]")

        # ensure exported snapshot
        Usnap = np.load(self.snapshot_path)
        self.logger.loginfo(f"Snapshot shape: {Usnap["U"].shape}")


def main():
    s = SnapshotGenerator()
    s.run()


if __name__ == "__main__":
    main()