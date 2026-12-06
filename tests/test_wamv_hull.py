"""Geometry coverage regressions; run with python3 -m unittest discover -s tests."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('wamv_hull', ROOT / 'example/dune_train/gen_wamv_hull_yaml.py')
hull = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hull)


class WamvHullTests(unittest.TestCase):
    def footprint(self, extra, collision):
        text = f'''<sdf version="1.10"><model name="test">
        <link name="base_link"/>{extra}<link name="shape">
        {collision}</link></model></sdf>'''
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.sdf'
            path.write_text(text)
            return hull.convex_hull(hull.collision_points(path))

    def test_pitched_box_uses_z_extent(self):
        poly = self.footprint('', '''<collision name="box">
        <pose>0 0 0 0 1.5707963267948966 0</pose>
        <geometry><box><size>0.4 0.8 4</size></box></geometry></collision>''')
        self.assertTrue(hull.contains_all(poly, np.array([[-2., -.4], [2., .4]])))

    def test_horizontal_cylinder_uses_length(self):
        poly = self.footprint('', '''<collision name="cylinder">
        <pose>0 0 0 0 1.5707963267948966 0</pose>
        <geometry><cylinder><radius>.2</radius><length>4</length></cylinder></geometry></collision>''')
        self.assertTrue(hull.contains_all(poly, np.array([[-2., -.2], [2., .2]])))

    def test_relative_frame_chain(self):
        poly = self.footprint('''<frame name="mount"><pose>3 4 0 0 0 1.5707963267948966</pose></frame>
        <frame name="tip" attached_to="mount"><pose relative_to="mount">2 0 0 0 0 0</pose></frame>''',
        '''<collision name="box"><pose relative_to="tip">1 0 0 0 0 0</pose>
        <geometry><box><size>2 1 1</size></box></geometry></collision>''')
        self.assertTrue(hull.contains_all(poly, np.array([[2.5, 6.], [3.5, 8.]])))

    def test_committed_planner_covers_actual_model(self):
        planner = yaml.safe_load((ROOT / 'src/neupan_wamv/config/planner_usv3dof.yaml').read_text())
        training = yaml.safe_load((ROOT / 'example/dune_train/usv_wamv_model.yaml').read_text())
        vertices = np.array(planner['robot']['vertices'])
        np.testing.assert_array_equal(vertices, training['robot']['vertices'])
        self.assertTrue(hull.contains_all(vertices, hull.collision_points(hull.WAMV_SDF)))

    def test_runtime_mass_properties_match_all_link_inertias(self):
        import sdformat14 as sdf
        from gz.math7 import Vector3d
        root = sdf.Root()
        root.load(str(hull.WAMV_SDF))
        model = root.model()
        base = model.canonical_link().semantic_pose().resolve('__model__').inverse()
        parts = []
        for index in range(model.link_count()):
            link = model.link_by_index(index)
            inertia = link.inertial()
            mass = inertia.mass_matrix()
            pose = base * link.semantic_pose().resolve('__model__') * inertia.pose()
            position = np.array([pose.x(), pose.y(), pose.z()])
            axes = [pose.rot().rotate_vector(Vector3d(*axis)) for axis in np.eye(3)]
            rotation = np.array([[a.x(), a.y(), a.z()] for a in axes]).T
            tensor = np.array([[mass.ixx(), mass.ixy(), mass.ixz()],
                               [mass.ixy(), mass.iyy(), mass.iyz()],
                               [mass.ixz(), mass.iyz(), mass.izz()]])
            parts.append((mass.mass(), position, rotation @ tensor @ rotation.T))
        total_mass = sum(m for m, _, _ in parts)
        com = sum(m*p for m, p, _ in parts)/total_mass
        tensor_com = sum(I + m*(np.dot(p-com, p-com)*np.eye(3)-np.outer(p-com, p-com))
                         for m, p, I in parts)
        config = yaml.safe_load((ROOT/'src/neupan_wamv/config/planner_usv3dof.yaml').read_text())['robot']
        self.assertAlmostEqual(config['mass'], total_mass)
        self.assertAlmostEqual(config['inertia_z'], tensor_com[2, 2])
        self.assertAlmostEqual(config['center_of_mass_x'], com[0])
        self.assertAlmostEqual(config['center_of_mass_y'], com[1])

    def test_link_pose_and_nonzero_canonical_frame(self):
        text = '''<sdf version="1.10"><model name="test">
        <link name="base_link"><pose>5 0 0 0 0 0</pose></link>
        <link name="shape"><pose>7 3 0 0 0 1.5707963267948966</pose>
        <collision name="box"><pose>1 0 0 0 0 0</pose>
        <geometry><box><size>2 1 1</size></box></geometry></collision>
        </link></model></sdf>'''
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.sdf'
            path.write_text(text)
            poly = hull.convex_hull(hull.collision_points(path))
        self.assertTrue(hull.contains_all(poly, np.array([[1.5, 3.], [2.5, 5.]])))
        np.testing.assert_allclose(poly.mean(axis=0), [2., 4.])

    def test_nested_canonical_link(self):
        text = '''<sdf version="1.10"><model name="test" canonical_link="child::base_link">
        <model name="child"><pose>7 3 0 0 0 1.5707963267948966</pose>
        <link name="base_link"><pose>1 0 0 0 0 0</pose>
        <collision name="box"><geometry><box><size>2 1 1</size></box></geometry></collision>
        </link></model></model></sdf>'''
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.sdf'
            path.write_text(text)
            poly = hull.convex_hull(hull.collision_points(path))
        self.assertTrue(hull.contains_all(poly, np.array([[-1., -.5], [1., .5]])))
        np.testing.assert_allclose(poly.mean(axis=0), [0., 0.], atol=1e-12)

    def test_simplified_cylinder_encloses_curve_between_vertices(self):
        poly = self.footprint('', '''<collision name="cylinder">
        <pose>0 0 0 .4 .5 .6</pose><geometry><cylinder>
        <radius>1</radius><length>4</length></cylinder></geometry></collision>''')
        simplified = hull.simplify_hull(poly, 12)
        self.assertLessEqual(len(simplified), 12)
        self.assertTrue(hull.contains_all(simplified, poly))
        from gz.math7 import Pose3d, Vector3d
        rotation = Pose3d(0, 0, 0, .4, .5, .6).rot()
        curve = []
        for angle in np.linspace(0, 2*np.pi, 1024, endpoint=False):
            for z in (-2., 2.):
                p = rotation.rotate_vector(Vector3d(np.cos(angle), np.sin(angle), z))
                curve.append([p.x(), p.y()])
        self.assertTrue(hull.contains_all(simplified, np.array(curve)))


if __name__ == '__main__':
    unittest.main()
