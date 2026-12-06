"""Generate the DUNE training yaml from the WAM-V's Gazebo collision geometry.

Resolves every primitive collision through sdformat's semantic frame graph,
computes a conservative 2D convex hull in the canonical link frame, and writes
a training yaml whose `robot.vertices` are that hull. This keeps the DUNE
obstacle encoder (and the planner's NRMP constraints) in sync with the shape
Gazebo actually simulates. The generated configuration is for offline training;
the running planner is updated only together with a validated matching checkpoint.

Usage:
    python3 gen_wamv_hull_yaml.py
"""

from pathlib import Path

import numpy as np
from itertools import product

import sdformat14 as sdf
from gz.math7 import Pose3d, Vector3d

WAMV_SDF = Path(__file__).parent.parent.parent / 'src/wamv_gz/models/wamv/wamv.sdf'
OUT_YAML = Path(__file__).parent / 'usv_wamv_model.yaml'


def _primitive_vertices(geometry, sides=64):
    """Vertices of a 3D polytope containing the complete primitive.

    The cylinder's radial polygon is circumscribed, not inscribed. Projecting
    this containing prism after an arbitrary rotation still preserves coverage.
    Unsupported shapes fail explicitly instead of silently shrinking the hull.
    """
    if geometry.type() == sdf.GeometryType.BOX:
        size = geometry.box_shape().size()
        return product((-size.x()/2, size.x()/2),
                       (-size.y()/2, size.y()/2), (-size.z()/2, size.z()/2))
    if geometry.type() == sdf.GeometryType.CYLINDER:
        cylinder = geometry.cylinder_shape()
        radius = cylinder.radius() / np.cos(np.pi / sides)
        return ((radius*np.cos(a), radius*np.sin(a), z)
                for a in np.linspace(0, 2*np.pi, sides, endpoint=False)
                for z in (-cylinder.length()/2, cylinder.length()/2))
    if geometry.type() == sdf.GeometryType.SPHERE:
        radius = geometry.sphere_shape().radius()
        return product((-radius, radius), repeat=3)
    raise ValueError(f'Unsupported collision geometry: {geometry.type()}')


def collision_points(sdf_path):
    """Conservative footprint vertices of all collisions in canonical-link XY."""
    root = sdf.Root()
    root.load(str(sdf_path))  # sdformat raises on malformed / unresolved frames
    model = root.model()
    if model is None:
        raise ValueError('Expected a standalone SDF model')
    base, relative_name = model.canonical_link_and_relative_name()
    if base is None:
        raise ValueError('Model has no canonical link')
    owner = model
    model_from_owner = Pose3d()
    for name in relative_name.split('::')[:-1]:
        owner = owner.model_by_name(name)
        model_from_owner = model_from_owner * owner.semantic_pose().resolve('__model__')
    base_from_model = (model_from_owner * base.semantic_pose().resolve('__model__')).inverse()
    pts = []

    def collect(current, model_from_current):
        for i in range(current.link_count()):
            link = current.link_by_index(i)
            for j in range(link.collision_count()):
                collision = link.collision_by_index(j)
                transform = (base_from_model * model_from_current
                             * collision.semantic_pose().resolve('__model__'))
                for point in _primitive_vertices(collision.geometry()):
                    p = transform.rot().rotate_vector(Vector3d(*point)) + transform.pos()
                    pts.append((p.x(), p.y()))
        for i in range(current.model_count()):
            child = current.model_by_index(i)
            collect(child, model_from_current * child.semantic_pose().resolve('__model__'))

    collect(model, Pose3d())
    if not pts:
        raise ValueError('Model has no supported collision geometry')
    return np.array(pts)


def convex_hull(points):
    """Monotonic chain; returns CCW hull vertices."""
    pts = points[np.lexsort((points[:, 1], points[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 1e-12:
            lower.pop()
        lower.append(tuple(p))
    upper = []
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 1e-12:
            upper.pop()
        upper.append(tuple(p))
    return np.array(lower[:-1] + upper[:-1])


def _line_intersection(p1, p2, p3, p4):
    """Intersection of the lines through (p1,p2) and (p3,p4)."""
    d = (p2[0] - p1[0]) * (p4[1] - p3[1]) - (p2[1] - p1[1]) * (p4[0] - p3[0])
    if abs(d) < 1e-12:
        return None
    t = ((p3[0] - p1[0]) * (p4[1] - p3[1])
         - (p3[1] - p1[1]) * (p4[0] - p3[0])) / d
    return np.array([p1[0] + t * (p2[0] - p1[0]),
                     p1[1] + t * (p2[1] - p1[1])])


def simplify_hull(hull, target):
    """Merge vertex pairs down to `target` vertices without losing coverage.

    Each step replaces two adjacent vertices (v_i, v_i+1) with the
    intersection of their neighboring edge lines, so the simplified polygon
    strictly CONTAINS the exact hull. The merge adding the least area goes
    first. Keeps the NRMP constraint count (and the DUNE output dim) small
    enough for the 10 Hz control loop.
    """
    if target < 3:
        raise ValueError('A polygon must have at least three vertices')
    hull = [np.array(v) for v in hull]
    while len(hull) > target:
        n = len(hull)
        best = None
        for i in range(n):
            w = _line_intersection(hull[(i - 1) % n], hull[i],
                                   hull[(i + 1) % n], hull[(i + 2) % n])
            if w is None:
                continue
            candidate = list(hull)
            candidate[i] = w
            del candidate[(i + 1) % n]
            if not contains_all(candidate, hull):
                continue
            # area of the triangle added by the merge
            a = hull[i] - w
            b = hull[(i + 1) % n] - w
            area = abs(a[0] * b[1] - a[1] * b[0]) / 2
            if best is None or area < best[0]:
                best = (area, i, w)
        if best is None:
            break
        _, i, w = best
        hull[i] = w
        del hull[(i + 1) % len(hull)]
    return np.array(hull)


def contains_all(poly, points):
    """True if every point lies inside (or on) the CCW polygon."""
    n = len(poly)
    for p in points:
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) < -1e-9:
                return False
    return True


def main():
    pts = collision_points(WAMV_SDF)
    exact = convex_hull(pts)
    hull = simplify_hull(exact, target=12)
    assert contains_all(hull, pts), 'simplified hull lost coverage'
    print(f'hull: {len(exact)} envelope -> {len(hull)} simplified vertices, '
          f'x [{hull[:,0].min():.2f},{hull[:,0].max():.2f}], '
          f'y [{hull[:,1].min():.2f},{hull[:,1].max():.2f}]')

    # Tiny outward allowance protects coverage when serialized decimal values
    # are parsed again. Both consumers receive exactly the same coordinates.
    center = hull.mean(axis=0)
    hull = center + (hull-center) * (1 + 1e-9)
    vert_lines = ',\n    '.join(
        '[{:.12f}, {:.12f}]'.format(x, y) for x, y in hull)

    OUT_YAML.write_text(f"""\
# DUNE training config for the WAM-V hull encoder.
# robot.vertices: conservative convex footprint of collision primitives in wamv.sdf,
# generated by gen_wamv_hull_yaml.py -- do not edit by hand; regenerate when
# the Gazebo model changes. Must stay identical to the `robot.vertices` in
# src/neupan_wamv/config/planner_usv3dof.yaml (the runtime G must equal the
# G the checkpoint was trained with).
robot:
  kinematics: 'diff'      # DUNE training consumes only the hull G/h, not dynamics
  vertices: [
    {vert_lines}
  ]
  name: "usv_wamv_hull_v2"

train:
  direct_train: true
  data_size: 100000
  # open-water environment, long lidar range: sample obstacle points within 50 m
  data_range: [-50.0, -50.0, 50.0, 50.0]
  batch_size: 256
  epoch: 5000
  valid_freq: 250
  save_freq: 500
  lr: 5e-5
  lr_decay: 0.5
  decay_freq: 1500
""")
    print(f'wrote {OUT_YAML}')
    print('Train and validate a matching checkpoint before updating planner vertices and checkpoint together.')


if __name__ == '__main__':
    main()
