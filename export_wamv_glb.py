#!/usr/bin/env python3
"""把 wamv.sdf 里所有 visual 的 mesh 按 SDF pose 链烘焙成一个 glb。
仅用 trimesh + pycollada,不依赖 Gazebo/ROS。"""
import os, sys, re, xml.etree.ElementTree as ET
import numpy as np
import trimesh
from trimesh.transformations import translation_matrix, euler_matrix, concatenate_matrices

MODELS_DIR = "/home/lee/gazebo_pro/src/wamv_gz/models"
SDF_PATH   = os.path.join(MODELS_DIR, "wamv", "wamv.sdf")
OUT_PATH   = "/home/lee/gazebo_pro/wamv_full.glb"

def pose_to_matrix(text):
    """SDF pose 'x y z roll pitch yaw' -> 4x4 (extrinsic xyz = Rz@Ry@Rx)."""
    v = [float(x) for x in text.split()]
    x, y, z, r, p, yw = v
    T = translation_matrix((x, y, z))
    R = euler_matrix(r, p, yw, 'sxyz')  # static/extrinsic xyz
    return concatenate_matrices(T, R)

def read_asset(path):
    """读 COLLADA <unit meter> 和 <up_axis>。trimesh 默认忽略这俩。"""
    unit_m, up = 1.0, 'Z_UP'
    try:
        with open(path, errors='ignore') as f:
            head = f.read(4000)
        m = re.search(r'<unit\s+meter="([0-9.eE+-]+)"', head)
        if m: unit_m = float(m.group(1))
        m2 = re.search(r'<up_axis>(\w+)</up_axis>', head)
        if m2: up = m2.group(1)
    except Exception:
        pass
    return unit_m, up

def up_axis_to_z(up):
    """把 dae 的 up_axis 转到 Z_UP(SDF/ROS 约定)。"""
    if up == 'Y_UP':
        return euler_matrix(np.pi/2, 0, 0, 'sxyz')   # +Y -> +Z
    if up == 'X_UP':
        return euler_matrix(0, np.pi/2, 0, 'sxyz')   # +X -> +Z
    return None

def resolve_uri(uri):
    # model://X/... -> MODELS_DIR/X/...
    if uri.startswith('model://'):
        return os.path.join(MODELS_DIR, uri[len('model://'):])
    return uri

def main():
    tree = ET.parse(SDF_PATH); root = tree.getroot()
    model = root.find('model')
    model_name = model.get('name')
    print(f"model: {model_name}")

    # 收集 link / joint / frame 的 pose 与 relative_to
    links, joints, frames = {}, {}, {}
    for link in model.findall('link'):
        pe = link.find('pose')
        if pe is not None:
            rel = pe.get('relative_to') or model_name  # link 默认 relative_to model
            links[link.get('name')] = (pe.text, rel)
        else:
            links[link.get('name')] = ('0 0 0 0 0 0', model_name)
    for jt in model.findall('joint'):
        pe = jt.find('pose')
        parent = jt.findtext('parent')
        if pe is not None:
            rel = pe.get('relative_to') or parent
            joints[jt.get('name')] = (pe.text, rel)
        else:
            joints[jt.get('name')] = ('0 0 0 0 0 0', parent)
    for fr in model.findall('frame'):
        pe = fr.find('pose')
        attached = fr.get('attached_to') or model_name
        ptext = pe.text if pe is not None else '0 0 0 0 0 0'
        # frame pose 默认 relative_to attached_to
        rel = pe.get('relative_to') if pe is not None else attached
        frames[fr.get('name')] = (ptext, rel, attached)

    cache = {}
    def resolve(name):
        if name in (None, '', 'world', '__model__', model_name):
            return np.eye(4)
        if name in cache:
            return cache[name]
        if name in links:
            ptext, rel = links[name]
            M = resolve(rel) @ pose_to_matrix(ptext)
        elif name in joints:
            ptext, rel = joints[name]
            M = resolve(rel) @ pose_to_matrix(ptext)
        elif name in frames:
            ptext, rel, attached = frames[name]
            M = resolve(rel) @ pose_to_matrix(ptext)
        else:
            print(f"  [warn] 未知 frame/ref: {name}, 当作 identity")
            M = np.eye(4)
        cache[name] = M
        return M

    # 打印各 link world pose 做 sanity check
    print("-- resolved link poses (translation) --")
    for n in links:
        t = resolve(n)[:3, 3]
        print(f"   {n:30s} {t}")

    # 遍历 visual,组装 scene
    scene = trimesh.Scene()
    n_vis = 0; n_mesh = 0
    for link in model.findall('link'):
        link_name = link.get('name')
        link_world = resolve(link_name)
        for vis in link.findall('visual'):
            mesh_el = vis.find('.//mesh')
            if mesh_el is None:
                continue  # 跳过非 mesh visual
            uri_el = mesh_el.find('uri')
            if uri_el is None:
                continue
            uri = uri_el.text.strip()
            path = resolve_uri(uri)
            # visual pose: 默认 relative_to 所属 link
            vpe = vis.find('pose')
            if vpe is not None:
                vrel = vpe.get('relative_to') or link_name
                vM = resolve(vrel) @ pose_to_matrix(vpe.text)
            else:
                vM = link_world.copy()
            # scale
            scale_el = mesh_el.find('scale')
            scale = [float(s) for s in scale_el.text.split()] if scale_el is not None else [1,1,1]
            n_vis += 1
            if not os.path.exists(path):
                print(f"  [warn] mesh 缺失: {path}")
                continue
            unit_m, up = read_asset(path)
            # force='mesh' 应用 dae scene graph;顶点保持 dae unit 数值,故再乘 unit meter
            try:
                m = trimesh.load(path, force='mesh', process=False)
            except Exception as e:
                print(f"  [warn] 加载失败 {path}: {e}")
                continue
            if m is None or not hasattr(m, 'vertices') or not len(m.vertices):
                print(f"  [warn] 空几何,跳过: {os.path.basename(path)}")
                continue
            m.apply_scale(unit_m)                       # COLLADA <unit>
            if up == 'Y_UP':                            # Y_UP -> Z_UP(仅当 Y 维最长)
                ext = m.bounding_box.extents
                if ext[1] > ext[2]:
                    m.apply_transform(euler_matrix(np.pi/2, 0, 0, 'sxyz'))
            m.apply_scale(scale)                        # visual <scale>
            m.apply_transform(vM)                       # visual world pose
            m.metadata['source'] = f"{link_name}/{vis.get('name')}"
            scene.add_geometry(m, geom_name=f"{link_name}::{vis.get('name')}")
            n_mesh += 1
            print(f"  + {link_name}/{vis.get('name')}  <- {os.path.basename(path)}"
                  f"  (unit={unit_m}, up={up}, ext={np.round(m.bounding_box.extents,3)})")

    print(f"\nvisuals={n_vis}  geometries={n_mesh}")
    # 居中并导出
    scene.export(OUT_PATH, file_type='glb')
    sz = os.path.getsize(OUT_PATH)
    print(f"导出: {OUT_PATH}  ({sz/1024:.1f} KB)")
    print(f"scene bbox: {scene.bounds}")

if __name__ == '__main__':
    main()
