#!/usr/bin/env python3
"""把 wamv.sdf 里所有 visual（网格与基本体）按 SDF pose 链与材质烘焙导出。
支持导出 .glb / .stl / .obj / .3mf（仅依赖 trimesh + pycollada + pillow，不依赖 Gazebo/ROS）。"""
import argparse
import io
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from trimesh.transformations import concatenate_matrices, euler_matrix, translation_matrix

REPO_DIR = Path(__file__).resolve().parent
DEFAULT_MODELS_DIR = REPO_DIR / "src" / "wamv_gz" / "models"
DEFAULT_SDF_PATH = DEFAULT_MODELS_DIR / "wamv" / "wamv.sdf"
DEFAULT_OUT_PATH = REPO_DIR / "wamv_full.glb"


def pose_to_matrix(text):
    """SDF pose 'x y z roll pitch yaw' -> 4x4 (extrinsic xyz = Rz@Ry@Rx)."""
    x, y, z, r, p, yw = (float(v) for v in text.split())
    return concatenate_matrices(
        translation_matrix((x, y, z)),
        euler_matrix(r, p, yw, "sxyz"),
    )


def read_asset(path):
    """读 COLLADA <unit meter> 和 <up_axis>。trimesh 默认忽略这两项。"""
    unit_m, up = 1.0, "Z_UP"
    try:
        with open(path, errors="ignore") as f:
            head = f.read(4000)
        m = re.search(r'<unit\s+[^>]*meter="([0-9.eE+-]+)"', head)
        if m:
            unit_m = float(m.group(1))
        m2 = re.search(r"<up_axis>(\w+)</up_axis>", head)
        if m2:
            up = m2.group(1)
    except Exception:
        pass
    return unit_m, up


def up_axis_to_z(up):
    """把 dae 的 up_axis 转到 Z_UP (SDF/ROS 约定)。"""
    if up == "Y_UP":
        return euler_matrix(np.pi / 2, 0, 0, "sxyz")  # +Y -> +Z
    if up == "X_UP":
        return euler_matrix(0, -np.pi / 2, 0, "sxyz")  # +X -> +Z
    return None


def resolve_uri(uri, models_dir):
    if uri.startswith("model://"):
        return os.path.join(models_dir, uri[len("model://"):])
    return uri


def load_dae_mesh(path):
    """加载 .dae 网格；若因 COLLADA 内部失效贴图引用导致空几何，剥离材质绑定后重载。"""
    try:
        mesh = trimesh.load(path, force="mesh", process=False)
        if mesh is not None and hasattr(mesh, "vertices") and len(mesh.vertices):
            return mesh
    except Exception:
        pass

    with open(path, encoding="utf-8", errors="ignore") as f:
        text = f.read()
    clean = re.sub(r"<bind_material>.*?</bind_material>", "", text, flags=re.S)
    clean = re.sub(r"<library_effects>.*?</library_effects>", "", clean, flags=re.S)
    clean = re.sub(r"<library_materials>.*?</library_materials>", "", clean, flags=re.S)
    mesh = trimesh.load(io.BytesIO(clean.encode("utf-8")), file_type="dae", force="mesh", process=False)
    if mesh is not None and hasattr(mesh, "vertices") and len(mesh.vertices):
        return mesh
    return None


def load_primitive_geometry(geom_el):
    """将 SDF 的 box / cylinder / sphere 图元转为 trimesh。"""
    box = geom_el.find("box")
    if box is not None:
        size = [float(v) for v in box.findtext("size").split()]
        return trimesh.creation.box(extents=size)
    cyl = geom_el.find("cylinder")
    if cyl is not None:
        radius = float(cyl.findtext("radius"))
        length = float(cyl.findtext("length"))
        return trimesh.creation.cylinder(radius=radius, height=length, sections=24)
    sph = geom_el.find("sphere")
    if sph is not None:
        radius = float(sph.findtext("radius"))
        return trimesh.creation.icosphere(subdivisions=2, radius=radius)
    return None


def apply_sdf_material(mesh, vis_el, models_dir):
    """把 SDF <material> 中的 diffuse 颜色或 PBR 贴图挂载到 mesh。"""
    mat_el = vis_el.find("material")
    if mat_el is None:
        return

    diffuse_text = mat_el.findtext("diffuse")
    base_color = None
    if diffuse_text:
        rgba = [float(v) for v in diffuse_text.split()]
        if len(rgba) == 3:
            rgba.append(1.0)
        base_color = np.clip(rgba[:4], 0.0, 1.0)

    pbr_metal = mat_el.find("./pbr/metal")
    albedo_img = normal_img = None
    if pbr_metal is not None:
        try:
            from PIL import Image
            albedo_uri = pbr_metal.findtext("albedo_map")
            if albedo_uri:
                albedo_path = resolve_uri(albedo_uri.strip(), models_dir)
                if os.path.exists(albedo_path):
                    albedo_img = Image.open(albedo_path).convert("RGBA")
            normal_uri = pbr_metal.findtext("normal_map")
            if normal_uri:
                normal_path = resolve_uri(normal_uri.strip(), models_dir)
                if os.path.exists(normal_path):
                    normal_img = Image.open(normal_path).convert("RGB")
        except Exception as exc:
            print(f"  [warn] PBR 贴图加载跳过: {exc}")

    uv = getattr(mesh.visual, "uv", None)
    has_uv = uv is not None and len(uv) == len(mesh.vertices)
    if albedo_img is not None and has_uv:
        material = trimesh.visual.material.PBRMaterial(
            baseColorTexture=albedo_img,
            normalTexture=normal_img,
            baseColorFactor=base_color if base_color is not None else [1.0, 1.0, 1.0, 1.0],
        )
        mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    elif base_color is not None:
        material = trimesh.visual.material.PBRMaterial(baseColorFactor=base_color)
        mesh.visual = trimesh.visual.TextureVisuals(material=material)


def build_scene(sdf_path, models_dir, scale_factor=1.0):
    models_dir = str(models_dir)
    tree = ET.parse(sdf_path)
    root = tree.getroot()
    model = root.find("model")
    model_name = model.get("name")
    print(f"model: {model_name}")

    links, joints, frames = {}, {}, {}
    for link in model.findall("link"):
        pe = link.find("pose")
        if pe is not None:
            rel = pe.get("relative_to") or model_name
            links[link.get("name")] = (pe.text, rel)
        else:
            links[link.get("name")] = ("0 0 0 0 0 0", model_name)
    for jt in model.findall("joint"):
        pe = jt.find("pose")
        parent = jt.findtext("parent")
        if pe is not None:
            rel = pe.get("relative_to") or parent
            joints[jt.get("name")] = (pe.text, rel)
        else:
            joints[jt.get("name")] = ("0 0 0 0 0 0", parent)
    for fr in model.findall("frame"):
        pe = fr.find("pose")
        attached = fr.get("attached_to") or model_name
        ptext = pe.text if pe is not None else "0 0 0 0 0 0"
        rel = (pe.get("relative_to") if pe is not None else None) or attached
        frames[fr.get("name")] = (ptext, rel, attached)

    cache = {}

    def resolve(name):
        if name in (None, "", "world", "__model__", model_name):
            return np.eye(4)
        if name in cache:
            return cache[name]
        if name in links:
            ptext, rel = links[name]
            mat = resolve(rel) @ pose_to_matrix(ptext)
        elif name in joints:
            ptext, rel = joints[name]
            mat = resolve(rel) @ pose_to_matrix(ptext)
        elif name in frames:
            ptext, rel, _ = frames[name]
            mat = resolve(rel) @ pose_to_matrix(ptext)
        else:
            print(f"  [warn] 未知 frame/ref: {name}, 当作 identity")
            mat = np.eye(4)
        cache[name] = mat
        return mat

    scene = trimesh.Scene()
    n_vis = 0
    n_mesh = 0
    for link in model.findall("link"):
        link_name = link.get("name")
        link_world = resolve(link_name)
        for vis in link.findall("visual"):
            geom_el = vis.find("geometry")
            if geom_el is None:
                continue
            vpe = vis.find("pose")
            if vpe is not None:
                vrel = vpe.get("relative_to") or link_name
                vmat = resolve(vrel) @ pose_to_matrix(vpe.text)
            else:
                vmat = link_world.copy()

            mesh_el = geom_el.find("mesh")
            n_vis += 1
            if mesh_el is not None:
                uri_el = mesh_el.find("uri")
                if uri_el is None:
                    continue
                path = resolve_uri(uri_el.text.strip(), models_dir)
                scale_el = mesh_el.find("scale")
                scale = [float(s) for s in scale_el.text.split()] if scale_el is not None else [1, 1, 1]
                if not os.path.exists(path):
                    print(f"  [warn] mesh 缺失: {path}")
                    continue
                unit_m, up = read_asset(path)
                mesh = load_dae_mesh(path)
                if mesh is None:
                    print(f"  [warn] 空几何,跳过: {os.path.basename(path)}")
                    continue
                mesh.apply_scale(unit_m)
                rot_up = up_axis_to_z(up)
                if rot_up is not None:
                    mesh.apply_transform(rot_up)
                mesh.apply_scale(scale)
                label = f"{os.path.basename(path)} (unit={unit_m}, up={up})"
            else:
                mesh = load_primitive_geometry(geom_el)
                if mesh is None:
                    continue
                label = "primitive"

            apply_sdf_material(mesh, vis, models_dir)
            mesh.apply_transform(vmat)
            if scale_factor != 1.0:
                mesh.apply_scale(scale_factor)
            mesh.metadata["source"] = f"{link_name}/{vis.get('name')}"
            scene.add_geometry(mesh, geom_name=f"{link_name}::{vis.get('name')}")
            n_mesh += 1
            print(f"  + {link_name}/{vis.get('name')}  <- {label}  ext={np.round(mesh.bounding_box.extents, 3)}")

    print(f"\nvisuals={n_vis}  geometries={n_mesh}")
    return scene


def export_scene(scene, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix.lower().lstrip(".")
    if ext == "stl":
        merged = trimesh.util.concatenate(list(scene.geometry.values()))
        merged.export(str(out_path), file_type="stl")
    else:
        scene.export(str(out_path), file_type=ext)
    sz = os.path.getsize(out_path)
    print(f"导出: {out_path}  ({sz / 1024:.1f} KB)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdf", type=Path, default=DEFAULT_SDF_PATH)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--scale", type=float, default=1.0,
                        help="Uniform geometry scale (e.g. 1000 for mm in SolidWorks STL)")
    args = parser.parse_args()

    scene = build_scene(args.sdf, args.models_dir, scale_factor=args.scale)
    export_scene(scene, args.out)
    print(f"scene bbox: {scene.bounds}")


if __name__ == "__main__":
    main()
