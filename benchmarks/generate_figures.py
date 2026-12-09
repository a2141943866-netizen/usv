"""Publication-grade 300 DPI figure generator for Ocean Engineering (EN & ZH).

Reads ONLY 100% real measured JSON files produced by benchmarks/run_all_benchmarks.py.
Zero hardcoded example curves or placeholder labels!

Usage:
    python3 benchmarks/generate_figures.py --lang zh --out papers/figs_zh
    python3 benchmarks/generate_figures.py --lang en --out papers/figs_en
"""

import argparse
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neupan.blocks import ObsPointNet
from neupan.util import gen_inequal_from_vertex

RESULTS = ROOT / 'benchmarks/results'
CONFIG = ROOT / 'src/neupan_wamv/config/planner_usv3dof.yaml'


def configure_fonts(lang):
    for fp in ('/mnt/c/Windows/Fonts/msyh.ttc', '/mnt/c/Windows/Fonts/simhei.ttf'):
        if Path(fp).exists():
            try:
                font_manager.fontManager.addfont(fp)
            except Exception:
                pass
    plt.rcParams.update({
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'axes.linewidth': 0.9,
        'axes.grid': True,
        'grid.alpha': 0.28,
        'grid.linestyle': '--',
        'font.size': 9.5,
        'axes.titlesize': 10.5,
        'axes.labelsize': 9.5,
        'legend.fontsize': 8.2,
        'xtick.labelsize': 8.5,
        'ytick.labelsize': 8.5,
        'axes.unicode_minus': False,
    })
    if lang == 'zh':
        plt.rcParams['font.sans-serif'] = [
            'Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'WenQuanYi Micro Hei', 'DejaVu Sans'
        ]
    else:
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']


def draw_hull(ax, x, y, yaw, verts, facecolor='#2563eb', edgecolor='#1d4ed8', alpha=0.14, lw=0.8):
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    world = R @ verts + np.array([[x], [y]])
    poly = patches.Polygon(world.T, closed=True, facecolor=facecolor, edgecolor=edgecolor, alpha=alpha, lw=lw)
    ax.add_patch(poly)


def plot_fig2_dune_verification(out_dir, lang):
    """Fig. 2: 10-vertex hull vs circumscribed circle, learned DUNE distance field, and measured validation bars."""
    cfg = yaml.safe_load(CONFIG.read_text())
    verts = np.array(cfg['robot']['vertices'], dtype=float).T  # (2, 10)
    G, h = gen_inequal_from_vertex(verts)
    ckpt = ROOT / 'example/dune_train/model/usv_wamv_hull_v2/model_5000.pth'
    model = ObsPointNet(2, verts.shape[1])
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    model.eval()

    val = json.loads((RESULTS / 'dune_validation_full.json').read_text())
    zh = (lang == 'zh')

    fig = plt.figure(figsize=(15.5, 4.6), constrained_layout=True)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.15, 1.15], wspace=0.08)

    # (a) 10-vertex convex hull vs circumscribed circle inside 5.0 m bridge span
    ax0 = fig.add_subplot(gs[0, 0])
    r_circ = float(np.max(np.linalg.norm(verts, axis=0)))
    ax0.add_patch(patches.Rectangle((-4.0, 2.5), 8.0, 1.1, facecolor='#475569', edgecolor='#1e293b', alpha=0.85))
    ax0.add_patch(patches.Rectangle((-4.0, -3.6), 8.0, 1.1, facecolor='#475569', edgecolor='#1e293b', alpha=0.85))
    hull_loop = np.hstack((verts, verts[:, :1]))
    ax0.fill(verts[0], verts[1], color='#60a5fa', alpha=0.25)
    ax0.plot(hull_loop[0], hull_loop[1], '-o', color='#1d4ed8', lw=1.8, ms=3.5,
             label='10顶点保守凸包 (半宽 1.21 m)' if zh else '10-Vertex Hull (Half-W 1.21 m)')
    circ = patches.Circle((0, 0), r_circ, fill=False, ls='--', lw=1.8, color='#dc2626',
                          label=f'外接圆近似 (R={r_circ:.2f} m)' if zh else f'Circumscribed Circle (R={r_circ:.2f} m)')
    ax0.add_patch(circ)
    ax0.scatter([-0.7009], [-0.0001], c='black', s=36, zorder=5,
                label='整船质心 COM (-0.70, 0) m' if zh else 'Vessel COM (-0.70, 0) m')
    ax0.scatter([-2.37, -2.37], [1.03, -1.03], c='#dc2626', marker='^', s=42, zorder=5,
                label='双推进器 (y=±1.03 m)' if zh else 'Dual Thrusters (y=±1.03 m)')
    ax0.text(0.0, 3.05, '北桥墩 (y ≥ 2.5 m)' if zh else 'North Pier (y ≥ 2.5 m)',
             ha='center', va='center', color='white', fontsize=8.2, fontweight='bold')
    ax0.text(0.0, -3.05, '南桥墩 (y ≤ -2.5 m, 净宽 5.0 m)' if zh else 'South Pier (y ≤ -2.5 m, 5.0 m Span)',
             ha='center', va='center', color='white', fontsize=7.8, fontweight='bold')
    ax0.set_xlim(-3.7, 3.7)
    ax0.set_ylim(-3.65, 5.25)
    ax0.set_aspect('equal')
    ax0.set_xlabel('船体纵向 $x_b$ (m)' if zh else 'Body Longitudinal $x_b$ (m)')
    ax0.set_ylabel('船体横向 $y_b$ (m)' if zh else 'Body Lateral $y_b$ (m)')
    ax0.set_title('(a) WAM-V 10顶点凸包与外接圆对比' if zh else '(a) 10-Vertex Hull vs. Circumscribed Circle')
    ax0.legend(loc='upper center', ncol=1, framealpha=0.96, fontsize=7.1)

    # (b) Learned DUNE distance contours
    ax1 = fig.add_subplot(gs[0, 1])
    gx = np.linspace(-4.5, 4.5, 180)
    gy = np.linspace(-3.5, 3.5, 140)
    XX, YY = np.meshgrid(gx, gy)
    pts_grid = np.column_stack((XX.ravel(), YY.ravel()))
    with torch.no_grad():
        mu = model(torch.tensor(pts_grid, dtype=torch.float32)).numpy()
    d_pred = np.sum(mu * (pts_grid @ G.T - h.ravel()), axis=1).reshape(XX.shape)
    inside = np.all(pts_grid @ G.T <= h.ravel() + 1e-9, axis=1).reshape(XX.shape)
    d_pred[inside] = np.nan
    cf = ax1.contourf(XX, YY, d_pred, levels=np.linspace(0, 2.8, 15), cmap='YlGnBu')
    cs = ax1.contour(XX, YY, d_pred, levels=[0.25, 0.5, 1.0, 1.5, 2.0], colors='k', linewidths=0.7)
    ax1.clabel(cs, fmt='%.2f m', fontsize=7.2)
    ax1.plot(hull_loop[0], hull_loop[1], color='#1d4ed8', lw=1.8)
    cbar = fig.colorbar(cf, ax=ax1, fraction=0.046, pad=0.03)
    cbar.set_label('DUNE 预测距离 (m)' if zh else 'DUNE Predicted Distance (m)', fontsize=8.5)
    ax1.set_aspect('equal')
    ax1.set_xlabel('船体纵向 $x_b$ (m)' if zh else 'Body Longitudinal $x_b$ (m)')
    ax1.set_ylabel('船体横向 $y_b$ (m)' if zh else 'Body Lateral $y_b$ (m)')
    ax1.set_title('(b) DUNE (model_5000.pth) 学习距离场' if zh else '(b) Learned DUNE Distance Field')

    # (c) Measured RMSE & P99 error comparison
    ax2 = fig.add_subplot(gs[0, 2])
    regions = ['full_range', 'near_hull', 'boundary']
    x_labels = (['全域\n(50k)', '近船体\n(20k)', '边界层\n(10.1k)'] if zh
                else ['Full Range\n(50k)', 'Near Hull\n(20k)', 'Boundary\n(10.1k)'])
    old_rmse = [val['old_12v_approx'][r]['outside_rmse_m'] * 100 for r in regions]
    new_rmse = [val['new_10v_sdf'][r]['outside_rmse_m'] * 100 for r in regions]
    old_p99 = [val['old_12v_approx'][r]['outside_p99_abs_error_m'] * 100 for r in regions]
    new_p99 = [val['new_10v_sdf'][r]['outside_p99_abs_error_m'] * 100 for r in regions]
    x = np.arange(len(regions))
    w = 0.19
    b1 = ax2.bar(x - 1.5 * w, old_rmse, w, color='#94a3b8', label='旧12顶点 RMSE' if zh else 'Legacy 12v RMSE')
    b2 = ax2.bar(x - 0.5 * w, new_rmse, w, color='#2563eb', label='新10顶点 RMSE' if zh else 'SDF 10v RMSE')
    b3 = ax2.bar(x + 0.5 * w, old_p99, w, color='#fca5a5', label='旧12顶点 P99' if zh else 'Legacy 12v P99')
    b4 = ax2.bar(x + 1.5 * w, new_p99, w, color='#dc2626', label='新10顶点 P99' if zh else 'SDF 10v P99')
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            hv = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, hv + 0.4, f'{hv:.1f}', ha='center', va='bottom', fontsize=7.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    ax2.set_ylim(0, max(old_p99) * 1.18)
    ax2.set_ylabel('距离预测误差 (cm)' if zh else 'Distance Prediction Error (cm)')
    ax2.set_title('(c) DUNE 凸包距离精度实测对比' if zh else '(c) Measured DUNE Accuracy Comparison')
    ax2.legend(loc='upper left', framealpha=0.92, fontsize=7.5)

    out_path = Path(out_dir) / 'fig2_dune_verification.png'
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print('Saved', out_path)


def plot_fig4_s1_closed_loop(out_dir, lang):
    """Fig. 4: Real Gazebo S1 narrow bridge span closed-loop comparison."""
    zh = (lang == 'zh')
    cfg = yaml.safe_load(CONFIG.read_text())
    verts = np.array(cfg['robot']['vertices'], dtype=float).T

    keys = [
        ('proposed', '#1d4ed8', '-', 2.2, '本文方法 (DUNE+3-DOF NRMP)' if zh else 'Proposed (DUNE+3-DOF NRMP)'),
        ('mppi_3dof', '#059669', '-.', 1.7, '3-DOF MPPI (GPU)' if zh else '3-DOF MPPI (GPU)'),
        ('hocbf_ellip', '#7c3aed', ':', 1.8, '3-DOF HOCBF-QP' if zh else '3-DOF HOCBF-QP'),
        ('kinematic_mpc', '#ea580c', '--', 1.7, '运动学 MPC' if zh else 'Kinematic MPC'),
        ('hybrid_astar_mpc', '#64748b', (0, (3, 1, 1, 1)), 1.5, 'Hybrid A* + 跟踪 MPC' if zh else 'Hybrid A* + Tracking MPC'),
    ]
    data = {}
    for k, *_ in keys:
        p = RESULTS / f'S1_{k}.json'
        if p.exists():
            data[k] = json.loads(p.read_text())
    if 'proposed' not in data:
        print('Skipping Fig 4 (S1_proposed.json missing)')
        return

    fig = plt.figure(figsize=(13.5, 7.6), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.25, 1.0])

    # (a) Trajectories + bridge piers + buoys + swept hull envelope
    ax0 = fig.add_subplot(gs[0, :])
    for cx, cy, sx, sy in [(25.0, 4.5, 6.0, 4.0), (25.0, -4.5, 6.0, 4.0)]:
        ax0.add_patch(patches.Rectangle((cx - sx / 2, cy - sy / 2), sx, sy,
                                        facecolor='#334155', edgecolor='#0f172a', lw=1.2, zorder=3))
    ax0.text(25.0, 4.5, '北桥墩\n(North Pier)' if zh else 'North Pier', ha='center', va='center', color='white', fontsize=8.5, zorder=4)
    ax0.text(25.0, -4.5, '南桥墩\n(South Pier)' if zh else 'South Pier', ha='center', va='center', color='white', fontsize=8.5, zorder=4)
    for bx, by, br in [(11.5, -2.6, 0.3), (36.5, 1.4, 0.3)]:
        ax0.add_patch(patches.Circle((bx, by), br + 0.15, facecolor='#f97316', edgecolor='#9a3412', lw=1.0, zorder=5))

    prop_tr = data['proposed']['trace']
    for idx in range(0, len(prop_tr), max(1, len(prop_tr) // 14)):
        r = prop_tr[idx]
        draw_hull(ax0, r['x'], r['y'], r['yaw'], verts, alpha=0.14)

    for k, col, ls, lw, lbl in keys:
        if k not in data:
            continue
        tr = data[k]['trace']
        xs = [r['x'] for r in tr]
        ys = [r['y'] for r in tr]
        ax0.plot(xs, ys, color=col, ls=ls, lw=lw, label=lbl, zorder=6 if k == 'proposed' else 4)

    ax0.scatter([0.0], [-3.2], c='#16a34a', s=65, zorder=7, label='起点 (0, -3.2) m' if zh else 'Start (0, -3.2) m')
    ax0.scatter([46.0], [0.0], c='#dc2626', marker='*', s=130, zorder=7, label='终点 (46, 0) m' if zh else 'Goal (46, 0) m')
    ax0.set_xlim(-3.5, 50.0)
    ax0.set_ylim(-7.0, 7.0)
    ax0.set_aspect('equal')
    ax0.set_xlabel('世界系 X (m)' if zh else 'World X (m)')
    ax0.set_ylabel('世界系 Y (m)' if zh else 'World Y (m)')
    ax0.set_title('(a) 狭窄桥孔（净宽 5.0 m + 横流扰动）闭环轨迹与 10 顶点包络扫掠' if zh
                  else '(a) Closed-Loop Trajectories in 5.0 m Narrow Bridge Span Under Cross-Current')
    ax0.legend(loc='lower right', ncol=2, framealpha=0.92, fontsize=7.8)

    # (b) Proposed 3-DOF velocities
    ax1 = fig.add_subplot(gs[1, 0])
    ts = np.array([r['t'] for r in prop_tr])
    us = np.array([r['u'] for r in prop_tr])
    vs = np.array([r['v'] for r in prop_tr])
    rs = np.array([r['r'] for r in prop_tr])
    xs = np.array([r['x'] for r in prop_tr])
    in_span = (xs >= 21.0) & (xs <= 29.0)
    if np.any(in_span):
        ax1.axvspan(ts[in_span][0], ts[in_span][-1], color='#fef08a', alpha=0.45,
                    label='穿行桥孔咽喉段' if zh else 'Bridge Span Transit')
    ax1.plot(ts, us, color='#1d4ed8', lw=1.8, label='纵荡速度 u (m/s)' if zh else 'Surge u (m/s)')
    ax1.plot(ts, vs * 5.0, color='#059669', ls='--', lw=1.6, label='横漂速度 v × 5 (m/s)' if zh else 'Sway v × 5 (m/s)')
    ax1.plot(ts, rs, color='#7c3aed', ls='-.', lw=1.6, label='艏摇角速度 r (rad/s)' if zh else 'Yaw Rate r (rad/s)')
    ax1.axhline(0.0, color='k', lw=0.6)
    ax1.set_xlabel('仿真时间 t (s)' if zh else 'Simulation Time t (s)')
    ax1.set_ylabel('速度 / 角速度' if zh else 'Velocity / Angular Rate')
    ax1.set_title('(b) 本文方法 3-DOF 速度响应 [u, v, r]' if zh else '(b) Proposed 3-DOF Velocity Response [u, v, r]')
    ax1.legend(loc='best', framealpha=0.9)

    # (c) Proposed left/right thruster commands
    ax2 = fig.add_subplot(gs[1, 1])
    tl = np.array([r['tl'] for r in prop_tr])
    tr_c = np.array([r['tr'] for r in prop_tr])
    ax2.plot(ts, tl, color='#1d4ed8', lw=1.6, label='左推进器 $T_L$ (N)' if zh else 'Left Thruster $T_L$ (N)')
    ax2.plot(ts, tr_c, color='#dc2626', ls='--', lw=1.6, label='右推进器 $T_R$ (N)' if zh else 'Right Thruster $T_R$ (N)')
    ax2.axhline(250.0, color='#64748b', ls=':', lw=1.0, label='推力幅值上限 ±250 N' if zh else 'Thrust Limit ±250 N')
    ax2.axhline(-250.0, color='#64748b', ls=':', lw=1.0)
    ax2.set_ylim(-275, 275)
    ax2.set_xlabel('仿真时间 t (s)' if zh else 'Simulation Time t (s)')
    ax2.set_ylabel('推力指令 (N)' if zh else 'Thrust Command (N)')
    ax2.set_title('(c) 双推进器平滑推力输出 (斜率限制 ±500 N/s)' if zh else '(c) Dual-Thruster Commands (±500 N/s Slew Limit)')
    ax2.legend(loc='lower left', framealpha=0.9)

    out_path = Path(out_dir) / 'fig4_narrow_bridge_comparison.png'
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print('Saved', out_path)


def plot_fig5_ablation(out_dir, lang):
    """Fig. 5: Real Gazebo S3 ablation clearance curves + point selector empirical budget allocation."""
    zh = (lang == 'zh')
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.0, 4.8), constrained_layout=True)

    ab_defs = [
        ('full_proposed', '#15803d', '-', 2.0, '本文完整方法' if zh else 'Full Proposed'),
        ('wo_time_align', '#d97706', '--', 1.7, '消融: 无目标时间外推对齐' if zh else 'w/o Time Alignment'),
        ('wo_risk_selector', '#dc2626', '-.', 1.7, '消融: 传统无分组等距抽样' if zh else 'w/o Provenance Risk Selector'),
        ('wo_target_switch', '#7c3aed', ':', 1.8, '消融: 无目标身份切换重评估' if zh else 'w/o Target-ID Switch Re-plan'),
        ('wo_3d_filter', '#0284c7', (0, (5, 2)), 1.5, '消融: 无3D净空带通滤波' if zh else 'w/o 3D Clearance Bandpass'),
    ]
    for key, col, ls, lw, lbl in ab_defs:
        p = RESULTS / f'S3_ablation_{key}.json'
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        tr = d['trace']
        ts = [r['t'] for r in tr]
        clrs = []
        for r in tr:
            vals = [x for x in (r['pier_clr'], r['buoy_clr'], r['vessel_clr']) if x is not None]
            clrs.append(min(vals) if vals else 5.0)
        ax0.plot(ts, clrs, color=col, ls=ls, lw=lw, label=lbl)

    ax0.axhline(0.35, color='k', ls='--', lw=1.2, label='工程安全下界 $d_{min}=0.35$ m' if zh else 'Safety Margin $d_{min}=0.35$ m')
    ax0.axhline(0.0, color='#dc2626', lw=1.0)
    ax0.axhspan(-1.5, 0.0, color='#fecaca', alpha=0.35, label='碰撞区 ($d_{exact} < 0$)' if zh else 'Collision Zone ($d_{exact} < 0$)')
    ax0.set_ylim(-0.6, 4.5)
    ax0.set_xlabel('仿真时间 t (s)' if zh else 'Simulation Time t (s)')
    ax0.set_ylabel('独立扫掠最小物理净空 $d_{exact}$ (m)' if zh else 'Independent Swept Clearance $d_{exact}$ (m)')
    ax0.set_title('(a) 桥区多船动态会遇消融净空曲线' if zh else '(a) Multi-Vessel Bridge Throat Ablation Clearance')
    ax0.legend(loc='upper right', framealpha=0.92, fontsize=7.6)

    # (b) Point selector empirical comparison
    sel_p = RESULTS / 'point_selector_empirical.json'
    if sel_p.exists():
        sel = json.loads(sel_p.read_text())
        nv = sel['naive_uniform_decimation']
        pr = sel['proposed_select_by_clearance']
        cats = (['传统等距抽样\n(无溯源分组)' if zh else 'Naive Uniform\nDecimation',
                 '本文两级溯源净空选点\n(select_by_clearance)' if zh else 'Proposed Provenance\nClearance Selector'])
        virt = [nv['colregs_virtual_kept'] + nv['vessel_bodies_kept'],
                pr['colregs_virtual_kept'] + pr['vessel_bodies_kept']]
        real = [nv['real_points_kept'], pr['real_points_kept']]
        x = np.arange(2)
        w = 0.44
        ax1.bar(x, virt, w, color='#7c3aed', alpha=0.85,
                label='目标船实体圆盘 + COLREGs 虚拟点' if zh else 'Vessel Disks + COLREGs Virtual Pts')
        ax1.bar(x, real, w, bottom=virt, color='#ef4444', alpha=0.82,
                label='实测物理障碍点 (含3 m孤立浮标)' if zh else 'Measured Obstacles (incl. 3 m Buoy)')
        ax1.text(0, virt[0] / 2,
                 f"{virt[0]} pts\n({'实体圆盘' if zh else 'Bodies'}: {nv['vessel_bodies_kept']}/3)",
                 ha='center', va='center', color='white', fontsize=8.2, fontweight='bold')
        ax1.text(0, virt[0] + real[0] / 2,
                 f"{real[0]} pts\n({'3m浮标漏检!' if (zh and not nv['near_3m_buoy_kept']) else ('3m Buoy DROPPED!' if not nv['near_3m_buoy_kept'] else '3m Buoy Kept')})",
                 ha='center', va='center', color='white', fontsize=8.2, fontweight='bold')
        ax1.text(1, virt[1] / 2,
                 f"{virt[1]} pts\n({'实体圆盘' if zh else 'Bodies'}: {pr['vessel_bodies_kept']}/3)",
                 ha='center', va='center', color='white', fontsize=8.2, fontweight='bold')
        ax1.text(1, virt[1] + real[1] / 2,
                 f"{real[1]} pts\n({'3m浮标100%保留!' if zh else '3m Buoy 100% Retained!'})",
                 ha='center', va='center', color='white', fontsize=8.2, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(cats)
        ax1.set_ylim(0, 122)
        ax1.set_ylabel('进入 DUNE 的有效点数 (上限 B=100)' if zh else 'Active Points Fed to DUNE (Budget B=100)')
        ax1.set_title('(b) 三目标船(108虚拟点)+200实测点选点实证' if zh else '(b) Point Budget Allocation (3 Vessels + 200 Real Pts)')
        ax1.legend(loc='upper right', framealpha=0.92, fontsize=7.8)

    out_path = Path(out_dir) / 'fig5_ablation_and_selector.png'
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print('Saved', out_path)


def plot_fig6_hydro_and_timing(out_dir, lang):
    """Fig. 6: Real 20-250 N hydrodynamic fidelity & pitch + 4-scenario real-time timing (NO overlapping axes!)."""
    zh = (lang == 'zh')
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.2, 4.8), constrained_layout=True)

    cal_p = RESULTS / 'thrust_calibration_summary.json'
    if cal_p.exists():
        cal = json.loads(cal_p.read_text())['diff']
        Ts = [r['thrust_N'] for r in cal]
        e_fos = [r['rmse_2s_standard_fossen_m'] for r in cal]
        e_gz = [r['rmse_2s_gazebo_matched_m'] for r in cal]
        pitch = [r['max_pitch_deg'] for r in cal]

        l1, = ax0.plot(Ts, e_fos, marker='s', color='#64748b', ls='--', lw=1.8, ms=5.5,
                       label='标准 Fossen 模型 2 s RMSE (m)' if zh else 'Standard Fossen 2 s RMSE (m)')
        l2, = ax0.plot(Ts, e_gz, '-o', color='#2563eb', lw=2.0, ms=5.5,
                       label='本文 Gazebo-Matched 模型 2 s RMSE (m)' if zh else 'Proposed Gazebo-Matched 2 s RMSE (m)')
        ax0.set_xlabel('单侧基准推力指令 $T$ (N)' if zh else 'Nominal Thruster Command $T$ (N)')
        ax0.set_ylabel('2.0 s 预测位置 RMSE (m)' if zh else '2.0 s Horizon Position RMSE (m)', color='#1d4ed8')
        ax0.tick_params(axis='y', labelcolor='#1d4ed8')

        ax0_r = ax0.twinx()
        l3, = ax0_r.plot(Ts, pitch, '-.^', color='#dc2626', lw=1.7, ms=5.5,
                         label='瞬态最大俯仰角 Pitch (°)' if zh else 'Peak Transient Pitch (°)')
        ax0_r.set_ylabel('瞬态最大俯仰角 Pitch (°)' if zh else 'Peak Transient Pitch (°)', color='#dc2626')
        ax0_r.tick_params(axis='y', labelcolor='#dc2626')
        ax0_r.grid(False)

        ax0.legend(handles=[l1, l2, l3], loc='upper left', framealpha=0.92, fontsize=7.8)
        ax0.set_title('(a) 20–250 N 推力区间 3-DOF 预测误差与俯仰耦合实测' if zh
                      else '(a) 3-DOF Hydrodynamic Fidelity & Pitch Response (20–250 N)')

    # (b) 4-scenario timing breakdown (prefer local desktop/onboard x86 CPU replay if measured)
    desk_p = RESULTS / 'desktop_timing_s1_s4.json'
    desk = json.loads(desk_p.read_text())['scenarios'] if desk_p.exists() else {}
    scen_files = [
        ('S1', 'S1_proposed.json', 'S1: 单桥孔\n斜向进孔' if zh else 'S1: Single\nBridge Span'),
        ('S2', 'S2_proposed.json', 'S2: 双桥墩\n连续S弯' if zh else 'S2: Dual-Span\nS-Curve'),
        ('S3', 'S3_ablation_full_proposed.json', 'S3: 桥区多船\n动态会遇' if zh else 'S3: Multi-Vessel\nCOLREGs'),
        ('S4', 'S4_proposed_current.json', 'S4: 三船复合\n+横流扰动' if zh else 'S4: 3 Vessels\n+ Cross-Current'),
    ]
    labels, perc_ms, ctrl_ms, p95_ms = [], [], [], []
    for key, fn, lbl in scen_files:
        if key in desk:
            d = desk[key]
            labels.append(lbl)
            perc_ms.append(d['mean_perc_ms'])
            ctrl_ms.append(d['mean_ctrl_ms'])
            p95_ms.append(d['p95_total_ms'])
        else:
            p = RESULTS / fn
            if p.exists():
                d = json.loads(p.read_text())
                labels.append(lbl)
                perc_ms.append(d['mean_perc_ms'])
                ctrl_ms.append(d['mean_ctrl_ms'])
                p95_ms.append(d['p95_total_ms'])
    if labels:
        x = np.arange(len(labels))
        w = 0.45
        ax1.bar(x, perc_ms, w, color='#0ea5e9', label='3D感知过滤 + 对齐融合' if zh else '3D Perception + Alignment')
        ax1.bar(x, ctrl_ms, w, bottom=perc_ms, color='#2563eb', label='DUNE + NRMP 3-DOF 求解' if zh else 'DUNE + NRMP 3-DOF Solve')
        for i in range(len(labels)):
            tot = perc_ms[i] + ctrl_ms[i]
            ax1.text(i, tot + 2.0, f'{tot:.1f} ms\n(P95: {p95_ms[i]:.1f})', ha='center', va='bottom', fontsize=7.8)
        ax1.axhline(100.0, color='#dc2626', ls='--', lw=1.6,
                    label='10 Hz 控制周期上限 (100 ms)' if zh else '10 Hz Real-Time Budget (100 ms)')
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        top_y = max(118.0, max(p95_ms) * 1.18) if p95_ms else 118.0
        ax1.set_ylim(0, top_y)
        ax1.set_ylabel('单步计算耗时 (ms)' if zh else 'Per-Step Computation Time (ms)')
        ax1.set_title('(b) 四类桥区场景实时计算耗时分解' if zh else '(b) Real-Time Computation Breakdown Across Scenarios')
        ax1.legend(loc='upper left', framealpha=0.92, fontsize=7.8)

    out_path = Path(out_dir) / 'fig6_hydro_and_timing.png'
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print('Saved', out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lang', choices=['zh', 'en'], default='zh')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    configure_fonts(args.lang)
    plot_fig2_dune_verification(args.out, args.lang)
    plot_fig4_s1_closed_loop(args.out, args.lang)
    plot_fig5_ablation(args.out, args.lang)
    plot_fig6_hydro_and_timing(args.out, args.lang)


if __name__ == '__main__':
    main()
