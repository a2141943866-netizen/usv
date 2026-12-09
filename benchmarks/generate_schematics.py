"""Generate crisp, zero-overlap 300 DPI Fig. 1 (Architecture) & Fig. 3 (Perception/COLREGs)
strictly aligned with the actual /home/lee/gazebo_pro codebase (ZH & EN).
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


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
        'font.size': 8.5,
        'axes.unicode_minus': False,
    })
    if lang == 'zh':
        plt.rcParams['font.sans-serif'] = [
            'Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'WenQuanYi Micro Hei', 'DejaVu Sans'
        ]
    else:
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']


def draw_box(ax, x, y, w, h, title, lines, edge='#1d4ed8', face='#eff6ff', title_color='#1e3a8a', lw=1.6, ls='-'):
    box = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.018',
        facecolor=face, edgecolor=edge, linewidth=lw, linestyle=ls, zorder=2
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h - 0.020, title, ha='center', va='top',
            fontsize=8.6, fontweight='bold', color=title_color, zorder=3)
    body = '\n'.join(lines)
    ax.text(x + 0.012, y + h - 0.072, body, ha='left', va='top',
            fontsize=7.3, color='#1e293b', linespacing=1.35, zorder=3)


def draw_arrow(ax, x0, y0, x1, y1, label='', color='#334155', lw=1.4, lx=None, ly=None):
    ax.annotate(
        '', xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle='-|>,head_width=0.28,head_length=0.45', color=color, lw=lw),
        zorder=5,
    )
    if label:
        mx = (x0 + x1) / 2 if lx is None else lx
        my = (y0 + y1) / 2 if ly is None else ly
        ax.text(mx, my, label, ha='center', va='center', fontsize=6.9, color=color,
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none', alpha=0.88),
                zorder=6)


def plot_fig1_architecture(out_dir, lang):
    zh = (lang == 'zh')
    fig, ax = plt.subplots(figsize=(15.5, 7.2))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis('off')

    # Column 1: Perception & Rules (x: 0.01..0.24)
    draw_box(
        ax, 0.015, 0.70, 0.23, 0.26,
        '① 桥区多源感知与健康检查' if zh else '1. Bridge Multi-Modal Perception',
        ([
            '• 16线 3D LiDAR (PointCloud2, 10 Hz)',
            '• 前视 RGB-D 相机 (30 Hz→10 Hz 节流)',
            '• HSV + YOLO26 双通道检测',
            '• 深度优先 (11×11中值) + 水面IPM回退',
            '• 空点云时间戳健康检查 (1s仿/2s墙钟)',
        ] if zh else [
            '• 16-Beam 3D LiDAR (PointCloud2, 10 Hz)',
            '• Front RGB-D Camera (30 Hz → 10 Hz)',
            '• HSV + YOLO26 Dual-Channel Detector',
            '• Depth-First (11×11 med) + Waterline IPM',
            '• Empty-Cloud Health Check (1s sim / 2s wall)',
        ]),
        edge='#2563eb', face='#eff6ff', title_color='#1e40af',
    )

    draw_box(
        ax, 0.015, 0.37, 0.23, 0.26,
        '② 3D净空滤波与时空记忆' if zh else '2. 3D Clearance Filter & Memory',
        ([
            '• SLERP 历史6-DOF位姿插值 (6 s窗口)',
            '• 世界高度带通滤波 z∈[0.15, 2.50] m',
            '  (剔除桥面主梁与水面杂波, 0.25 m网格)',
            '• 显式静态局部网格记忆 (20 m, 0.25 m)',
            '• 静态浮标圆盘支撑 (2r_obj + δ_pad)',
        ] if zh else [
            '• SLERP 6-DOF Pose Interpolation (6 s)',
            '• World-Z Bandpass z∈[0.15, 2.50] m',
            '  (Rejects Overhead Deck & Clutter)',
            '• Explicit Static Grid Memory (20 m, 0.25 m)',
            '• Static Buoy Disk Support (2r_obj + δ_pad)',
        ]),
        edge='#0284c7', face='#f0f9ff', title_color='#075985',
    )

    draw_box(
        ax, 0.015, 0.04, 0.23, 0.26,
        '③ 统一历元对齐与 COLREGs' if zh else '3. Epoch Alignment & COLREGs',
        ([
            '• 统一投影至本船里程计历元 (≤2.0 s)',
            '• 采集时刻顺序无关最近邻速度关联',
            '• 目标船物理包络圆盘 (r=2.205 m)',
            '• Rule 13/14/15 虚拟点云 + Rule 8(e)减速',
            '• Rule 14 右舷偏置与迟滞切换 (2m/3s)',
        ] if zh else [
            '• Own-Odom Epoch Projection (≤2.0 s)',
            '• Capture-Time Order-Invariant Assoc.',
            '• Target Physical Disk (r=2.205 m)',
            '• Rule 13/14/15 Virtual Pts + Rule 8(e)',
            '• Rule 14 Detour w/ 2m/3s Hysteresis',
        ]),
        edge='#16a34a', face='#f0fdf4', title_color='#166534',
    )

    # Column 2: Two-tier provenance selector (x: 0.28..0.46)
    draw_box(
        ax, 0.285, 0.24, 0.18, 0.52,
        '④ 两级溯源净空选点\n(select_by_clearance)' if zh else '4. Two-Tier Provenance\nSelector',
        ([
            '',
            '• DUNE预算 B=100, NRMP=10',
            '• 沿预测轨迹精确凸包净空:',
            '  signed_hull_dist - radii',
            '• 顺序无关字典序去重',
            '  (重合保留最大圆盘半径)',
            '• 每溯源组保底最高危代表点',
            '  (实体圆盘/规则环独立分组)',
            '• 75% 高危槽 + 25% 最远点',
            '  空间几何覆盖 (FPS)',
        ] if zh else [
            '',
            '• Budgets: DUNE=100, NRMP=10',
            '• Exact Trajectory Hull Risk:',
            '  signed_hull_dist - radii',
            '• Order-Invariant Lex Dedup',
            '  (Keeps Largest Disk Support)',
            '• Guaranteed Representative',
            '  per Provenance Group',
            '• 75% Risk Slots + 25% FPS',
            '  Spatial Coverage',
        ]),
        edge='#b45309', face='#fffbeb', title_color='#92400e',
    )

    # Column 3: PAN (DUNE + NRMP) dashed container (x: 0.505..0.775)
    pan_outer = patches.FancyBboxPatch(
        (0.505, 0.08), 0.27, 0.86, boxstyle='round,pad=0.0,rounding_size=0.018',
        facecolor='#faf5ff', edgecolor='#7c3aed', linewidth=1.8, linestyle='--', zorder=1
    )
    ax.add_patch(pan_outer)
    ax.text(0.64, 0.925,
            '⑤ 近端交替最小化深度展开网络 (PAN, K=2)' if zh else '5. Proximal Alternating Network (PAN, K=2)',
            ha='center', va='top', fontsize=8.8, fontweight='bold', color='#5b21b6', zorder=3)

    draw_box(
        ax, 0.52, 0.53, 0.24, 0.34,
        'DUNE 全尺寸船体神经距离编码器' if zh else 'DUNE Hull Distance Encoder',
        ([
            '• SDF解析10顶点保守凸包 Gp ≤ h',
            '• 6层串行MLP (LayerNorm-Tanh/ReLU)',
            '• 直接输出对偶乘子 μ_t ≥ 0 (无需在线QP)',
            '• 合成世界系分离法向 λ_t = -R_t G^T μ_t',
            '• 圆盘支撑修正 r_i ||λ_t||_2 + NRMP前缀选点',
        ] if zh else [
            '• SDF 10-Vertex Conservative Hull Gp ≤ h',
            '• 6-Layer MLP (LayerNorm-Tanh / ReLU)',
            '• Direct Dual Multipliers μ_t ≥ 0 (No QP)',
            '• World Separating Normal λ_t = -R_t G^T μ_t',
            '• Disk Support r_i ||λ_t||_2 + NRMP Prefix',
        ]),
        edge='#7c3aed', face='white', title_color='#6d28d9',
    )

    draw_box(
        ax, 0.52, 0.11, 0.24, 0.35,
        'NRMP 3-DOF 水动力学可微 SOCP' if zh else 'NRMP 3-DOF Hydrodynamic SOCP',
        ([
            '• 状态 s=[x,y,ψ,u,v,r]^T, 控制 u=[T_L,T_R]^T',
            '• 内嵌附加质量 M_A、质心偏移耦合 m_23',
            '  与 gazebo_legacy 科氏力 + 二次水阻',
            '• 软罚走廊 ρ_obs=400, 工程下界 d_min=0.35 m',
            '• 约束 |u|≤2.5 m/s, |r|≤0.8 rad/s,',
            '  推力 ±250 N, 斜率 ±500 N/s + 终点滞回增益',
        ] if zh else [
            '• State s=[x,y,ψ,u,v,r]^T, Ctrl u=[T_L,T_R]^T',
            '• Embedded M_A, COM Offset m_23,',
            '  gazebo_legacy Coriolis & Quadratic Drag',
            '• Soft Penalty ρ_obs=400, d_min=0.35 m',
            '• Bounds |u|≤2.5 m/s, |r|≤0.8 rad/s,',
            '  ±250 N, ±500 N/s + Terminal Hysteresis',
        ]),
        edge='#7c3aed', face='white', title_color='#6d28d9',
    )

    # Column 4: ThrustGuard & Gazebo Plant (x: 0.81..0.985)
    draw_box(
        ax, 0.81, 0.54, 0.175, 0.36,
        '⑥ 推力保护与闭环\n(ThrustGuard)' if zh else '6. Safety Guard\n(ThrustGuard)',
        ([
            '',
            '• 独立进程 20 Hz 稳态时钟',
            '• 双时钟租约:',
            '  仿真 0.5 s / 墙钟 2.0 s',
            '• 幅值硬限幅 ±250 N',
            '• 异常/断流零推力急停',
            '• 回传 /applied 锚定首步斜率',
        ] if zh else [
            '',
            '• Separate 20 Hz Steady Node',
            '• Dual-Clock Lease:',
            '  0.5 s Sim / 2.0 s Wall',
            '• Hard Clip ±250 N',
            '• Fail-Safe Zero Thrust',
            '• /applied Feedback Loop',
        ]),
        edge='#dc2626', face='#fef2f2', title_color='#991b1b',
    )

    draw_box(
        ax, 0.81, 0.11, 0.175, 0.35,
        '⑦ WAM-V 双体船\n(Gazebo Harmonic)' if zh else '7. WAM-V Catamaran\n(Gazebo Harmonic)',
        ([
            '',
            '• 1 ms ODE + 分级浮力',
            '• 水动力插件 + /ocean_current',
            '• 桥墩 / 主梁 / 浮标 / 动态船',
            '• 双尾桨差速推进 (臂长1.03m)',
            '• 实时 6-DOF 里程计反馈',
        ] if zh else [
            '',
            '• 1 ms ODE + Graded Buoyancy',
            '• Hydrodynamics + /ocean_current',
            '• Piers / Deck / Buoys / Vessels',
            '• Dual Thrusters (Arm 1.03 m)',
            '• Real-Time 6-DOF Odometry',
        ]),
        edge='#334155', face='#f1f5f9', title_color='#0f172a',
    )

    # Clean non-overlapping arrows
    draw_arrow(ax, 0.13, 0.70, 0.13, 0.63, '原始点云/图像' if zh else 'Raw Cloud/RGB-D', lx=0.13, ly=0.665)
    draw_arrow(ax, 0.245, 0.50, 0.285, 0.50, '世界系障碍' if zh else 'World Pts', lx=0.265, ly=0.538)
    # Orthogonal route from Box 3 to Box 4
    ax.plot([0.245, 0.265, 0.265], [0.17, 0.17, 0.34], color='#334155', lw=1.4, zorder=4)
    draw_arrow(ax, 0.265, 0.34, 0.285, 0.34, '', color='#334155')
    ax.text(0.265, 0.23, '虚拟点+速度' if zh else 'Rule Pts+Vel', ha='center', va='center', fontsize=6.9, color='#334155',
            bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.9), zorder=6)
    draw_arrow(ax, 0.465, 0.68, 0.52, 0.68, '精选点云\n(≤100)' if zh else 'Selected\n(≤100)', lx=0.492, ly=0.735)
    draw_arrow(ax, 0.60, 0.53, 0.60, 0.46, 'μ_t, λ_t', color='#7c3aed', lx=0.558, ly=0.495)
    draw_arrow(ax, 0.68, 0.46, 0.68, 0.53, '名义轨迹 s_t' if zh else 'Nominal s_t', color='#7c3aed', lx=0.732, ly=0.495)
    # Clean orthogonal route from Box 5 (NRMP) to Box 6 (ThrustGuard) through corridor x=0.79
    ax.plot([0.76, 0.792, 0.792], [0.28, 0.28, 0.72], color='#dc2626', lw=1.5, zorder=4)
    draw_arrow(ax, 0.792, 0.72, 0.81, 0.72, '', color='#dc2626')
    ax.text(0.792, 0.50, '[T_L, T_R]*', ha='center', va='center', fontsize=6.9, color='#dc2626',
            bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.92), zorder=6)
    draw_arrow(ax, 0.897, 0.54, 0.897, 0.46, '执行推力(N)' if zh else 'Thrust (N)', color='#dc2626', lx=0.946, ly=0.50)
    # Feedback line along bottom margin (clean orthogonal path, zero overlap!)
    ax.plot([0.897, 0.897, 0.64, 0.64], [0.11, 0.028, 0.028, 0.11], color='#475569', lw=1.4, zorder=4)
    draw_arrow(ax, 0.64, 0.05, 0.64, 0.11, '', color='#475569')
    ax.text(0.77, 0.032, '6-DOF 状态反馈 [x, y, ψ, u, v, r] 与 /applied 回传' if zh
            else '6-DOF State Feedback [x, y, ψ, u, v, r] & /applied Feedback',
            ha='center', va='bottom', fontsize=7.0, color='#334155',
            bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor='none', alpha=0.92))

    out_path = Path(out_dir) / 'fig1_system_architecture.png'
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print('Saved', out_path)


def plot_fig3_perception_and_colregs(out_dir, lang):
    zh = (lang == 'zh')
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.2, 4.9), constrained_layout=True)

    # (a) 3D Clearance Bandpass Filter + Waterline IPM Geometry
    ax0.axhspan(-1.8, 0.0, color='#bae6fd', alpha=0.45)
    ax0.axhline(0.0, color='#0284c7', lw=1.8, label='静水面 $z_{world}=0.0$ m' if zh else 'Water Plane $z_{world}=0.0$ m')
    ax0.axhspan(0.15, 2.50, color='#bbf7d0', alpha=0.35,
                label='有效通航净空带通层 $z\\in[0.15, 2.50]$ m' if zh else 'Clearance Bandpass $z\\in[0.15, 2.50]$ m')
    ax0.axhline(2.50, color='#15803d', ls='--', lw=1.2)
    ax0.axhline(0.15, color='#15803d', ls=':', lw=1.0)

    # USV silhouette
    ax0.add_patch(patches.Polygon([[-2.8, 0.0], [2.5, 0.0], [2.1, 0.65], [-2.5, 0.65]],
                                  facecolor='#2563eb', edgecolor='#1e3a8a', lw=1.2, zorder=4))
    ax0.plot([0.7, 0.7], [0.65, 1.8], color='k', lw=2.0, zorder=4)
    ax0.scatter([0.7], [1.8], c='#dc2626', s=55, zorder=5, label='16线 3D LiDAR (z=1.8 m, ±15°)' if zh else '16-Beam 3D LiDAR (z=1.8 m, ±15°)')
    ax0.scatter([0.75], [1.5], c='#15803d', marker='s', s=50, zorder=5, label='前视 RGB-D 相机 (z=1.5 m, 俯仰15°)' if zh else 'Front RGB-D Camera (z=1.5 m, 15° down)')

    # Low buoy
    ax0.add_patch(patches.Rectangle((11.2, -0.4), 0.6, 0.8, facecolor='#f97316', edgecolor='#9a3412', lw=1.2, zorder=4))
    ax0.text(11.5, 0.72, '矮浮标 (h=0.4 m)\n仅视觉可见' if zh else 'Low Buoy (h=0.4 m)\nVision-Only',
             ha='center', va='bottom', fontsize=7.6, color='#9a3412', fontweight='bold')

    # Pier & Overhead Bridge Deck
    ax0.add_patch(patches.Rectangle((22.0, -1.8), 6.0, 5.2, facecolor='#475569', edgecolor='#1e293b', lw=1.2, zorder=3))
    ax0.add_patch(patches.Rectangle((21.7, 3.4), 6.6, 1.2, facecolor='#64748b', edgecolor='#0f172a', lw=1.4, zorder=4))
    ax0.text(25.0, 1.0, '桥墩\n(Pier)' if zh else 'Bridge\nPier', ha='center', va='center', color='white', fontsize=8.5, fontweight='bold', zorder=5)
    ax0.text(25.0, 4.9, '桥梁上部箱梁 (梁底 z=3.4 m)\nz > 2.5 m 被带通滤波剔除' if zh
             else 'Overhead Box Girder (Soffit z=3.4 m)\nRejected by z > 2.5 m Bandpass',
             ha='center', va='bottom', fontsize=7.8, color='#0f172a', fontweight='bold')

    # Rays
    ax0.plot([0.7, 22.0], [1.8, 1.8], color='#dc2626', lw=1.6, label='水平激光束 (命中桥墩)' if zh else 'Horizontal LiDAR Beam (Hits Pier)')
    ax0.plot([0.7, 21.7], [1.8, 4.0], color='#dc2626', ls=':', lw=1.6,
             label='上倾/抬头激光束 (扫及主梁→被剔除)' if zh else 'Upper/Pitched Beam (Hits Deck → Filtered)')
    ax0.plot([0.75, 11.5], [1.5, 0.0], color='#15803d', ls='-.', lw=1.6,
             label='视觉深度/水线 IPM 射线测距' if zh else 'Vision Depth / Waterline IPM Ray')

    ax0.set_xlim(-4.0, 33.0)
    ax0.set_ylim(-1.8, 6.4)
    ax0.set_xlabel('世界系纵向距离 X (m)' if zh else 'World Longitudinal X (m)')
    ax0.set_ylabel('世界系高程 Z (m)' if zh else 'World Elevation Z (m)')
    ax0.set_title('(a) 桥区多源互补感知与 3D 净空带通滤波几何' if zh else '(a) Multi-Modal Perception & 3D Clearance Bandpass Geometry')
    ax0.legend(loc='upper left', framealpha=0.92, fontsize=7.2)

    # (b) Time-aligned COLREGs virtual field + Rule 14 starboard detour
    ax1.add_patch(patches.Rectangle((49.0, 4.0), 6.0, 8.0, facecolor='#475569', edgecolor='#1e293b', lw=1.2))
    ax1.add_patch(patches.Rectangle((49.0, -12.0), 6.0, 8.0, facecolor='#475569', edgecolor='#1e293b', lw=1.2))
    ax1.text(52.0, 8.0, '北桥墩' if zh else 'North\nPier', ha='center', va='center', color='white', fontsize=8.5, fontweight='bold')
    ax1.text(52.0, -8.0, '南桥墩' if zh else 'South\nPier', ha='center', va='center', color='white', fontsize=8.5, fontweight='bold')

    # Target vessel + delayed old pose + keep-clear ring + starboard lane divider + physical disk
    tx, ty = 26.0, 0.2
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    rx, ry = tx + 4.5 * np.cos(ang), ty + 4.5 * np.sin(ang)
    ax1.scatter(rx, ry, c='#9333ea', s=24, zorder=4, label='COLREGs 保护环点 (16点, R=4.5 m)' if zh else 'COLREGs Keep-Clear Ring (16 pts, R=4.5 m)')
    ax1.add_patch(patches.Circle((tx, ty), 2.205, facecolor='#fecaca', edgecolor='#dc2626', ls='--', lw=1.2, alpha=0.45,
                                 label='目标船实体包络圆盘 (r=2.205 m)' if zh else 'Target Physical Disk (r=2.205 m)'))
    lx = tx - np.linspace(1.0, 18.0, 14)
    ly = np.full_like(lx, ty - 1.5)
    ax1.scatter(lx, ly, c='#e11d48', marker='^', s=24, zorder=4, label='Rule 14 右舷分道虚拟点墙' if zh else 'Rule 14 Starboard Lane Divider')
    ax1.scatter([tx], [ty], c='#dc2626', marker='s', s=65, zorder=6, label='对遇目标船 (历元对齐 p+v·Δt)' if zh else 'Head-On Target (Epoch-Aligned p+v·Δt)')
    ax1.scatter([tx + 1.5], [ty], c='#dc2626', marker='x', s=60, zorder=6, label='未对齐延迟位置 (滞后 1.5 m)' if zh else 'Unaligned Stale Position (1.5 m Lag)')
    ax1.annotate('', xy=(tx - 4.0, ty), xytext=(tx, ty), arrowprops=dict(arrowstyle='->', color='#dc2626', lw=1.6))

    # Own ship & bent reference trajectory
    ax1.scatter([4.0], [0.0], c='#1d4ed8', s=75, zorder=6, label='本船 WAM-V' if zh else 'Own Ship (WAM-V)')
    ax1.annotate('', xy=(8.5, 0.0), xytext=(4.0, 0.0), arrowprops=dict(arrowstyle='->', color='#1d4ed8', lw=1.6))
    ax1.plot([4.0, 58.0], [0.0, 0.0], color='#94a3b8', ls='--', lw=1.2, label='原始直线参考路径' if zh else 'Original Straight Reference')
    xs_b = np.linspace(4.0, 58.0, 120)
    ys_b = -6.2 * np.exp(-((xs_b - 25.0) / 11.0) ** 2)
    ax1.plot(xs_b, ys_b, color='#15803d', lw=2.2, label='Rule 14 右舷偏置引导轨迹' if zh else 'Rule 14 Starboard Detour Trajectory')

    ax1.set_xlim(0.0, 60.0)
    ax1.set_ylim(-12.5, 12.5)
    ax1.set_xlabel('世界系 X (m)' if zh else 'World X (m)')
    ax1.set_ylabel('世界系 Y (m)' if zh else 'World Y (m)')
    ax1.set_title('(b) 桥区咽喉段历元对齐与 COLREGs 虚拟场' if zh else '(b) Bridge Throat Epoch-Aligned COLREGs Virtual Field')
    ax1.legend(loc='lower left', ncol=2, framealpha=0.92, fontsize=6.8)

    out_path = Path(out_dir) / 'fig3_perception_colregs.png'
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
    plot_fig1_architecture(args.out, args.lang)
    plot_fig3_perception_and_colregs(args.out, args.lang)


if __name__ == '__main__':
    main()
