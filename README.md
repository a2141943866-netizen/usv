# NeuPAN WAM-V — 基于 MPC 的无人艇自主导航与避障系统

[![ROS 2](https://img.shields.io/badge/ROS_2-Humble-blue)](https://docs.ros.org/en/humble/)
[![Gazebo](https://img.shields.io/badge/Gazebo-Ionic-orange)](https://gazebosim.org/)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-GPLv3-green.svg)](LICENSE)

基于 **NeuPAN**（Neural Proximal Alternating minimization Network）算法的无人水面艇（USV）自主导航系统，在 Gazebo 仿真环境中使用 **WAM-V**（Wave Adaptive Modular Vessel）模型进行 3 自由度动力学 MPC 规划，集成多模态感知与 COLREGs 国际海上避碰规则。

---

## 项目概览

本系统实现了从感知到控制的完整端到端自主导航管线：

```
┌─────────────────────────────────────────────────────────────┐
│                    Gazebo 仿真环境                            │
│  ┌──────────┐  ┌──────────┐  ┌─────────────┐               │
│  │ LiDAR    │  │ Camera   │  │ Odometry    │               │
│  │ (16线3D) │  │ (前视RGBD)│  │ (真实位姿)  │               │
│  └────┬─────┘  └────┬─────┘  └──────┬──────┘               │
│       │              │               │                       │
│       ▼              ▼               ▼                       │
│  ┌─────────────────────────────────────────┐                │
│  │          NeuPAN 3-DOF MPC Planner        │                │
│  │  • 障碍物点云融合 (LiDAR + Vision)       │                │
│  │  • COLREGs 虚拟障碍点插入                │                │
│  │  • DUNE 网络预测安全走廊                 │                │
│  │  • NRMP 凸优化求解轨迹                   │                │
│  │  • 直接输出左右推进器推力 (N)            │                │
│  └────────────────┬────────────────────────┘                │
│                   ▼                                          │
│  ┌─────────────────────────────────────┐                    │
│  │  Thrusters (左/右推力, N) → USV运动  │                    │
│  └─────────────────────────────────────┘                    │
│                                                              │
│  RViz2: TF / LaserScan / 路径 / Marker / 2D Goal Pose      │
└─────────────────────────────────────────────────────────────┘
```

### 核心特性

- **3-DOF 动力学 MPC**：基于 Fossen 模型的 6 维状态 `[x, y, ψ, u, v, r]`，控制量为左右推进器推力对 `(T_l, T_r)`，支持附加质量、二次水动力阻尼、科氏力
- **端到端避障**：DUNE（Deep Unfolding NEtwork）+ NRMP（Non-convex Risk-aware Motion Primitive）交替优化
- **多模态感知融合**：LiDAR 点云 + 视觉目标检测（HSV 颜色阈值 + YOLO26），通过 IPM（逆透视映射）将视觉检测投影到水面平面
- **COLREGs 合规**：国际海上避碰规则（规则 13/14/15）作为虚拟障碍点注入，不做控制覆盖，保持端到端特性
- **实时可视化**：RViz2 显示规划轨迹、障碍物点云、DUNE/NRMP 中间结果

---

## 目录结构

```
gazebo_pro/
├── neupan/                         # NeuPAN 核心算法库
│   ├── neupan.py                   # 主规划器类 (435 行)
│   ├── blocks/                     # 规划模块
│   │   ├── pan.py                  # PAN 交替优化框架
│   │   ├── dune.py                 # DUNE 深度展开网络
│   │   ├── dune_train.py           # DUNE 训练逻辑
│   │   ├── nrmp.py                 # NRMP 凸优化求解器
│   │   ├── initial_path.py         # 初始参考路径生成
│   │   └── obs_point_net.py        # 障碍点处理网络
│   ├── robot/                      # 机器人运动学/动力学模型
│   │   └── robot.py                # diff/acker/omni/usv 模型
│   ├── configuration/              # 配置加载与参数管理
│   └── util/                       # 工具函数
│
├── src/
│   ├── neupan_wamv/                # ROS 2 桥接包
│   │   ├── neupan_wamv/
│   │   │   ├── neupan_node.py      # MPC 规划器节点 (~440 行)
│   │   │   ├── vision_detector_node.py  # 视觉检测节点 (~440 行)
│   │   │   └── colregs.py          # COLREGs 避碰规则层 (~240 行)
│   │   ├── launch/                 # ROS 2 启动文件
│   │   ├── config/                 # 规划器配置文件
│   │   ├── models/                 # YOLO26 模型权重
│   │   ├── rviz/                   # RViz 配置文件
│   │   └── package.xml / setup.py  # 包元数据
│   │
│   └── wamv_gz/                    # Gazebo 仿真启动包
│       └── launch/
│
├── example/                        # 示例与评估
│   ├── dune_train/                 # DUNE 网络训练
│   ├── dyna_obs/                   # 动态障碍物评估
│   ├── wamv/                       # USV 3-DOF 离线测试
│   └── run_exp.py                  # 通用实验运行脚本
│
├── pyproject.toml                  # Python 项目配置
├── requirements.txt                # Python 依赖
└── .gitignore
```

---

## 环境要求

### 系统依赖

| 组件 | 版本要求 |
|------|---------|
| **Ubuntu** | 24.04 (Noble Numbat) |
| **ROS 2** | Humble / Jazzy |
| **Gazebo** | Ionic (Gazebo Sim) |
| **Python** | ≥ 3.10 |
| **CUDA** | 可选（推荐用于 DUNE 训练） |

### Python 依赖

核心规划与优化：

```
torch >= 2.1.0          # 深度学习框架（DUNE 网络）
cvxpy / cvxpylayers     # 凸优化求解及可微层
ecos                     # SOCP 求解器
scipy <= 1.13.0         # 科学计算
numpy >= 1.26.0         # 矩阵运算
```

控制与仿真：

```
gctl == 1.2             # 几何控制库
ir-sim >= 2.4.0         # 2D 仿真引擎（离线验证）
scikit-learn            # 机器学习工具
pyyaml / rich           # 配置与终端美化
```

ROS 2 节点额外依赖：

```
rclpy, std_msgs, sensor_msgs, nav_msgs
geometry_msgs, visualization_msgs, tf2_ros
sensor_msgs_py, cv_bridge（可选）, opencv-python
ultralytics（YOLO26 通道）
```

---

## 快速开始

### 1. 克隆与安装

```bash
# 克隆仓库
cd ~/gazebo_pro

# 创建并激活虚拟环境（含系统 site-packages 以便找到 ROS 2 包）
python3 -m venv venv --system-site-packages
source venv/bin/activate

# 安装 NeuPAN 核心库
pip install -e .

# 安装 ROS 2 节点额外依赖
pip install ultralytics opencv-python sensor_msgs_py
```

### 2. 构建 ROS 2 工作空间

```bash
cd ~/gazebo_pro
colcon build --packages-select neupan_wamv --symlink-install
source install/setup.bash
```

### 3. DUNE 模型训练（可选，已提供预训练权重）

```bash
cd ~/gazebo_pro/example/dune_train
PYTHONPATH=/home/lee/gazebo_pro venv/bin/python dune_train_diff.py
```

预训练模型位于 `example/dune_train/model/usv_diff_model/model_5000.pth`。

### 4. 启动完整仿真

```bash
cd ~/gazebo_pro
source install/setup.bash
ros2 launch neupan_wamv neupan_wamv.launch.py
```

在 RViz 中使用 **2D Goal Pose** 工具点击目标位置，USV 将自动规划并导航。

### 5. 离线验证（不开 Gazebo）

```bash
venv/bin/python example/wamv/test_usv3dof.py
```

### 6. 通用实验运行

```bash
# 示例：多边形环境差速模型
venv/bin/python example/run_exp.py -e polygon_robot -d diff

# 示例：动态障碍物环境
venv/bin/python example/run_exp.py -e dyna_obs -d diff -v  # -v 使用点速度

# 示例：保存动画
venv/bin/python example/run_exp.py -e corridor -d diff -a
```

---

## 核心算法

### NeuPAN — Proximal Alternating minimization Network

NeuPAN 将非凸避障轨迹优化分解为两个交替求解的子问题：

1. **DUNE（安全走廊生成）**：轻量级深度展开网络，预测每个预测步的局部安全凸可行域
2. **NRMP（轨迹优化）**：在线性化运动学约束下，在 DUNE 生成的走廊内求解 SOCP（二阶锥规划）

```
循环 (每个控制周期):
  ┌─► 获取状态 + 点云
  │
  ├─► DUNE: 点云 → 安全走廊 (≤ 5ms)
  │
  ├─► NRMP: ECOS SOCP 求解器 → 最优轨迹 (≤ 50ms)
  │
  └─► 输出首步推力 → 发送至 Gazebo
```

**关键参数**（见 `src/neupan_wamv/config/planner_usv3dof.yaml`）：

| 参数 | 含义 | 推荐范围 |
|------|------|---------|
| `receding` | 预测视野步数 | 10–20 |
| `ref_speed` | 巡航参考速度 (m/s) | 1.0–3.0 |
| `adjust.q_s` | 路径跟踪权重 | 0.5–2.0 |
| `adjust.d_max` | 期望净空距离 (m) | 1.0–3.0 |
| `adjust.eta` | 避障斥力系数 | 5.0–20.0 |
| `robot.max_thrust` | 推力上限 (N) | 300–800 |

---

## 多模态感知

### 视觉 + LiDAR 融合

2D LiDAR 扫描面位于 z=1.8m，低矮水面障碍（浮标等）是其盲区，由船艏相机补盲：

```
Front Camera (30Hz, 下视 15°) → vision_detector (10Hz)
  ├─ HSV 颜色阈值检测 → 橙色浮标等
  ├─ YOLO26 COCO 检测 → boat (ID=8) 等
  └─ BBox → IPM 反投影水面 → PointCloud2 (base_link)

neupan_node: LiDAR 点云 + 视觉点云 → hstack → 进入 MPC 规划
```

### COLREGs 自动避碰

实现国际海上避碰规则（规则 13/14/15）的自主合规：

- **规则 13 追越**：在本船追越他船时产生"禁止横穿船首"障碍壁
- **规则 14 对遇**：在左舷产生星形偏置群，引导本船向右转向（左舷对左舷通过）
- **规则 15 交叉相遇**：他船在本船右舷时，本船为让路船，产生"禁止横穿"障碍壁

设计原则：**COLREGs 不打破端到端特性**——规则转化为虚拟障碍点注入点云，NeuPAN 在优化过程中自然地遵守规则。

---

## ROS 2 话题接口

### neupan_node — 主要话题

| 话题 | 类型 | 方向 | 说明 |
|------|------|------|------|
| `/wamv/ground_truth/odometry` | `nav_msgs/Odometry` | 订阅 | 6 自由度真实位姿 |
| `/wamv/sensors/front_lidar/scan` | `sensor_msgs/LaserScan` | 订阅 | LiDAR 扫描数据 |
| `/goal_pose` | `geometry_msgs/PoseStamped` | 订阅 | RViz 2D 目标点 |
| `/wamv/perception/vision_obstacles` | `sensor_msgs/PointCloud2` | 订阅 | 视觉检测障碍点 |
| `/wamv/thrusters/left/thrust` | `std_msgs/Float64` | 发布 | 左推进器推力 (N) |
| `/wamv/thrusters/right/thrust` | `std_msgs/Float64` | 发布 | 右推进器推力 (N) |
| `/neupan/ref_trajectory` | `nav_msgs/Path` | 发布 | 参考轨迹（可视化） |
| `/neupan/opt_trajectory` | `nav_msgs/Path` | 发布 | 最优轨迹（可视化） |
| `/neupan/markers` | `visualization_msgs/MarkerArray` | 发布 | 点云标记（可视化） |

### vision_detector_node — 视觉检测话题

| 话题 | 类型 | 方向 | 说明 |
|------|------|------|------|
| `/wamv/sensors/camera/front/image` | `sensor_msgs/Image` | 订阅 | 船艏相机图像 |
| `/wamv/sensors/camera/front/camera_info` | `sensor_msgs/CameraInfo` | 订阅 | 相机内参 |
| `/wamv/sensors/camera/front/depth` | `sensor_msgs/Image` | 订阅 | 深度图（RGBD 测距） |
| `/wamv/perception/vision_obstacles` | `sensor_msgs/PointCloud2` | 发布 | 障碍物点云（base_link） |
| `/wamv/perception/detection_image` | `sensor_msgs/Image` | 发布 | 检测调试图像 |

---

## 评估

运行批量随机环境评估：

```bash
cd ~/gazebo_pro/example/dyna_obs/diff
PYTHONPATH=/home/lee/gazebo_pro venv/bin/python eval_neupan.py \
    --env_file env.yaml \
    --planner_file planner.yaml \
    --total_steps 20000 \
    --max_steps 2000
```

评估指标：
- **成功率** (Success Rate)：到达目标的回合比例
- **碰撞率** (Collision Rate)：与障碍物碰撞的回合比例
- **超时率** (Timeout Rate)：超时未到达的回合比例
- **平均航行时间** (Avg Nav Time)

---

## 已知注意事项

1. **LiDAR 噪点**：16 线 3D LiDAR 受水面波浪反射影响可能产生噪点，建议调整 launch 中 `scan_range_max` 减小范围或进行高度滤波
2. **推力单位**：推力指令为**牛顿 (N)**，对应 Gazebo Thruster 插件的力控模式，不是转速
3. **cv_bridge 兼容性**：ROS 2 系统包中的 `cv_bridge` 编译链接系统 numpy 1.x，在 venv numpy 2.x 下可能崩溃，默认使用手动 numpy 解码器
4. **世界重置检测**：ROS 节点内置 Gazebo 世界重置检测，在模拟时间跳回时会清空目标并停止船只

---

## 许可证

本项目采用 [GPL-3.0-only](LICENSE) 许可证。

NeuPAN 核心算法版权 © 2025 Ruihua Han (hanrh@connect.hku.hk)，基于其 [原始仓库](https://github.com/hanruihua/neupan) 开发。

ROS 2 桥接包（`neupan_wamv`）由 lee (a2141943866@gmail.com) 维护。

---

## 致谢

- **NeuPAN** 算法由 Ruihua Han（香港大学）开发
- **WAM-V** USV 模型由 [vrx](https://github.com/osrf/vrx) (Virtual RobotX) 项目提供
- **Gazebo** 仿真引擎由 Open Robotics 维护
- **ROS 2** 机器人中间件由 Open Robotics 社区维护
