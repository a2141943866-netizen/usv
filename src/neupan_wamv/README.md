# neupan_wamv

NeuPAN **3-DOF 动力学 MPC** 与 Gazebo WAM-V 无人艇的 ROS 2 桥接包。

## 架构

```
Gazebo (wamv_world)
  /wamv/sensors/front_lidar/scan  (LaserScan) ──┐
  /wamv/ground_truth/odometry    (Odometry) ────┼──► neupan_node (10 Hz)
                                                │     状态 [x,y,ψ,u,v,r]
                                                │     NeuPAN 3-DOF MPC
  /wamv/thrusters/left/thrust   (Float64, N) ◄──┤     直接输出左右推力
  /wamv/thrusters/right/thrust  (Float64, N) ◄──┘
                                                ▼
              RViz2: TF / LaserScan / 三条路径 / Marker / 2D Goal Pose
```

与原版 NeuPAN（diff/acker/omni 运动学）的区别：

- `kinematics: 'usv'`，状态 6 维 `[x, y, ψ, u, v, r]`，控制量为**左右推力对** `(T_l, T_r)`
- 模型为 Fossen 3-DOF（附加质量 + 二次水动力阻尼 + 科氏力），参数取自 `wamv.sdf`
  的 Hydrodynamics/Thruster 插件，MPC 内部做逐点线性化
- 参考速度跟踪作用在纵向速度状态 `u` 上；推力幅值/变化率为箱约束
- DUNE 网络只与船体凸包绑定，直接复用 `usv_diff_model` 检查点，无需重训

## 运行

```bash
cd ~/gazebo_pro
colcon build --packages-select neupan_wamv --symlink-install
source install/setup.bash
# 注意：neupan 及其依赖 (torch/cvxpy) 安装在 venv 中，
# 若系统 python 没有这些包，请先 source venv 或确保 PYTHONPATH 可见
ros2 launch neupan_wamv neupan_wamv.launch.py
```

在 RViz 中用 **2D Goal Pose** 点击目标点，船即出发（`require_goal:=true` 保证
未给目标前不动）。

## 离线验证（不开 Gazebo）

```bash
venv/bin/python example/wamv/test_usv3dof.py
```

闭环仿真：直线路径 + 路中障碍墙，校验避障、到达、单步求解 < 0.1 s。

## 调参指南（config/planner_usv3dof.yaml）

| 参数 | 作用 | 调整方向 |
|---|---|---|
| `ref_speed` | 巡航速度 | 大场景可加大；转弯画弧太大就减小 |
| `adjust.q_s` | 路径跟踪权重 | 跟踪松散→增大；避障让步不足→减小 |
| `adjust.p_u` | 速度跟踪权重 | 船速上不去→增大 |
| `adjust.eta / d_max / d_min` | 避障斥力与安全距离 | 擦边→增大 eta/d_min |
| `robot.max_thrust` | 规划用推力上限 | 响应慢→加大（物理上限 2353 N）；振荡→减小 |
| `robot.max_thrust_rate` | 推力变化率 | 控制抖动→减小 |
| `robot.w_thrust` | 推力正则 | bang-bang 控制→增大 |
| `robot.max_speed` | [u_max, r_max] 状态界 | 横荡漂移大→减小 r_max |
| `scan_downsample`（launch 参数） | 点云降采样 | 求解超时→增大 |

## 多模态感知（视觉 + 雷达融合）

2D 雷达扫描面在 z=1.8 m，低矮水面障碍（浮标等）是其盲区，由船艏相机补盲：

```
front camera (30Hz, 下视15°) ──► vision_detector (10Hz)
    HSV 阈值检测(Mock, 可替换 YOLO) → BBox 底边 → IPM 反投影水面
    └─► /wamv/perception/vision_obstacles (PointCloud2, base_link)
    └─► /wamv/perception/detection_image  (调试图像)
neupan_node: 雷达点(世界系) + 视觉点(转世界系) hstack 后喂 MPC
```

视觉节点关键参数（launch 中调整）：
- `hsv_lower/hsv_upper`：检测颜色阈值（默认橙色浮标）
- `min_range`(4m)/`max_range`(40m)：IPM 置信距离窗口；min_range 防止
  画面底部船艏自身结构投影成"跟着船走的幽灵障碍"
- `use_mock_bbox`：无检测时注入固定假框（链路自测用）
- `use_cv_bridge`：保持 false（见下）

融合参数（neupan_node）：`enable_vision_fusion`、`vision_timeout`(0.5s)。

替换为 YOLO 时只需改 `vision_detector_node.detect()`，返回同样的
`[(x,y,w,h), ...]` 即可，IPM 与融合层不用动。

世界中已放置 3 个低矮橙色测试浮标（(15,1)、(25,-4)、(35,3)，高 0.4m）。

## 已知注意事项

- 雷达 LaserScan 由 16 线 3D 雷达桥接而来，若水面波浪反射造成噪点，
  把 launch 中 `scan_range_max` 调小或增大 `collision_threshold` 容忍度；
  必要时可改订 PointCloud2 做高度滤波（接口已预留在 `scan_to_points`）。
- 雷达 TF 帧名 `wamv/base_link/lidar_wamv_sensor` 需与实际 LaserScan 的
  `frame_id` 一致，运行后用 `ros2 topic echo --once /wamv/sensors/front_lidar/scan | head`
  核对，不一致改 launch 里的 static TF 参数即可。
- 推力指令为牛顿（gz Thruster 插件力控模式），不是转速。
