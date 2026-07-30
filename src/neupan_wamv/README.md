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
- DUNE 网络只与船体凸包绑定；检查点 `usv_wamv_model` 按 `wamv.sdf` 碰撞体
  的精确凸包重新训练（`example/dune_train/gen_wamv_hull_yaml.py` 生成 12 顶点
  凸包 → `usv_wamv_model.py` 训练），训练与运行时的 `robot.vertices` 必须一致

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

2D 雷达扫描面在 z=1.8 m。世界中有两类静态障碍：3 个红色高立柱
（(17,-3)、(26,3)、(50,-2.5)，顶 2.5m）激光可见；3 个低矮橙色浮标
（(12,2.5)、(30,-3)、(44,2.5)，高 0.4m）刻意低于扫描面，是激光盲区障碍，
由船艏相机补盲：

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

融合参数（neupan_node）：`enable_vision_fusion`、`vision_memory`(5s，世界系
静态障碍记忆时长；调小可减少误检点的驻留，调大更耐视场丢失)。

替换为 YOLO 时只需改 `vision_detector_node.detect()`，返回同样的
`[(x,y,w,h), ...]` 即可，IPM 与融合层不用动。

浮标刻意保持激光不可见（模拟纯视觉感知目标）；机动过程中浮标会短暂
离开相机视场，融合层用 `vision_memory` 把视觉障碍点在世界系中缓存
数秒，避免规划器在转向中途遗忘障碍。

## COLREGs 动态避碰

世界中的 `target_vessel_1`（蓝壳白上层建筑，默认 (35,-49) 朝北以 1.0 m/s
横穿本船航线，构成 Rule 15 交叉相遇）由 VelocityControl 驱动，经
`/target_vessel_1/odometry` 广播真值。COLREGs 层
（`colregs.py` + 节点内的规则动作）分三部分：

- **机动由参考路径完成**（Rule 14 对遇）：锁存后节点把参考路径弯向右舷
  （三航点：近端转向点 → 目标船侧移 7m 的车道点 → 目标点，`_bend_path_starboard`）。
  侧移在到达目标船邻域之前就完成，跟踪与避让同向，不会互相打架。
  Rule 8(e)：遭遇期间参考速度降为 `colregs_slow_speed`(1.0 m/s)，为机动留出时间。
  Rule 15 交叉（目标船在本船右舷）：`colregs_d_safe`=14m 提前宣告风险，
  本船减速乃至停船等目标船先过，禁越屏障（22m）封住其船艏前方，
  目标船进入船尾扇区（|方位|>115°）后才恢复——不会抢艏、不会提前启动。
- **感知层兜底**：`colregs.py` 生成带速度的虚拟障碍点——目标船周界 16 点
  清场环（`colregs_keep_radius`，须满足 R ≥ d_max + 船体余量 ≈4.4m）+
  右舷车道分隔线（`starboard_lane`）；交叉/追越用 `no_cross_ahead` 禁越屏障。
- **释放条件**：TCPA≤0（过 CPA）、目标船进入船尾扇区（|方位|>100°，追越
  是对方的责任）、或超出释放距离——机动立即结束，恢复直线参考与巡航速度。

上层建筑加高到 z=2.4，使 2D 激光也能看到目标船（真实回波 + 动态关联
赋予速度）。改场景：改 `wamv_world.sdf` 中 `target_vessel_1` 的 `<pose>`，
或运行时向 `/target_vessel_1/cmd_vel` 发速度指令（交叉、追越）。
launch 参数：`enable_colregs`、`colregs_d_safe/t_horizon/keep_radius/
act_range/slow_speed/always_give_way`、`rule_detour_offset`。

## 已知注意事项

- 雷达 LaserScan 由 16 线 3D 雷达桥接而来，若水面波浪反射造成噪点，
  把 launch 中 `scan_range_max` 调小或增大 `collision_threshold` 容忍度；
  必要时可改订 PointCloud2 做高度滤波（接口已预留在 `scan_to_points`）。
- 雷达 TF 帧名 `wamv/base_link/lidar_wamv_sensor` 需与实际 LaserScan 的
  `frame_id` 一致，运行后用 `ros2 topic echo --once /wamv/sensors/front_lidar/scan | head`
  核对，不一致改 launch 里的 static TF 参数即可。
- 推力指令为牛顿（gz Thruster 插件力控模式），不是转速。
- 到达判定阈值 1.5m 内即触发 `arrive`；节点随即按比例主动刹车
  （`arrive_brake_gain/max/u_min`），否则巡航零推力会滑行 10-20m
  冲过目标并被波浪推离。
- 未给目标前节点自动在出生点定点保持（短航迹锚点），波浪推离超过 3m
  时自动刷新路径开回来；给目标后锚点自动作废。否则空载船体会被波浪
  以 ~0.13m/s 漂向海岸。
- 正前方障碍可能使跟踪与回避梯度对顶（原地前后振荡）。节点检测停滞
  （`stall_time` 秒无 `stall_move` 米进展、距目标超过 `stall_goal_dist`）后
  自动在较空一侧插入横向绕行航点（`reroute_offset` 米）重路由参考路径。
