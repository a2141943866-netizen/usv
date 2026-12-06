# neupan_wamv

NeuPAN **3-DOF 动力学 MPC** 与 Gazebo WAM-V 无人艇的 ROS 2 桥接包。

## 架构

```
Gazebo (wamv_world)
  /wamv/sensors/front_lidar/scan  (LaserScan) ──┐
  /wamv/ground_truth/odometry    (Odometry) ────┼──► neupan_node (10 Hz 仿真时间)
  /wamv/perception/vision_obstacles ───────────┘     状态 [x,y,ψ,u,v,r]
                                                       │ command
                                                       ▼
                                                  thrust_guard
                                                       │
  /wamv/thrusters/left/thrust   (Float64, N) ◄────────────┤
  /wamv/thrusters/right/thrust  (Float64, N) ◄────────────┘
  /wamv/thrusters/applied ───────────────────────► neupan_node

  RViz2: TF / LaserScan / 三条路径 / Marker / 2D Goal Pose
```

与原版 NeuPAN（diff/acker/omni 运动学）的区别：

- `kinematics: 'usv'`，状态 6 维 `[x, y, ψ, u, v, r]`，控制量为**左右推力对** `(T_l, T_r)`
- 模型为 Fossen 3-DOF（附加质量 + 二次水动力阻尼 + 科氏力），参数取自 `wamv.sdf`
  的 Hydrodynamics/Thruster 插件，MPC 内部做逐点线性化。当前配置显式选择
  `robot.added_mass_coriolis: gazebo_legacy`，匹配 gz-sim 8.15 使用
  `xDotU/yDotV` 的插件路径。该路径的附加质量科氏力符号与标准方程相反；
  质量矩阵、重心耦合和阻尼保持一致。通用模型默认仍为 `fossen`；迁移到
  原生 SDF `fluid_added_mass` 时应重新核对并使用标准约定。
- 参考速度跟踪作用在纵向速度状态 `u` 上；推力幅值/变化率为箱约束
- DUNE 网络只与船体凸包绑定；当前检查点为
  `example/dune_train/model/usv_wamv_hull_v2/model_5000.pth`。生成器
  `example/dune_train/gen_wamv_hull_yaml.py` 按 SDF 帧语义处理全部碰撞体，
  得到保覆盖的 10 顶点凸包；训练与运行时的 `robot.vertices` 必须一致。
  学习距离仍存在近似误差，不能把凸包覆盖等同于网络距离严格保守。

## 运行

```bash
cd ~/gazebo_pro
source /opt/ros/jazzy/setup.bash
colcon build --packages-select neupan_wamv wamv_gz --symlink-install
source install/setup.bash
# 注意：neupan 及其依赖 (torch/cvxpy) 安装在 venv 中，
# 若系统 python 没有这些包，请先 source venv 或确保 PYTHONPATH 可见
ros2 launch neupan_wamv neupan_wamv.launch.py
```

在 RViz 中用 **2D Goal Pose** 点击目标点，船切换到目标航行。
`require_goal=true` 时，收到目标前会主动定点保持，仍可能输出保持位置的推力。
到达状态按每次位置观测重新计算；短暂进入终点范围后又漂离，会恢复规划控制。
USV 的最终非循环终点还要求平面速度小于 `ipath.arrive_speed_threshold`（0.15 m/s）
和艏摇角速度小于 `ipath.arrive_yaw_rate_threshold`（0.1 rad/s）；满足前继续 MPC
减速、转向。该检查不让循环路径或中间曲线停下来。
实验验收还要求在目标范围内的平面速度低于 0.15 m/s 并持续 2 秒，单次进入范围
不等同于已经停稳。

规划器每次调用返回独立的`info`结果。`optimized=False`表示本次没有生成优化轨迹：
到达或重置后轨迹列表为空、张量为None、旧障碍缓存已清除。此时`min_distance=inf`
仅表示没有本轮距离结果，不代表周围无障碍。`optimized=True`也不表示动作已被执行；
若`stop=True`，返回动作及推力字段均为零，实际输出仍以guard反馈为准。

桥接节点在距真实目标 `terminal_approach_radius=6.0` m 内提高终点位置与减速控制
的权重系数（`terminal_pose_gain=4.0`、`terminal_speed_gain=2.0`），防止巡航净空奖励
使船平衡在到达范围之外。距离参数和障碍违约惩罚保留。超过 8 m、需要让行或
清除目标时恢复巡航权重；自动驻留不启用此模式，半径设为 0 可关闭。

WSL 内部运行全部 ROS 进程时，可选用 `config/dds_shm_only.xml` 的共享内存通信配置；
它不适用于需要跨主机发现/数据通信的运行方式，launch 不自动开启该配置。

本机已经验证的无窗口传感器路径为 EGL + Fast DDS SHM。构建时同时选择
`neupan_wamv wamv_gz`；随后在每个 ROS 终端中载入上述 setup 并设置：

```bash
unset ROS_LOCALHOST_ONLY ROS_STATIC_PEERS FASTDDS_BUILTIN_TRANSPORTS
unset ROS_DISCOVERY_SERVER FASTDDS_DEFAULT_PROFILES_FILE
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID=84
export ROS_AUTOMATIC_DISCOVERY_RANGE=SYSTEM_DEFAULT
export FASTRTPS_DEFAULT_PROFILES_FILE="$HOME/gazebo_pro/install/neupan_wamv/share/neupan_wamv/config/dds_shm_only.xml"
export OMP_NUM_THREADS=2 LP_NUM_THREADS=2
env -u DISPLAY -u WAYLAND_DISPLAY -u LIBGL_ALWAYS_SOFTWARE \
  ros2 launch neupan_wamv neupan_wamv.launch.py \
  rviz:=false headless:=true headless_rendering:=true vision_detector:=hsv
```

这只影响当前终端，不改变全局中间件设置。各进程必须位于同一 WSL、以同一用户
运行，使用相同域和共享内存配置。仅 `headless:=true` 只关闭 GUI，仍可能需要 X。

当前世界依赖视觉发现矮浮标，导航 launch 默认 `require_vision:=true`。只有完成
处理、格式有效且能与采集时刻船姿对齐的视觉帧才更新健康状态；正常空检测帧有效。
重复时间戳不能续期。超过1秒仿真时间或2秒墙钟时间没有有效帧时，默认请求零推力；
恢复全部必需传感器后只重置一次优化器，已有静态浮标记忆仍保留。
零推力是停止驱动，船体仍会惯性滑行。

通用节点的 `require_vision` 默认 false；另建纯激光场景时可以显式关闭 launch 的
该要求。节点参数 `vision_loss_action=slow` 可选择降级巡航，速度上限由
`vision_loss_slow_speed=0.6` 与让行速度共同限制；它不表示未知环境中已获得安全保证。

共享段为 64 MiB，单个传输包上限为 65,500 字节；完整 RGB/深度图通过分片传输，
分辨率和像素数据不变。请勿把包上限恢复为 8 MiB：本机 Fast DDS 2.14.7 的
大 DATA 传输会把特定图像尾字节误认成统计信息，截掉 60 字节并报解码错误。
增加共享段容量不能修复此问题。

## 推力保护与反馈

launch 会同时启动规划器和独立的 `thrust_guard`。规划器发布
`/wamv/thrusters/command`，类型为 `geometry_msgs/Vector3Stamped`：
`vector.x` 是左推力、`vector.y` 是右推力（N），`header.stamp` 是仿真时间。
guard 限幅后向左右 `Float64` 推力话题输出，并通过同类型的
`/wamv/thrusters/applied` 回传当前已发布的左右推力，供下一次优化与变化率限制使用。
此反馈是 guard 的输出值，不是推进器力传感器测量。

- `command_timeout=0.5`：指令允许的仿真时间年龄（秒）。
- `command_wall_timeout=2.0`：没有新指令时的独立墙钟期限（秒）；仿真暂停时仍会到期。
- `max_thrust=250.0`：guard 每侧推力上限（N）；调大规划器上限时须同时核对该参数。

guard 用稳态时钟每 50 ms 检查一次。指令过期、非有限输入或时间回退时输出零；
规划器遇到过期 odometry/scan 或求解失败也请求零推力。正常 SIGINT/SIGTERM 退出时，
先发送零推力再关闭 ROS context。低实时率下，应让墙钟期限大于实际两次控制输出的
墙钟间隔；它与仿真期限分别配置，不应将低实时率误判为断流。

导航launch还会在guard进程退出时请求整个启动系统关闭，避免守护进程异常退出后
仿真继续静默保留末次推力。正常退出发零与异常退出联动是两条不同的保护路径。
此联动不等同于瞬时撤销物理力；独立启动各进程时需自行配置相同的退出联动。

`/wamv/ground_truth/pose`是来自`/model/wamv/pose`的位姿桥接诊断话题，类型为
`tf2_msgs/TFMessage`。它不发布到`/tf`；`map`到`wamv/base_link`仍由控制节点发布。

单独运行规划器时也需要启动 guard。其他控制入口应使用 `command` 话题；
直接发布左右 `thrust` 会绕过保护。

## 离线验证（不开 Gazebo）

```bash
# ROS 回调、感知几何、姿态插值、指令期限回归；不启动 ROS 节点或 Gazebo
source /opt/ros/jazzy/setup.bash
cd ~/gazebo_pro/src/neupan_wamv
python3 -m pytest -q test

# 规划器及船体几何回归
cd ~/gazebo_pro
venv/bin/python -m pytest -q tests

# 同模型的离线闭环仿真
PYTHONPATH=.:${PYTHONPATH:-} venv/bin/python example/wamv/test_usv3dof.py
```

闭环用例为直线路径上的浮标状障碍，检查扫掠船体净空、到达和平均求解时间
小于 0.1 s。该测试使用规划器同一动力学模型，不能替代 Gazebo 浮力与传感器联调。

## 调参指南（config/planner_usv3dof.yaml）

| 参数 | 作用 | 调整方向 |
|---|---|---|
| `ref_speed` | 巡航速度 | 大场景可加大；转弯画弧太大就减小 |
| `adjust.q_s` | 路径跟踪权重 | 跟踪松散→增大；避障让步不足→减小 |
| `adjust.p_u` | 速度跟踪权重 | 船速上不去→增大 |
| `adjust.eta / d_max / d_min` | 避障斥力与安全距离 | 擦边→增大 eta/d_min |
| `robot.max_thrust` | 规划用推力上限 | 与 guard 的 `max_thrust` 一起核对；振荡时可减小 |
| `robot.max_thrust_rate` | 推力变化率 | 控制抖动→减小 |
| `robot.w_thrust` | 推力正则 | bang-bang 控制→增大 |
| `robot.max_speed` | [u_max, r_max] 状态界 | 横荡漂移大→减小 r_max |
| `scan_downsample`（节点参数） | 点云降采样 | 求解超时→增大 |

## 多模态感知（视觉 + 雷达融合）

2D 雷达扫描面在 z=1.8 m。世界中有两类静态障碍：3 个红色高立柱
（(17,-3)、(26,3)、(50,-2.5)，顶 2.5m）激光可见；3 个低矮橙色浮标
（(12,2.5)、(30,-3)、(44,2.5)，高 0.4m）刻意低于扫描面，是激光盲区障碍，
由船艏相机补盲：

```
front camera (30Hz, 下视15°) ──► vision_detector (10Hz)
    HSV（浮标）+ YOLO（船舶） → 配对深度；无效深度时 IPM 求交世界水面
    └─► /wamv/perception/vision_obstacles (PointCloud2, base_link)
    └─► /wamv/perception/detection_image  (调试图像)
neupan_node: 按各自采集时间将雷达/视觉完整 xyz 转世界系，再取 xy 输入 MPC
```

视觉节点关键参数（launch 中调整）：

- `ranging=depth_ipm`：当前 RGBD 相机优先使用深度；`depth` 关闭 fallback，`ipm` 仅用水面求交。
- `odom_topic=/wamv/ground_truth/odometry`：提供带时间戳的完整位置与四元数。
- `water_level=0.0`：**世界坐标**的水面 z（m），与世界浮力配置保持一致；不是船体坐标高度。
  IPM 使用图像采集时刻的船体姿态和升沉，不能用静态相机高度替代。
- `depth_sync_tolerance=0.035`：RGB 与深度允许的最大时间差（秒）；过期深度不会继续复用。
- `sync_wait=0.05` / `image_max_age=0.5`：等待深度的时间与待处理图像有效期（仿真秒）。
  缺少图像时刻两侧 odometry 时等待插值，过期后丢弃；不拿最新姿态冒充历史姿态。
- `hsv_lower/hsv_upper`：检测颜色阈值（默认橙色浮标）
- `hsv_static_obstacles=false`：视觉节点通用默认值。只有明确知道 HSV 目标固定时
  才开启；随包导航 launch 对当前固定橙浮标世界默认开启，可用
  `hsv_static_obstacles:=false` 关闭。颜色本身不能证明目标静止。
- `min_range`(4m)/`max_range`(60m)：有效距离窗口；min_range 防止
  画面底部船艏自身结构投影成"跟着船走的幽灵障碍"
- `use_mock_bbox`：无检测时注入固定假框（链路自测用）
- `use_cv_bridge`：保持 false（见下）

点云在 `x/y/z` 后增加 `FLOAT32 static_hint` 字段，保持只读 xyz 的消费者兼容。
只有上述选项开启后的 HSV 点标为 `1.0`；YOLO 和 mock 点始终为 `0.0`。
旧的无标签点云、无效标签和其他值一律按未知点处理，不能进入静态地图。

融合参数（neupan_node）：

- `enable_vision_fusion`：是否融合视觉障碍。
- `vision_memory=5.0`：动态与未知点的时间期限（秒），也用于拒绝过期输入。
- `vision_static_radius=20.0`：静态记忆的本地半径（米，以当前船体原点为中心）。
  明确静态点经采集时刻姿态转换到世界系，只在此范围内进入、保留于地图；
  近处点不会因 5 秒无新画面而消失，离开范围即删除。
- `vision_static_cell_size=0.25` / `vision_static_max_points=2048`：世界系网格去重
  和点数上限。满时优先保留离船近的点，避免远处新点挤走近障碍。

静态点不会继承附近运动船的速度。此地图有空间和数量界限；静态误检可一直
保留到离开本地窗口，因此移动橙色目标或未知场景应关闭 HSV 静态选项。

检测后端由 `detector` 选择 `hsv`、`yolo26` 或 `both`；返回统一的
`[(x,y,w,h), ...]`，测距与融合共用同一时间/坐标链路。仿真时间回退会清空姿态、
深度、图像和融合缓存。

浮标刻意保持激光不可见（模拟纯视觉感知目标）；机动过程中浮标会短暂
离开相机视场或进入近距过滤区域，融合层的本地静态地图保留已知浮标，
避免规划器在转向中途遗忘障碍。世界重置会清空静态、动态、待处理点云及姿态缓存。

## COLREGs 动态避碰

跟踪目标要求 `header.frame_id` 与 map_frame 一致，twist按目标body坐标解释并旋转到
世界系。回调拒绝过期、乱序、重复时间戳、未来时刻、非有限数据与无效四元数。
保留原测量，在每个控制周期对齐到本船最近里程计时刻；激光与非静态视觉点先在
各自采集时刻关联目标，再随目标速度投影到同一规划时刻。默认目标期限与最大
外推时间均为2秒，超出不继续投影；恒速外推是一项有界近似。

重叠关联圈采用最近距离及明确的等距消歧规则，结果不依赖字典插入顺序。
显式静态浮标不继承运动速度。对遇绕行记录目标身份；原目标解除时立即重选，
普通切换使用2m/3s滞回，较紧迫的逼近风险可绕过普通冷却。

每个目标的物理圆盘独占一个分组；目标实测点和规则引导点使用辅助分组，避免
关联圈内的其他回波或环点占掉物理船体的代表名额。DUNE最多100点、NRMP每步最多10点，两层均按
完整船体与预测轨迹净空选择风险点，保留容量允许的目标代表并补充空间覆盖。
重复点不会耗尽全部配额；不使用固定40/60类别比例，也不承诺有限预算覆盖任意多
威胁。低层 `neupan(..., point_groups=...)` 参数可选，旧三参数调用保持可用。

当前 `d_min=0.35` 是独立几何验收指导的工程余量。优化器仍使用有限障碍罚项，
该参数本身不构成硬净空保证。多船验收请使用 `neupan.geometry.polygon_clearance`
及 `swept_polygon_clearance`；点到船体的 `hull_clearance` 不能替代多边形相交检查。

相机只看到物体的一侧，保留可见表面点不能代表完整障碍。当前世界对明确标记为
静态的橙浮标使用已知类别半径0.3m：每个表面采样点附带0.65m保守圆盘范围
（两倍类别半径加0.05m位置余量）。圆盘半径进入选点风险和NRMP分离平面的支持函数，
无需改变或重训本船10顶点DUNE模型。通用节点尺寸参数默认0；改变目标类别时必须
重新设置 `vision_static_object_radius` 和 `vision_static_position_padding`。这是类别
尺寸假设及位置余量，不读取浮标真值位置，也不是任意感知误差下的安全保证。

运动目标还需要完整物理外形，离散规则圆环不能表示一个实心船体。示例世界的
4×1.6m目标船，在里程计原点附加半径2.155m的包络圆盘及0.05m位置余量，随目标
速度进入同一预测时刻。此圆盘不依赖激光是否看见目标，也不随CPA规则释放消失；
失效目标仍按既有跟踪时限删除。`target_footprint_radius` 和
`target_footprint_padding` 通用默认均为0；示例launch显式设置上述尺寸。
更换资产须按相对于里程计原点的整船包络重新配置，不能沿用其他船型的半径。
配置非零物理尺寸后，即使关闭`enable_colregs`，目标位置接收和物理避障仍启用；
关闭的是航行规则引导。半径为0且关闭规则时保持原有不订阅目标里程计的行为。
当前跟踪使用仿真提供的目标真值里程计，不能据此声称已验证真实目标感知。

世界中的 `target_vessel_1`（蓝壳白上层建筑，默认 (35,-44) 朝北以 1.0 m/s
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
ROS 节点参数（可在 launch 中配置）：`enable_colregs`、`colregs_d_safe/t_horizon/keep_radius/
act_range/slow_speed/always_give_way`、`rule_detour_offset`。

## 已知注意事项

- 雷达 LaserScan 由 16 线 3D 雷达桥接而来，若水面波浪反射造成噪点，
  把 launch 中 `scan_range_max` 调小或增大 `collision_threshold` 容忍度；
  必要时可改订 PointCloud2 做高度滤波（接口已预留在 `scan_to_points`）。
- 雷达 TF 帧名 `wamv/base_link/lidar_wamv_sensor` 需与实际 LaserScan 的
  `frame_id` 一致，运行后用 `ros2 topic echo --once /wamv/sensors/front_lidar/scan | head`
  核对，不一致改 launch 里的 static TF 参数即可。
- 推力指令为牛顿（gz Thruster 插件力控模式），不是转速。
- 到达判定要求距终点小于 1.5m，且满足上述平面速度与艏摇角速度条件；
  节点随后按比例主动刹车
  （`arrive_brake_gain/max/u_min`），否则巡航零推力会滑行 10-20m
  冲过目标并被波浪推离。
- 未给目标前节点自动在出生点定点保持（短航迹锚点），波浪推离超过 3m
  时自动刷新路径开回来；给目标后锚点自动作废。否则空载船体会被波浪
  以 ~0.13m/s 漂向海岸。
- 正前方障碍可能使跟踪与回避梯度对顶（原地前后振荡）。节点检测停滞
  （`stall_time` 秒无 `stall_move` 米进展、距目标超过 `stall_goal_dist`）后
  自动在较空一侧插入横向绕行航点（`reroute_offset` 米）重路由参考路径。
