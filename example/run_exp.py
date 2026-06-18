import os
import glob
from neupan import neupan
import irsim
import numpy as np
import argparse
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from shapely.geometry import Polygon as ShapelyPolygon

def main(
    env_file,
    planner_file,
    save_animation=False,
    ani_name="animation",
    full=False,
    no_display=True,
    point_vel=False,
    max_steps=1000,
    reverse=False,
):

    # 清理上一次的动画缓冲帧，避免 GIF 残留
    buffer_dir = os.path.join(os.path.dirname(__file__), "animation_buffer")
    if os.path.exists(buffer_dir):
        for f in glob.glob(os.path.join(buffer_dir, "*.png")):
            os.remove(f)
        print(f"Cleaned {buffer_dir}")

    env = irsim.make(env_file, save_ani=True, full=full, display=no_display)
    neupan_planner = neupan.init_from_yaml(planner_file)

    # neupan_planner.update_adjust_parameters(q_s=0.5, p_u=1.0, eta=10.0, d_max=1.0, d_min=0.1)
    # neupan_planner.update_adjust_parameters(q_s=[0.5, 0.6, 0.1], p_u=1.0, eta=10.0, d_max=1.0, d_min=0.1) # for vector q_s, q_s yaml file should be modified accordingly 3-element list/array/tensor

    # neupan_planner.set_reference_speed(5)
    # neupan_planner.update_initial_path_from_waypoints([np.array([0, 0, 0]).reshape(3, 1), np.array([100, 100, 0]).reshape(3, 1)])

    # ==================== 绘制赛博海洋背景图 ====================
    # try:
    #     img_path = '/home/lee/图片/2026-01-28 14-02-41 的屏幕截图.png'
    #     img = mpimg.imread(img_path)
    #     plt.gca().imshow(img, extent=[0, 120, 0, 120], zorder=0, alpha=0.5, origin='lower')
    # except FileNotFoundError:
    #     print(f"找不到背景图片: {img_path}，请检查路径。")
    # ====================================================================

    # ==================== HUD 初始化（已关闭） ====================
    # info_text = None
    # ========================================================

    # ==================== 惯性处理类 ====================
    class USVInertiaFilter:
        def __init__(self, tau_v=0.2, tau_w=0.1, dt=0.1):
            """
            模拟 50cm 微型无人艇的极小惯性延迟
            :param tau_v: 线速度时间常数(0.2s) - 启动和刹车极快，几乎没有溜车
            :param tau_w: 角速度时间常数(0.1s) - 转向极其灵敏，接近原地掉头
            """
            self.tau_v = tau_v
            self.tau_w = tau_w
            self.dt = dt
            self.current_v = 0.0
            self.current_w = 0.0

        def apply_inertia(self, cmd_action):
            # 取出 NeuPAN 的原始指令
            cmd_v = float(cmd_action[0, 0])
            cmd_w = float(cmd_action[1, 0])

            # 计算滤波系数
            alpha_v = self.dt / (self.tau_v + self.dt)
            alpha_w = self.dt / (self.tau_w + self.dt)

            # 迭代当前实际速度
            self.current_v = self.current_v + alpha_v * (cmd_v - self.current_v)
            self.current_w = self.current_w + alpha_w * (cmd_w - self.current_w)

            # 返回平滑后的实际动作
            return np.array([[self.current_v], [self.current_w]])

    # 1. 实例化 50cm 微型艇惯性滤波器
    usv_dynamics = USVInertiaFilter(tau_v=0.2, tau_w=0.1, dt=env.step_time)
    # ========================================================

    # ==================== 碰撞体积定义 ====================
    # 50cm 微型无人艇的物理尺寸（米）
    usv_vertices = np.array([[0.25, 0.0], [0.125, 0.15], [-0.25, 0.15], [-0.25, -0.15], [0.125, -0.15]])
    # 动态障碍物碰撞体积 (50cm)
    obs_vertices = np.array([[0.25, 0.0], [0.125, 0.15], [-0.25, 0.15], [-0.25, -0.15], [0.125, -0.15]])
    # 静态障碍物碰撞体积（稍微给一点安全余量即可）
    static_obs_vertices = np.array([[0.3, 0.0], [0.2, 0.2], [-0.3, 0.2], [-0.3, -0.2], [0.2, -0.2]])
    # =========================================================

    def transform_vertices(vertices, x, y, theta):
        """
        将顶点从局部坐标系转换到全局坐标系
        """
        R = np.array([[np.cos(theta), -np.sin(theta)],
                      [np.sin(theta), np.cos(theta)]])
        transformed = []
        for v in vertices:
            v_rotated = R @ v
            transformed.append([v_rotated[0] + x, v_rotated[1] + y])
        return np.array(transformed)

    def check_collision(robot_state, obstacle_list, usv_vertices, dynamic_obs_vertices, static_obs_vertices):
        """
        检测USV与所有障碍物（静态+动态）的物理碰撞
        """
        # 生成USV的全局坐标多边形
        usv_global_vertices = transform_vertices(
            usv_vertices,
            robot_state[0, 0],
            robot_state[1, 0],
            robot_state[2, 0]
        )
        usv_poly = ShapelyPolygon(usv_global_vertices)

        # 检查每个障碍物
        for obs in obstacle_list:
            # 判断是静态还是动态障碍物
            obs_type = type(obs).__name__
            is_static = 'Static' in obs_type
            if not is_static and hasattr(obs, 'vel_max'):
                vel_max = obs.vel_max
                if vel_max[0, 0] == 0.0 and vel_max[1, 0] == 0.0:
                    is_static = True

            # 选择对应的碰撞体积
            vertices = static_obs_vertices if is_static else dynamic_obs_vertices

            # 生成障碍物的全局坐标多边形
            obs_global_vertices = transform_vertices(
                vertices,
                obs.state[0, 0],
                obs.state[1, 0],
                obs.state[2, 0]
            )
            obs_poly = ShapelyPolygon(obs_global_vertices)

            # 检测相交
            if usv_poly.intersects(obs_poly):
                return True, obs, is_static

        return False, None, False
    # =========================================================

    for i in range(max_steps):

        robot_state = env.get_robot_state()
        lidar_scan = env.get_lidar_scan()

        if point_vel:
            points, point_velocities = neupan_planner.scan_to_point_velocity(robot_state, lidar_scan)
        else:
            points = neupan_planner.scan_to_point(robot_state, lidar_scan)
            point_velocities = None

        # 2. 获取 NeuPAN 的原始控制指令 (可能包含突变)
        raw_action, info = neupan_planner(robot_state, points, point_velocities)

        # 3. 施加物理惯性，得到平滑后的实际控制指令
        applied_action = usv_dynamics.apply_inertia(raw_action)

        # # 4. 更新 HUD (可以直观看到期望速度和实际速度的区别) -- 已关闭
        # if info_text is None and no_display:
        #     # 初始化文本框
        #     info_text = plt.text(0.02, 0.95, "", transform=plt.gca().transAxes,
        #                          fontsize=10, verticalalignment='top',
        #                          family='monospace',
        #                          bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))

        # # 显示状态
        # status_text = f"--- 50cm USV HUD ---\n"
        # if info["stop"]:
        #     status_text += f"⚠️ STOPPING ⚠️\n"
        #     status_text += f"Reason: Min Distance\n"
        # else:
        #     status_text += f"✓ RUNNING ✓\n"

        # status_text += f"-----------------\n"
        # status_text += f"Cmd V (Target) : {float(raw_action[0, 0]):>5.2f} m/s\n"
        # status_text += f"Cmd W (Turn)   : {float(raw_action[1, 0]):>5.2f} rad/s\n"
        # status_text += f"-----------------\n"
        # status_text += f"Act V (Real)   : {float(applied_action[0, 0]):>5.2f} m/s\n"
        # status_text += f"Act W (Real)   : {float(applied_action[1, 0]):>5.2f} rad/s"

        # info_text.set_text(status_text)
        # # ========================================================

        if info["stop"]:
            print("NeuPAN stops because of minimum distance")

        if info["arrive"]:
            print("NeuPAN arrives at the target")
            break

        env.draw_points(neupan_planner.dune_points, s=25, c="g", refresh=True)
        env.draw_points(neupan_planner.nrmp_points, s=13, c="r", refresh=True)
        env.draw_trajectory(neupan_planner.opt_trajectory, "r", refresh=True)
        env.draw_trajectory(neupan_planner.ref_trajectory, "b", refresh=True)
        env.draw_trajectory(neupan_planner.initial_path, traj_type="-k", show_direction=False, refresh=True)

        # 5. 把平滑后的实际动作喂给仿真器
        env.step(applied_action)
        env.render(0.05, figure_kwargs={'bbox_inches': None})

        # ==================== 碰撞检测 ====================
        is_collision, colliding_obs, is_static = check_collision(
            robot_state, env.obstacle_list, usv_vertices, obs_vertices, static_obs_vertices
        )
        if is_collision:
            obs_type = "静态障碍物" if is_static else "动态障碍物"
            print(f"【致命错误】与{obs_type}发生物理碰撞！仿真终止。")
            print(f"碰撞障碍物位置: [{colliding_obs.state[0, 0]:.2f}, {colliding_obs.state[1, 0]:.2f}]")
            break
        # =================================================================

        if env.done():
            break

        if i == 0:

            if reverse:
                # for reverse motion
                for j in range(len(neupan_planner.initial_path)):
                    neupan_planner.initial_path[j][-1, 0] = -1
                    neupan_planner.initial_path[j][-2, 0] = neupan_planner.initial_path[j][-2, 0] + 3.14

    env.end(ending_time=3, ani_name=ani_name)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--example", type=str, default="polygon_robot", help="pf, pf_obs, corridor, dyna_obs, dyna_non_obs, convex_obs, non_obs, polygon_robot, reverse")
    parser.add_argument("-d", "--kinematics", type=str, default="diff", help="acker, diff, omni")
    parser.add_argument("-a", "--save_animation", action="store_true", help="save animation")
    parser.add_argument("-f", "--full", action="store_true", help="full screen")
    parser.add_argument("-n", "--no_display", action="store_false", help="no display")
    parser.add_argument("-v", "--point_vel", action='store_true', help="point vel")
    parser.add_argument("-m", "--max_steps", type=int, default=1000, help="max steps")

    args = parser.parse_args()

    env_path_file = args.example + "/" + args.kinematics + "/env.yaml"
    planner_path_file = args.example + "/" + args.kinematics + "/planner.yaml"

    ani_name = args.example + "_" + args.kinematics + "_ani"

    reverse = (args.example == "reverse" and args.kinematics == "diff")

    main(env_path_file, planner_path_file, args.save_animation, ani_name, args.full, args.no_display, args.point_vel, args.max_steps, reverse)
