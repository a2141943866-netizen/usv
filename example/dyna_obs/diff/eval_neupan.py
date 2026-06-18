import yaml
import argparse
import numpy as np
import time
from datetime import datetime
import json
import random
from tqdm import tqdm
from shapely.geometry import Point as ShapelyPoint, Polygon as ShapelyPolygon
import glob

# 导入 irsim 和 neupan
import irsim
from neupan import neupan

# 设置随机种子（可重复性）
RANDOM_SEED = None  # 设置为固定整数如42以复现结果，None为完全随机
args = None  # 全局变量，在 set_random_env 中使用

def set_random_env():
    """生成随机的起点、终点和障碍物，返回更新后的配置字典"""
    # 读取原始配置
    with open(args.env_file, 'r') as f:
        config = yaml.safe_load(f)

    # 地图边界
    margin = 3
    x_min, x_max = margin, 27
    y_min, y_max = margin, 27

    # 随机起点（避免过于靠近边界）
    start_x = random.uniform(x_min, x_max)
    start_y = random.uniform(y_min, y_max)

    # 随机终点（确保与起点距离足够远）
    min_dist = 15
    while True:
        goal_x = random.uniform(x_min, x_max)
        goal_y = random.uniform(y_min, y_max)
        dist = np.sqrt((goal_x - start_x)**2 + (goal_y - start_y)**2)
        if dist >= min_dist:
            break

    # 随机起点朝向
    start_theta = random.uniform(-np.pi, np.pi)

    # 更新配置中的起点和终点
    config['robot'][0]['state'] = [start_x, start_y, start_theta]
    config['robot'][0]['goal'] = [goal_x, goal_y, 0]

    # 清空原有障碍物
    config['obstacle'] = []

    # 生成12个静态障碍物
    for _ in range(12):
        # 随机障碍物参数
        obs_x = random.uniform(2, 28)
        obs_y = random.uniform(2, 28)
        obs_radius = random.uniform(0.3, 0.6)

        # 确保障碍物不在起点和终点附近
        start_dist = np.sqrt((obs_x - start_x)**2 + (obs_y - start_y)**2)
        goal_dist = np.sqrt((obs_x - goal_x)**2 + (obs_y - goal_y)**2)

        if start_dist > 3.0 and goal_dist > 3.0:
            config['obstacle'].append({
                'number': 1,
                'shape': [{'name': 'circle', 'radius': obs_radius}],
                'state': [obs_x, obs_y],
                'vel_max': [0.0, 0.0],
                'plot': {'show_goal': False, 'show_arrow': False}
            })

    # 生成6个动态障碍物
    for _ in range(6):
        # 随机障碍物参数
        obs_x = random.uniform(2, 28)
        obs_y = random.uniform(2, 28)
        obs_radius = random.uniform(0.3, 0.6)

        # 确保障碍物不在起点和终点附近
        start_dist = np.sqrt((obs_x - start_x)**2 + (obs_y - start_y)**2)
        goal_dist = np.sqrt((obs_x - goal_x)**2 + (obs_y - goal_y)**2)

        if start_dist > 3.0 and goal_dist > 3.0:
            config['obstacle'].append({
                'number': 1,
                'kinematics': {'name': 'diff'},
                'state': [obs_x, obs_y, random.uniform(-np.pi, np.pi)],
                'vel_min': [-1.5, -3],
                'vel_max': [1.5, 3],
                'shape': [{'name': 'circle', 'radius': obs_radius}],
                'behavior': [{
                    'name': 'rvo',
                    'range_low': [5, 5, -3.14],
                    'range_high': [25, 25, 3.14],
                    'wander': True,
                    'vxmax': 0.8,
                    'vymax': 0.8
                }],
                'plot': {'show_goal': False, 'show_arrow': True}
            })

    return config

def check_collision(robot_state, obstacle_list, usv_radius=0.25):
    """检查机器人是否与任何障碍物碰撞"""
    robot_x, robot_y = robot_state[0, 0], robot_state[1, 0]
    robot_point = ShapelyPoint(robot_x, robot_y).buffer(usv_radius)

    for obs in obstacle_list:
        obs_x, obs_y = obs.state[0, 0], obs.state[1, 0]

        # 获取障碍物半径
        obs_radius = 0.4  # 默认半径
        if hasattr(obs, 'shape') and len(obs.shape) > 0 and hasattr(obs.shape[0], 'radius'):
            obs_radius = obs.shape[0].radius
        elif hasattr(obs, 'shape_obj'):
            obs_radius = obs.shape_obj.radius

        obs_point = ShapelyPoint(obs_x, obs_y).buffer(obs_radius)

        if robot_point.intersects(obs_point):
            return True

    return False

def check_arrival(robot_state, goal, threshold=0.4):
    """检查机器人是否到达目标"""
    robot_x, robot_y = robot_state[0, 0], robot_state[1, 0]
    goal_x, goal_y = goal[0, 0], goal[1, 0]

    dist = np.sqrt((robot_x - goal_x)**2 + (robot_y - goal_y)**2)
    return dist <= threshold

def run_neupan_eval():
    global args  # 声明全局变量，以便在 set_random_env 中使用
    parser = argparse.ArgumentParser(description="NeuPAN Evaluation Script")
    parser.add_argument('--env_file', type=str, default='env.yaml', help='环境配置文件')
    parser.add_argument('--planner_file', type=str, default='planner.yaml', help='规划器配置文件')
    parser.add_argument('--total_steps', type=int, default=20000, help='测试总步数')
    parser.add_argument('--max_steps', type=int, default=2000, help='每回合最大步数（超时阈值）')
    args = parser.parse_args()

    # 设置随机种子
    if RANDOM_SEED is not None:
        random.seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)

    print(f"--- 正在加载 NeuPAN 配置: {args.planner_file} ---")

    # 2. 初始化 NeuPAN 规划器
    neupan_planner = neupan.init_from_yaml(args.planner_file)

    # 统计数据
    success = 0
    collision = 0
    timeout = 0
    nav_times = []

    print(f"\n开始 NeuPAN 测试，总计 {args.total_steps} 步...")

    total_steps_run = 0
    episode = 0

    # 创建进度条
    pbar = tqdm(total=args.total_steps, desc="测试进度", unit="步")

    while total_steps_run < args.total_steps:
        # 生成随机的起点、终点和障碍物（更新配置）
        rand_config = set_random_env()

        # 保存随机配置到临时文件
        temp_env_file = 'temp_env.yaml'
        with open(temp_env_file, 'w') as f:
            yaml.dump(rand_config, f)

        # 重新加载环境（使用新的起点、终点和障碍物）
        env = irsim.make(temp_env_file, save_ani=False, display=False)

        neupan_planner.reset()
        done = False
        ep_step = 0

        while not done and ep_step < args.max_steps and total_steps_run < args.total_steps:
            # 3. 获取机器人状态和激光雷达数据
            robot_state = env.get_robot_state()
            lidar_scan = env.get_lidar_scan()

            # 4. 将激光雷达数据转换为点云
            points = neupan_planner.scan_to_point(robot_state, lidar_scan)

            # 5. NeuPAN 规划器计算动作 (线速度 v, 角速度 w)
            action, info = neupan_planner(robot_state, points, None)

            # 6. 环境步进
            env.step(action)
            ep_step += 1
            total_steps_run += 1

            # 更新进度条
            pbar.update(1)
            pbar.set_postfix({
                '回合': episode,
                '成功': success,
                '碰撞': collision,
                '超时': timeout
            })

            # 7. 碰撞检测（使用 Shapely 精确检测）
            is_collision = check_collision(robot_state, env.obstacle_list, usv_radius=0.25)
            if is_collision:
                collision += 1
                print(f"\nEpisode {episode}: 碰撞！步数: {ep_step}")
                done = True

            # 8. 到达检测
            if check_arrival(robot_state, env.robot_list[0].goal, threshold=0.4):
                success += 1
                nav_times.append(ep_step * env.step_time)
                print(f"\nEpisode {episode}: 到达目标！步数: {ep_step}, 用时: {ep_step * env.step_time:.1f}s")
                done = True

            # 9. 超时检测
            if ep_step >= args.max_steps:
                timeout += 1
                print(f"\nEpisode {episode}: 超时！步数: {ep_step}")
                done = True

            # 10. 检查 NeuPAN 的 stop 信号（最小距离停止）
            if info.get('stop', False):
                timeout += 1
                print(f"\nEpisode {episode}: 距离过近停止！步数: {ep_step}")
                done = True

        episode += 1
        env.end()

    # 关闭进度条
    pbar.close()

    # 8. 关闭环境
    env.end()

    # 9. 计算并打印最终统计指标
    total_episodes = episode
    success_rate = (success / total_episodes) * 100 if total_episodes > 0 else 0
    collision_rate = (collision / total_episodes) * 100 if total_episodes > 0 else 0
    timeout_rate = (timeout / total_episodes) * 100 if total_episodes > 0 else 0
    avg_time = np.mean(nav_times) if nav_times else 0.0
    std_time = np.std(nav_times) if nav_times else 0.0

    print("\n" + "="*40)
    print("NeuPAN (PAN) 最终测试结果:")
    print("="*40)
    print(f"测试地图: {args.env_file}")
    print(f"规划器配置: {args.planner_file}")
    print(f"总测试步数: {total_steps_run}")
    print(f"总测试回合: {total_episodes}")
    print(f"成功回合: {success}")
    print(f"碰撞回合: {collision}")
    print(f"超时回合: {timeout}")
    print("-" * 40)
    print(f"成功率 (Success Rate): {success_rate:.2f}%")
    print(f"碰撞率 (Collision Rate): {collision_rate:.2f}%")
    print(f"超时率 (Timeout Rate): {timeout_rate:.2f}%")
    print(f"平均航行时间 (Avg Nav Time): {avg_time:.2f}s")
    print(f"航行时间标准差 (Std Nav Time): {std_time:.2f}s")
    print("="*40)

    # 10. 保存结果到文件
    result = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'random_seed': RANDOM_SEED,
        'env_file': args.env_file,
        'planner_file': args.planner_file,
        'total_steps': total_steps_run,
        'total_episodes': total_episodes,
        'success': success,
        'collision': collision,
        'timeout': timeout,
        'success_rate': round(success_rate, 2),
        'collision_rate': round(collision_rate, 2),
        'timeout_rate': round(timeout_rate, 2),
        'avg_nav_time': round(avg_time, 2),
        'std_nav_time': round(std_time, 2),
        'nav_times_list': [round(t, 2) for t in nav_times]
    }

    # 生成文件名
    timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
    result_file = f'eval_result_{timestamp_str}.json'

    with open(result_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\n结果已保存到: {result_file}")

if __name__ == '__main__':
    run_neupan_eval()
