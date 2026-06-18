"""
碰撞避碰测试脚本

本脚本专门测试 NeuPAN 规划器在动态障碍环境中的避碰性能。
包括碰撞率、避碰距离、避碰反应时间等详细指标。

基于 eval_neupan.py 改进，添加了更详细的避碰性能分析。
"""

import yaml
import argparse
import numpy as np
import time
from collections import defaultdict

# 导入 irsim 和 neupan
import irsim
from neupan import neupan


def run_collision_avoidance_test():
    """运行避碰性能测试"""
    
    parser = argparse.ArgumentParser(description="NeuPAN 碰撞避碰测试脚本")
    parser.add_argument('--env_file', type=str, default='env.yaml', help='环境配置文件')
    parser.add_argument('--planner_file', type=str, default='planner.yaml', help='规划器配置文件')
    parser.add_argument('--total_steps', type=int, default=20000, help='测试总步数')
    parser.add_argument('--max_steps', type=int, default=1000, help='每回合最大步数')
    parser.add_argument('--safety_threshold', type=float, default=0.5, help='安全距离阈值(米)')
    args = parser.parse_args()

    print(f"--- 正在加载环境: {args.env_file} ---")
    print(f"--- 正在加载 NeuPAN 配置: {args.planner_file} ---")
    print(f"--- 安全距离阈值: {args.safety_threshold}m ---\n")

    # 1. 加载 irsim 环境
    env = irsim.make(args.env_file, save_ani=False, display=False)

    # 2. 初始化 NeuPAN 规划器
    neupan_planner = neupan.init_from_yaml(args.planner_file)

    # 统计数据结构
    stats = {
        'success': 0,              # 成功到达终点
        'collision': 0,            # 发生碰撞
        'emergency_stop': 0,       # 紧急停止(距离过近)
        'timeout': 0,              # 超时
        'nav_times': [],           # 每次成功的导航时间
        'min_distances': [],       # 每次任务中的最小距离
        'close_call_times': [],    # 近距离警告次数
        'episode_metrics': [],     # 每个回合的详细指标
    }

    print(f"开始避碰测试，总计 {args.total_steps} 步...")
    print("=" * 60)

    total_steps = 0
    episode = 0

    while total_steps < args.total_steps:
        env.reset()
        neupan_planner.reset()
        
        # 每个回合的指标
        episode_stats = {
            'min_distance': float('inf'),
            'min_distance_step': 0,
            'close_calls': 0,        # 靠近安全阈值的次数
            'emergency_stops': 0,    # 紧急停止次数
            'steps': 0,
            'status': None,
        }
        
        done = False
        ep_step = 0

        while not done and ep_step < args.max_steps and total_steps < args.total_steps:
            # 3. 获取机器人状态和激光雷达数据
            robot_state = env.get_robot_state()
            lidar_scan = env.get_lidar_scan()

            # 4. 将激光雷达数据转换为点云
            points = neupan_planner.scan_to_point(robot_state, lidar_scan)

            # 5. NeuPAN 规划器计算动作
            action, info = neupan_planner(robot_state, points, None)

            # 6. 环境步进
            env.step(action)
            ep_step += 1
            total_steps += 1
            episode_stats['steps'] = ep_step

            # 7. 计算最小距离（避碰相关指标）
            if lidar_scan is not None and len(lidar_scan) > 0:
                # 假设激光雷达数据中的最小值是最近的障碍物距离
                min_dist = np.min(lidar_scan[lidar_scan > 0]) if np.any(lidar_scan > 0) else np.inf
                if min_dist < episode_stats['min_distance']:
                    episode_stats['min_distance'] = min_dist
                    episode_stats['min_distance_step'] = ep_step

                # 统计靠近安全阈值的次数
                if min_dist < args.safety_threshold and min_dist > 0.1:
                    episode_stats['close_calls'] += 1

            # 8. 检查终止条件
            if info.get('stop', False):
                stats['emergency_stop'] += 1
                episode_stats['emergency_stops'] += 1
                episode_stats['status'] = '紧急停止'
                print(f"Episode: {episode:4d}, 状态: 紧急停止(距离过近), "
                      f"步数: {ep_step:4d}, 最小距离: {episode_stats['min_distance']:.3f}m")
                done = True
                
            elif info.get('arrive', False):
                stats['success'] += 1
                nav_time = ep_step * env.step_time
                stats['nav_times'].append(nav_time)
                episode_stats['status'] = '成功到达'
                print(f"Episode: {episode:4d}, 状态: 成功到达, "
                      f"步数: {ep_step:4d}, 导航时间: {nav_time:.2f}s, "
                      f"最小距离: {episode_stats['min_distance']:.3f}m")
                done = True
                
            elif env.done():
                # 检查是否碰撞
                if env.check_collision():
                    stats['collision'] += 1
                    episode_stats['status'] = '碰撞'
                    print(f"Episode: {episode:4d}, 状态: 碰撞, "
                          f"步数: {ep_step:4d}, 最小距离: {episode_stats['min_distance']:.3f}m")
                else:
                    stats['timeout'] += 1
                    episode_stats['status'] = '超时'
                    print(f"Episode: {episode:4d}, 状态: 超时, "
                          f"步数: {ep_step:4d}, 最小距离: {episode_stats['min_distance']:.3f}m")
                done = True

        # 保存回合指标
        if episode_stats['min_distance'] != float('inf'):
            stats['min_distances'].append(episode_stats['min_distance'])
        stats['close_call_times'].append(episode_stats['close_calls'])
        stats['episode_metrics'].append(episode_stats)

        episode += 1

    # 9. 关闭环境
    env.end()

    # 10. 计算并打印最终统计指标
    total_episodes = episode
    success_rate = (stats['success'] / total_episodes) * 100 if total_episodes > 0 else 0
    collision_rate = (stats['collision'] / total_episodes) * 100 if total_episodes > 0 else 0
    emergency_stop_rate = (stats['emergency_stop'] / total_episodes) * 100 if total_episodes > 0 else 0
    timeout_rate = (stats['timeout'] / total_episodes) * 100 if total_episodes > 0 else 0
    
    avg_nav_time = np.mean(stats['nav_times']) if stats['nav_times'] else 0.0
    std_nav_time = np.std(stats['nav_times']) if stats['nav_times'] else 0.0
    
    # 避碰相关指标
    avg_min_distance = np.mean(stats['min_distances']) if stats['min_distances'] else 0.0
    min_of_min_distances = np.min(stats['min_distances']) if stats['min_distances'] else 0.0
    avg_close_calls = np.mean(stats['close_call_times']) if stats['close_call_times'] else 0.0
    
    # 避碰成功率(没有碰撞的比例)
    collision_avoidance_rate = ((total_episodes - stats['collision']) / total_episodes * 100) \
                               if total_episodes > 0 else 0

    # 打印详细的测试结果
    print("\n" + "="*60)
    print("NeuPAN 避碰性能测试 - 最终结果")
    print("="*60)
    
    print("\n【基本信息】")
    print(f"  测试地图: {args.env_file}")
    print(f"  规划器配置: {args.planner_file}")
    print(f"  总测试步数: {total_steps}")
    print(f"  总测试回合: {total_episodes}")
    
    print("\n【回合统计】")
    print(f"  成功回合: {stats['success']:4d} ({success_rate:6.2f}%)")
    print(f"  碰撞回合: {stats['collision']:4d} ({collision_rate:6.2f}%)")
    print(f"  紧急停止: {stats['emergency_stop']:4d} ({emergency_stop_rate:6.2f}%)")
    print(f"  超时回合: {stats['timeout']:4d} ({timeout_rate:6.2f}%)")
    
    print("\n【避碰性能指标】")
    print(f"  避碰成功率 (Collision Avoidance Rate): {collision_avoidance_rate:.2f}%")
    print(f"  碰撞率 (Collision Rate): {collision_rate:.2f}%")
    print(f"  安全停止率 (Emergency Stop Rate): {emergency_stop_rate:.2f}%")
    
    print("\n【距离相关指标】(单位: 米)")
    print(f"  安全距离阈值: {args.safety_threshold:.3f}m")
    print(f"  平均最小距离 (Avg Min Distance): {avg_min_distance:.3f}m")
    print(f"  全局最小距离 (Global Min Distance): {min_of_min_distances:.3f}m")
    print(f"  平均近距离警告次数 (Avg Close Calls): {avg_close_calls:.1f}")
    
    print("\n【导航时间相关指标】(单位: 秒)")
    print(f"  平均航行时间 (Avg Navigation Time): {avg_nav_time:.2f}s")
    print(f"  航行时间标准差 (Std Navigation Time): {std_nav_time:.2f}s")
    print(f"  成功回合数: {len(stats['nav_times'])}")
    
    if stats['nav_times']:
        print(f"  最短导航时间: {np.min(stats['nav_times']):.2f}s")
        print(f"  最长导航时间: {np.max(stats['nav_times']):.2f}s")
    
    print("\n" + "="*60)
    
    # 返回统计结果以供进一步分析
    return stats


if __name__ == '__main__':
    stats = run_collision_avoidance_test()
