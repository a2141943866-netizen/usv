"""Inspect the actual launch actions without starting ROS or Gazebo processes."""
import ast
import importlib.util
from pathlib import Path

from launch.actions import EmitEvent
from launch.events import Shutdown
from launch_ros.actions import Node


ROOT = Path(__file__).resolve().parents[3]


def navigation_guard():
    path = ROOT/'src/neupan_wamv/launch/neupan_wamv.launch.py'
    spec = importlib.util.spec_from_file_location('navigation_launch_contract', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    actions = module.generate_launch_description().entities
    return next(action for action in actions if isinstance(action, Node)
                and action.node_executable == 'thrust_guard')


def test_guard_exit_requests_shutdown_of_the_whole_navigation_launch():
    guard = navigation_guard()
    assert any(isinstance(action, EmitEvent) and isinstance(action.event, Shutdown)
               for action in guard.get_sub_entities()), 'A dead guard cannot revoke cached Gazebo thrust'


def test_ground_truth_pose_remap_uses_the_pose_topic_actually_bridged():
    path = ROOT/'src/wamv_gz/launch/wamv_launch.py'
    tree = ast.parse(path.read_text())
    bridge = next(item for item in ast.walk(tree) if isinstance(item, ast.Call)
                  and isinstance(item.func, ast.Name) and item.func.id == 'Node')
    keywords = {item.arg: item.value for item in bridge.keywords}
    arguments = ast.literal_eval(keywords['arguments'])
    remappings = dict(ast.literal_eval(keywords['remappings']))
    pose = next(argument.split('@')[0] for argument in arguments
                if 'tf2_msgs/msg/TFMessage' in argument)
    assert remappings.get(pose) == '/wamv/ground_truth/pose'
    assert remappings.get(pose) != '/tf', 'The controller owns map-to-base TF'
