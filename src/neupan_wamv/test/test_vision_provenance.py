"""Keep static-buoy hints separate from YOLO and legacy point clouds."""
from types import SimpleNamespace

import numpy as np
import pytest
from builtin_interfaces.msg import Time
from sensor_msgs_py import point_cloud2 as pc2

from neupan_wamv.vision_detector_node import VisionDetectorNode, bgr_to_imgmsg


def detector_node(static_hsv=True):
    node = VisionDetectorNode.__new__(VisionDetectorNode)
    node.detector = 'both'
    node.hsv_static_obstacles = static_hsv
    node.yolo = object()
    node.use_mock_bbox = False
    node.detect_hsv = lambda frame: [(1, 2, 3, 4)]
    node.detect_yolo = lambda frame: [(5, 6, 7, 8)]
    node.base_frame = 'wamv/base_link'
    node.clouds = []
    node.cloud_pub = SimpleNamespace(publish=node.clouds.append)
    node._logger = SimpleNamespace(info=lambda *args, **kwargs: None)
    return node


def test_detection_keeps_bbox_interface_and_marks_only_explicit_static_hsv():
    node = detector_node()
    frame = np.zeros((80, 100, 3), dtype=np.uint8)
    assert node.detect(frame) == [(1, 2, 3, 4), (5, 6, 7, 8)]
    assert node._bbox_static_hints == [1.0, 0.0]
    node.hsv_static_obstacles = False
    node.detect(frame)
    assert node._bbox_static_hints == [0.0, 0.0]
    node.yolo = None
    node.detect_hsv = lambda frame: []
    node.use_mock_bbox = True
    assert len(node.detect(frame)) == 1
    assert node._bbox_static_hints == [0.0]
    node.use_mock_bbox = False
    assert node.detect(frame) == []
    assert node._bbox_static_hints == []


def test_process_image_propagates_bbox_hint_to_each_ranged_point():
    node = detector_node()
    node.bridge = None
    node.depth_img = None
    node.bbox_to_base = lambda bbox: [[float(bbox[0]), 2., 0.], [float(bbox[0]), 3., 0.]]
    debug = []
    node.publish_debug = lambda frame, bboxes, points, stamp: debug.append((bboxes, points))
    image = bgr_to_imgmsg(np.zeros((80, 100, 3), dtype=np.uint8), Time(sec=19), 'camera')
    node.process_image(image)
    cloud = node.clouds[-1]
    values = pc2.read_points_numpy(cloud, field_names=('x', 'y', 'z', 'static_hint'))
    np.testing.assert_array_equal(values[:, 3], [1., 1., 0., 0.])
    np.testing.assert_array_equal(pc2.read_points_numpy(cloud, field_names=('x', 'y', 'z')),
                                  np.array(debug[-1][1]))
    assert cloud.header.stamp.sec == 19 and cloud.header.frame_id == node.base_frame

    # A legacy detector override cannot accidentally reuse last frame's hints.
    node.detect = lambda frame: [(1, 2, 3, 4)]
    node.process_image(image)
    np.testing.assert_array_equal(
        pc2.read_points_numpy(node.clouds[-1], field_names=('static_hint',)), [[0.], [0.]])


def test_legacy_publish_call_and_empty_cloud_have_no_static_claim():
    node = detector_node()
    node.publish_cloud([[1., 2., 3.]], Time())
    np.testing.assert_array_equal(
        pc2.read_points_numpy(node.clouds[-1], field_names=('static_hint',)), [[0.]])
    node.publish_cloud([], Time())
    assert node.clouds[-1].width == 0
    assert [f.name for f in node.clouds[-1].fields] == ['x', 'y', 'z', 'static_hint']


def test_publish_rejects_misaligned_hints():
    node = detector_node()
    with pytest.raises(ValueError, match='static hints'):
        node.publish_cloud([[1., 2., 3.]], Time(), [])
