"""
Vision obstacle detector for the WAM-V USV (mock detector + IPM ranging).

Pipeline:
    1. subscribe the bow camera image + camera_info (intrinsics fx/fy/cx/cy)
    2. detect obstacles with an HSV color-threshold mock detector
       (placeholder for a future YOLO model -- same BBox interface)
    3. inverse perspective mapping (IPM): assume the obstacle sits on the
       water plane (z = water_z in base frame); cast a ray through the
       bottom-center pixel of each BBox, rotate it from the optical frame
       through the camera pitch into wamv/base_link, and intersect it with
       the water plane to recover a pseudo-3D point (x, y, water_z)
    4. publish the points as PointCloud2 in the base frame, plus a debug
       image with the detections drawn

Subscribes:
    /wamv/sensors/camera/front/image        (sensor_msgs/Image)
    /wamv/sensors/camera/front/camera_info  (sensor_msgs/CameraInfo)

Publishes:
    /wamv/perception/vision_obstacles       (sensor_msgs/PointCloud2, base frame)
    /wamv/perception/detection_image        (sensor_msgs/Image, debug)
"""

import math
import os
from pathlib import Path

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2 as pc2

# cv_bridge ships a compiled extension built against the system numpy (1.x);
# under the venv numpy 2.x it may fail to import -- fall back to a manual
# numpy decoder for the simple rgb8/bgr8 encodings used by the gz camera.
try:
    from cv_bridge import CvBridge
    _HAS_CV_BRIDGE = True
except Exception:
    _HAS_CV_BRIDGE = False


def imgmsg_to_bgr(msg: Image):
    """Decode sensor_msgs/Image (rgb8/bgr8/bgra8/rgba8) to a BGR ndarray."""
    channels = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4}.get(msg.encoding)
    if channels is None:
        raise ValueError(f'unsupported encoding: {msg.encoding}')
    img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, channels)
    if msg.encoding.startswith('rgb'):
        img = img[:, :, [2, 1, 0]]
    else:
        img = img[:, :, :3].copy()
    return img


def bgr_to_imgmsg(img, stamp, frame_id):
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height, msg.width = img.shape[:2]
    msg.encoding = 'bgr8'
    msg.step = msg.width * 3
    msg.data = np.ascontiguousarray(img).tobytes()
    return msg


class VisionDetectorNode(Node):

    def __init__(self):
        super().__init__('vision_detector')

        # ---------------- parameters ----------------
        self.declare_parameter('image_topic', '/wamv/sensors/camera/front/image')
        self.declare_parameter('camera_info_topic', '/wamv/sensors/camera/front/camera_info')
        self.declare_parameter('depth_topic', '/wamv/sensors/camera/front/depth')
        self.declare_parameter('obstacle_topic', '/wamv/perception/vision_obstacles')
        self.declare_parameter('debug_image_topic', '/wamv/perception/detection_image')
        self.declare_parameter('base_frame', 'wamv/base_link')
        # camera mounting in base frame (from wamv.sdf front_camera_sensor pose)
        self.declare_parameter('cam_x', 0.75)
        self.declare_parameter('cam_y', 0.1)
        self.declare_parameter('cam_z', 1.5)
        self.declare_parameter('cam_pitch', 0.261799)   # rad, positive = looking down
        self.declare_parameter('water_z', 0.0)          # water plane height in base frame
        # detector backends:
        #   'hsv'    -- color threshold (orange buoys, not in COCO)
        #   'yolo26' -- Ultralytics YOLO26 (COCO classes, e.g. boat)
        #   'both'   -- run the two channels in parallel (default)
        self.declare_parameter('detector', 'both')
        # detection (HSV threshold detector, default: orange buoys)
        self.declare_parameter('hsv_lower', [5, 120, 120])
        self.declare_parameter('hsv_upper', [25, 255, 255])
        # YOLO26 channel
        self.declare_parameter('yolo_model', '')  # resolved relative to package share dir if empty
        self.declare_parameter('yolo_conf', 0.4)
        self.declare_parameter('yolo_imgsz', 416)
        self.declare_parameter('yolo_classes', [8])   # COCO ids to keep; 8=boat; [-1]=all
        self.declare_parameter('yolo_device', 'cpu')  # CUDA is flaky on this machine
        # ranging backend:
        #   'depth' -- RGBD/stereo depth lookup (works for obstacles above the
        #              waterline too, unaffected by boat pitch)
        #   'ipm'   -- inverse perspective mapping (assumes obstacle on water z=0)
        #   'depth_ipm' -- depth when valid, fall back to IPM otherwise (default)
        self.declare_parameter('ranging', 'depth_ipm')
        self.declare_parameter('depth_patch', 5)        # px half-size of bbox-center depth sampling patch
        self.declare_parameter('min_bbox_area', 60)     # px^2, reject specks
        self.declare_parameter('max_range', 60.0)       # m, reject far/unreliable points
        # reject IPM points closer than this: the bow of the hull itself appears
        # at the bottom of the tilted camera image and must not become a phantom
        # obstacle glued to the boat
        self.declare_parameter('min_range', 4.0)
        self.declare_parameter('points_per_bbox', 3)    # sample N points along the bbox bottom edge
        self.declare_parameter('process_rate', 10.0)    # Hz, throttle the 30 Hz image stream
        self.declare_parameter('use_mock_bbox', False)  # inject a fake detection (pipeline test)
        # cv_bridge's compiled extension is built against the system numpy 1.x and
        # SEGFAULTS (not raises) under the venv numpy 2.x -- keep it opt-in only
        self.declare_parameter('use_cv_bridge', False)

        self.base_frame = self.get_parameter('base_frame').value
        self.cam_pos = np.array([
            self.get_parameter('cam_x').value,
            self.get_parameter('cam_y').value,
            self.get_parameter('cam_z').value,
        ]).reshape(3, 1)
        pitch = self.get_parameter('cam_pitch').value
        self.water_z = self.get_parameter('water_z').value
        self.hsv_lower = np.array(self.get_parameter('hsv_lower').value, dtype=np.uint8)
        self.hsv_upper = np.array(self.get_parameter('hsv_upper').value, dtype=np.uint8)
        self.min_bbox_area = self.get_parameter('min_bbox_area').value
        self.max_range = self.get_parameter('max_range').value
        self.min_range = self.get_parameter('min_range').value
        self.points_per_bbox = int(self.get_parameter('points_per_bbox').value)
        self.min_period = 1.0 / self.get_parameter('process_rate').value
        self.use_mock_bbox = self.get_parameter('use_mock_bbox').value
        self.ranging = self.get_parameter('ranging').value
        self.depth_patch = int(self.get_parameter('depth_patch').value)
        self.depth_img = None  # latest depth frame (float32 metres, HxW)

        # rotation optical frame -> camera body frame
        # (optical: x right, y down, z forward; body: x forward, y left, z up)
        R_body_optical = np.array([[0.0, 0.0, 1.0],
                                   [-1.0, 0.0, 0.0],
                                   [0.0, -1.0, 0.0]])
        # camera body frame -> base frame: pitch about +y (positive pitch looks down)
        c, s = math.cos(pitch), math.sin(pitch)
        R_base_body = np.array([[c, 0.0, s],
                                [0.0, 1.0, 0.0],
                                [-s, 0.0, c]])
        self.R_base_optical = R_base_body @ R_body_optical

        # intrinsics, filled by camera_info
        self.fx = self.fy = self.cx = self.cy = None

        self.detector = self.get_parameter('detector').value
        self.yolo = None
        if self.detector in ('yolo26', 'both'):
            from ultralytics import YOLO  # lazy import: only when the channel is enabled
            self.yolo_conf = self.get_parameter('yolo_conf').value
            self.yolo_imgsz = int(self.get_parameter('yolo_imgsz').value)
            self.yolo_device = self.get_parameter('yolo_device').value
            classes = list(self.get_parameter('yolo_classes').value)
            self.yolo_classes = None if -1 in classes else classes
            # Resolve model path: absolute as-is, otherwise under the package
            # share dir (install/neupan_wamv/share/neupan_wamv/models). Using
            # __file__ would break on ament_python installs (site-packages).
            model_path = self.get_parameter('yolo_model').value
            if not model_path or not os.path.isabs(model_path):
                share_dir = Path(get_package_share_directory('neupan_wamv'))
                model_path = str(share_dir / 'models' / (model_path or 'yolo26n.pt'))
            self.yolo = YOLO(model_path)
            # warmup so the first real frame is not hit by lazy initialization
            self.yolo.predict(np.zeros((64, 64, 3), dtype=np.uint8),
                              imgsz=self.yolo_imgsz, device=self.yolo_device, verbose=False)
            self.get_logger().info(
                f'YOLO26 channel ready: imgsz={self.yolo_imgsz}, conf={self.yolo_conf}, '
                f'classes={self.yolo_classes}, device={self.yolo_device}')

        use_cv_bridge = self.get_parameter('use_cv_bridge').value
        self.bridge = CvBridge() if (use_cv_bridge and _HAS_CV_BRIDGE) else None
        if self.bridge is None:
            self.get_logger().info('using the manual numpy image decoder (cv_bridge disabled)')
        self.last_stamp_sec = -1.0

        # ---------------- ROS interfaces ----------------
        sensor_qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(
            CameraInfo, self.get_parameter('camera_info_topic').value,
            self.camera_info_callback, sensor_qos)
        self.create_subscription(
            Image, self.get_parameter('image_topic').value,
            self.image_callback, sensor_qos)
        if self.ranging in ('depth', 'depth_ipm'):
            self.create_subscription(
                Image, self.get_parameter('depth_topic').value,
                self.depth_callback, sensor_qos)

        self.cloud_pub = self.create_publisher(
            PointCloud2, self.get_parameter('obstacle_topic').value, 5)
        self.debug_pub = self.create_publisher(
            Image, self.get_parameter('debug_image_topic').value, 2)

        self.get_logger().info(
            f'vision detector ready: ranging={self.ranging}, pitch={pitch:.3f} rad, '
            f'cam height={self.cam_pos[2,0]:.2f} m, max range={self.max_range} m, '
            f'waiting for camera_info...')

    # ---------------- callbacks ----------------

    def camera_info_callback(self, msg: CameraInfo):
        if self.fx is None:
            self.fx, self.fy = msg.k[0], msg.k[4]
            self.cx, self.cy = msg.k[2], msg.k[5]
            self.get_logger().info(
                f'camera intrinsics: fx={self.fx:.1f} fy={self.fy:.1f} '
                f'cx={self.cx:.1f} cy={self.cy:.1f}')

    def depth_callback(self, msg: Image):
        # gz rgbd depth is 32FC1 in metres; manual decode avoids cv_bridge
        if msg.encoding in ('32FC1', '32FC'):
            depth = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width)
        elif msg.encoding == '16UC1':
            depth = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width) * 1e-3
        else:
            self.get_logger().warn(f'unsupported depth encoding: {msg.encoding}', once=True)
            return
        self.depth_img = depth

    def image_callback(self, msg: Image):
        if self.fx is None:
            return

        # throttle: the camera runs at 30 Hz, the planner only needs ~10 Hz
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if stamp < self.last_stamp_sec:
            # sim time jumped backwards (Gazebo world reset) -- re-arm the
            # throttle, otherwise every frame is rejected until a restart
            self.get_logger().warn('sim time jumped backwards (world reset?), re-arming throttle')
            self.last_stamp_sec = -1.0
        if stamp - self.last_stamp_sec < self.min_period:
            return
        self.last_stamp_sec = stamp

        if self.bridge is not None:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        else:
            frame = imgmsg_to_bgr(msg)

        bboxes = self.detect(frame)

        points = []
        self._dbg_src = []  # per-point ranging source for diagnostics
        for bbox in bboxes:
            points += self.bbox_to_base(bbox)

        if bboxes:
            depth_state = 'no-depth-msg' if self.depth_img is None else 'depth-ok'
            srcs = ','.join(self._dbg_src) if self._dbg_src else 'none'
            self.get_logger().info(
                f'{len(bboxes)} bbox -> {len(points)} pts | depth:{depth_state} | src:{srcs}',
                throttle_duration_sec=1.0)

        self.publish_cloud(points, msg.header.stamp)
        self.publish_debug(frame, bboxes, points, msg.header.stamp)

    # ---------------- ranging (depth-first, IPM fallback) ----------------

    def bbox_to_base(self, bbox):
        """Map a detection bbox to base-frame obstacle point(s)."""
        # depth ranging: deproject the bbox-center pixel using the depth patch
        if self.ranging in ('depth', 'depth_ipm') and self.depth_img is not None:
            x, y, w, h = bbox
            u, v = x + w / 2.0, y + h / 2.0
            z = self.sample_depth(u, v)
            if z is not None:
                p = self.depth_pixel_to_base(u, v, z)
                if p is not None:
                    self._dbg_src.append(f'depth@{z:.1f}m')
                    return [p]
            if self.ranging == 'depth':
                return []  # depth-only mode: no fallback

        if self.ranging == 'depth':
            return []

        # IPM fallback: sample the bbox bottom edge (waterline contact)
        x, y, w, h = bbox
        n = max(1, self.points_per_bbox)
        us = np.linspace(x + 0.15 * w, x + 0.85 * w, n)
        v = y + h
        pts = []
        for u in us:
            p = self.pixel_to_base(u, v)
            if p is not None:
                pts.append(p)
        if pts:
            self._dbg_src.append('ipm')
        return pts

    def sample_depth(self, u, v):
        """Median valid depth in a small patch around (u, v), or None."""
        H, W = self.depth_img.shape
        ui, vi, r = int(round(u)), int(round(v)), self.depth_patch
        u0, u1 = max(0, ui - r), min(W, ui + r + 1)
        v0, v1 = max(0, vi - r), min(H, vi + r + 1)
        if u0 >= u1 or v0 >= v1:
            return None
        patch = self.depth_img[v0:v1, u0:u1].ravel()
        patch = patch[np.isfinite(patch) & (patch > 0.0)]
        if patch.size < 3:
            return None
        return float(np.median(patch))

    def depth_pixel_to_base(self, u, v, z):
        """Deproject a pixel + depth to a base-frame point (works off-water too)."""
        d_optical = np.array([[(u - self.cx) / self.fx * z],
                              [(v - self.cy) / self.fy * z],
                              [z]])
        p = self.cam_pos + self.R_base_optical @ d_optical
        rng = math.hypot(p[0, 0], p[1, 0])
        if rng > self.max_range or rng < self.min_range:
            return None
        # project onto the water plane: NeuPAN consumes a 2D point cloud,
        # the (x, y) is what matters for collision avoidance
        return np.array([p[0, 0], p[1, 0], self.water_z])

    # ---------------- detection (hsv + yolo26 dual channel) ----------------

    def detect(self, frame):
        """Run the enabled detector channels, return [(x, y, w, h), ...] bboxes."""
        bboxes = []

        if self.detector in ('hsv', 'both'):
            bboxes += self.detect_hsv(frame)
        if self.yolo is not None:
            bboxes += self.detect_yolo(frame)

        if not bboxes and self.use_mock_bbox:
            # fixed fake detection at the image center-bottom area (pipeline test)
            h_img, w_img = frame.shape[:2]
            bboxes.append((w_img // 2 - 40, int(h_img * 0.62), 80, 60))

        return bboxes

    def detect_hsv(self, frame):
        """HSV color-threshold channel (orange buoys, classes missing from COCO)."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        bboxes = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w * h >= self.min_bbox_area:
                bboxes.append((x, y, w, h))
        return bboxes

    def detect_yolo(self, frame):
        """YOLO26 channel (COCO classes, NMS-free end-to-end inference)."""
        results = self.yolo.predict(
            frame, imgsz=self.yolo_imgsz, conf=self.yolo_conf,
            classes=self.yolo_classes, device=self.yolo_device, verbose=False)

        bboxes = []
        for xyxy in results[0].boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = xyxy[:4]
            w, h = int(x2 - x1), int(y2 - y1)
            if w * h >= self.min_bbox_area:
                bboxes.append((int(x1), int(y1), w, h))
        return bboxes

    # ---------------- IPM: pixel -> base-frame water-plane point ----------------

    def pixel_to_base(self, u, v):
        """
        Cast the pixel ray onto the water plane z = water_z (base frame).
        Returns np.array([x, y, water_z]) or None if the ray does not hit the
        plane in front of the camera (above horizon) or exceeds max_range.
        """
        d_optical = np.array([[(u - self.cx) / self.fx],
                              [(v - self.cy) / self.fy],
                              [1.0]])
        d_base = self.R_base_optical @ d_optical

        dz = d_base[2, 0]
        if dz > -1e-6:
            return None  # ray points at/above the horizon, never hits the water

        s = (self.water_z - self.cam_pos[2, 0]) / dz
        p = self.cam_pos + s * d_base

        rng = math.hypot(p[0, 0], p[1, 0])
        if rng > self.max_range or rng < self.min_range:
            return None

        return np.array([p[0, 0], p[1, 0], self.water_z])

    # ---------------- publishers ----------------

    def publish_cloud(self, points, stamp):
        header_cloud = PointCloud2().header
        header_cloud.frame_id = self.base_frame
        header_cloud.stamp = stamp
        cloud = pc2.create_cloud_xyz32(header_cloud, points)
        self.cloud_pub.publish(cloud)

    def publish_debug(self, frame, bboxes, points, stamp):
        if self.debug_pub.get_subscription_count() == 0:
            return

        debug = frame.copy()
        for (x, y, w, h) in bboxes:
            cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 255, 0), 2)
        for i, p in enumerate(points):
            cv2.putText(debug, f'({p[0]:.1f}, {p[1]:.1f})m', (10, 30 + 25 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if self.bridge is not None:
            msg = self.bridge.cv2_to_imgmsg(debug, encoding='bgr8')
            msg.header.stamp = stamp
            msg.header.frame_id = self.base_frame
        else:
            msg = bgr_to_imgmsg(debug, stamp, self.base_frame)
        self.debug_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = VisionDetectorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()


if __name__ == '__main__':
    main()
