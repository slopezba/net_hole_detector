"""Non-building tests for geometry, empty frames and synchronized output."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np
import pytest
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped, TransformStamped
from tf2_ros import TransformException
from std_msgs.msg import Header

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from net_hole_detector_core.camera_geometry import CameraGeometry
from net_hole_detector_core.scale_estimator import ScaleEstimator
from net_hole_detector_core.selection import select_detection


def camera_info(width=640, height=360, focal=400.0):
    return SimpleNamespace(
        width=width, height=height, d=[0.0] * 5,
        k=[focal, 0., width / 2, 0., focal, height / 2, 0., 0., 1.],
        p=[focal, 0., width / 2, 0., 0., focal, height / 2, 0., 0., 0., 1., 0.],
    )


def test_ros2_camera_info_and_projection():
    geo = CameraGeometry()
    geo.set_camera_info(camera_info())
    geo.select_matrix(False)
    assert geo.is_calibrated
    assert geo.get_z_distance(0.0025) == pytest.approx(1.0)
    assert geo.project_pixel_to_3d(360, 200, 1.0) == pytest.approx([0.1, 0.05, 1.0])
    assert geo.get_object_dimensions(0.25, 0.2, 1.0) == pytest.approx([0.4, 0.18])


def test_uncalibrated_camera_rejected():
    geo = CameraGeometry()
    geo.set_camera_info(camera_info(focal=0.0))
    geo.select_matrix(False)
    assert not geo.is_calibrated


def test_rectified_camera_selects_projection():
    info = camera_info()
    info.p[0] = info.p[5] = 500.0
    geo = CameraGeometry()
    geo.set_camera_info(info)
    geo.select_matrix(True)
    assert geo.fx == 500.0
    assert geo.fy == 500.0


def test_no_blobs_returns_five_values():
    estimator = ScaleEstimator()
    assert estimator.get_scale_and_images(np.zeros((100, 100, 3), np.uint8)) == (
        None, None, None, None, None)


def test_net_scale_changes_with_physical_cell_size():
    image = np.zeros((200, 200, 3), np.uint8)
    for y in range(10, 170, 30):
        for x in range(10, 170, 30):
            cv2.rectangle(image, (x, y), (x + 15, y + 15), (255, 255, 255), -1)
    estimator = ScaleEstimator()
    scale, area, binary, fused, overlay = estimator.get_scale_and_images(image)
    twice, *_ = estimator.get_scale_and_images(image, real_area_m2=0.03 ** 2)
    assert scale > 0 and area > 0
    assert twice == pytest.approx(scale * 2)
    assert binary.shape == fused.shape == image.shape[:2]
    assert overlay.shape == image.shape
    assert not fused.any()


@pytest.fixture
def pipeline(monkeypatch):
    # Only generated custom messages and inference are replaced. Tests run
    # without generating ROS interfaces or loading/downloading a model.
    messages = ModuleType('net_hole_detector.msg')

    class Message(SimpleNamespace):
        def __init__(self, **kwargs):
            super().__init__(header=None, boxes=[], detections=[])
            self.__dict__.update(kwargs)

    for name in ('BoundingBox', 'BoundingBoxArray', 'Detection3D', 'Detection3DArray', 'NetStats'):
        setattr(messages, name, Message)
    package = ModuleType('net_hole_detector')
    package.msg = messages
    monkeypatch.setitem(sys.modules, 'net_hole_detector', package)
    monkeypatch.setitem(sys.modules, 'net_hole_detector.msg', messages)
    model_module = ModuleType('ultralytics')
    model_module.YOLO = object
    monkeypatch.setitem(sys.modules, 'ultralytics', model_module)
    spec = importlib.util.spec_from_file_location('detector_under_test', ROOT / 'scripts/detector_node.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Publisher:
        def __init__(self):
            self.messages = []

        def publish(self, message):
            self.messages.append(deepcopy(message))

    class Tensor:
        def __init__(self, values):
            self.values = np.array(values)

        def cpu(self):
            return self

        def numpy(self):
            return self.values

    boxes = SimpleNamespace(xywhn=Tensor([[0.5, 0.5, 0.25, 0.2]]),
                            conf=Tensor([0.9]), cls=Tensor([0]))
    geo = CameraGeometry()
    geo.set_camera_info(camera_info())
    geo.select_matrix(False)
    node = SimpleNamespace(
        p={'image_transport': 'raw', 'use_clahe': False, 'confidenceThreshold': 0.4,
           'max_detections': 5, 'input_size': 640, 'device': 'cpu',
           'mesh_cell_size_m': 0.015, 'camera_frame': '', 'is_rectified': False,
           'target_frame': 'world_ned', 'tf_timeout_s': 0.2,
           'confidence_weight_percent': 50.0, 'distance_scale_m': 1.0},
        geo=geo, bridge=SimpleNamespace(imgmsg_to_cv2=lambda *args: np.zeros((360, 640, 3), np.uint8)),
        model=SimpleNamespace(predict=lambda *args, **kwargs: [SimpleNamespace(boxes=boxes)]),
        estimator=SimpleNamespace(get_scale_and_images=lambda *args, **kwargs: (0.0025, 36., None, None, None)),
        pub_boxes=Publisher(), pub_3d=Publisher(), pub_pose=Publisher(), pub_stats=Publisher(),
        publish_image=lambda *args: None, warn_projection=lambda: None,
    )
    identity = TransformStamped()
    identity.transform.rotation.w = 1.0
    node.tf_buffer = SimpleNamespace(lookup_transform=lambda *args, **kwargs: identity)
    node.warnings = []
    node.get_logger = lambda: SimpleNamespace(warning=lambda text, **kwargs: node.warnings.append(text))
    node.publish_selected_pose = lambda output: module.NetHoleDetectorNode.publish_selected_pose(node, output)
    return module.NetHoleDetectorNode.process_image, node


def test_frame_synchronized_output_and_no_stale_depth(pipeline):
    process, node = pipeline
    message = SimpleNamespace(header=Header(frame_id='optical', stamp=Time(sec=123)))
    process(node, message)
    assert len(node.pub_boxes.messages[-1].boxes) == 1
    detection = node.pub_3d.messages[-1].detections[0]
    assert [detection.x, detection.y, detection.z] == pytest.approx([0., 0., 1.])
    assert node.pub_3d.messages[-1].header == message.header
    assert node.pub_stats.messages[-1].header == message.header
    poses = node.pub_pose.messages[-1]
    assert poses.header.frame_id == 'world_ned'
    assert poses.header.stamp == message.header.stamp
    assert len(node.pub_pose.messages) == 1
    pose = poses.pose
    assert [pose.position.x, pose.position.y, pose.position.z] == pytest.approx([0., 0., 1.])
    q = pose.orientation
    assert [q.x, q.y, q.z, q.w] == [0., 0., 1., 0.]
    # A later image without a scale must not reuse the previous depth.
    node.estimator.get_scale_and_images = lambda *args, **kwargs: (None,) * 5
    process(node, message)
    assert node.pub_3d.messages[-1].detections == []
    assert len(node.pub_pose.messages) == 1
    assert len(node.pub_stats.messages) == 1


def test_calibration_resolution_mismatch_keeps_2d_only(pipeline):
    process, node = pipeline
    node.geo.img_w = 1280
    process(node, SimpleNamespace(header=Header(frame_id='optical', stamp=Time(sec=456))))
    assert len(node.pub_boxes.messages[-1].boxes) == 1
    assert node.pub_3d.messages[-1].detections == []
    assert node.pub_pose.messages == []


def test_compressed_input_preserves_header(pipeline):
    process, node = pipeline
    node.p['image_transport'] = 'compressed'
    node.bridge.compressed_imgmsg_to_cv2 = node.bridge.imgmsg_to_cv2
    message = SimpleNamespace(header=Header(frame_id='optical', stamp=Time(sec=789)))
    process(node, message)
    assert node.pub_boxes.messages[-1].header == message.header
    assert node.pub_3d.messages[-1].detections[0].z == pytest.approx(1.0)


def test_no_yolo_boxes_publishes_empty_arrays(pipeline):
    process, node = pipeline
    node.model.predict = lambda *args, **kwargs: [SimpleNamespace(boxes=None)]
    process(node, SimpleNamespace(header=Header(frame_id='optical', stamp=Time(sec=999))))
    assert node.pub_boxes.messages[-1].boxes == []
    assert node.pub_3d.messages[-1].detections == []
    assert node.pub_pose.messages == []


def test_world_poses_use_image_time_translation_and_rotation(pipeline):
    process, node = pipeline
    transform = TransformStamped()
    transform.transform.translation.x = 10.0
    transform.transform.translation.y = 20.0
    transform.transform.translation.z = 30.0
    transform.transform.rotation.y = np.sqrt(0.5)
    transform.transform.rotation.w = np.sqrt(0.5)
    calls = []

    def lookup(target, source, time, **kwargs):
        calls.append((target, source, time.nanoseconds))
        return transform

    node.tf_buffer.lookup_transform = lookup
    stamp = Time(sec=100, nanosec=123)
    process(node, SimpleNamespace(header=Header(frame_id='optical', stamp=stamp)))
    assert calls == [('world_ned', 'optical', 100_000_000_123)]
    world = node.pub_pose.messages[-1]
    assert world.header.frame_id == 'world_ned'
    assert world.header.stamp == stamp
    pose = world.pose
    assert [pose.position.x, pose.position.y, pose.position.z] == pytest.approx([11., 20., 30.])
    q = pose.orientation
    assert [q.x, q.y, q.z, q.w] == pytest.approx([0., 0., 1., 0.])
    # Detailed detections remain in the original optical frame.
    assert node.pub_3d.messages[-1].header.frame_id == 'optical'
    assert node.pub_3d.messages[-1].detections[0].z == pytest.approx(1.)


def test_unavailable_tf_skips_world_publication(pipeline):
    process, node = pipeline

    def missing(*args, **kwargs):
        raise TransformException('No image-time TF')

    node.tf_buffer.lookup_transform = missing
    process(node, SimpleNamespace(header=Header(frame_id='optical', stamp=Time(sec=100))))
    assert len(node.pub_3d.messages) == 1
    assert node.pub_pose.messages == []
    assert any('No image-time TF' in warning for warning in node.warnings)


def test_selection_percent_changes_winner():
    near = SimpleNamespace(x=0., y=0., z=0.5, score=0.5)
    confident = SimpleNamespace(x=0., y=0., z=3., score=0.99)
    assert select_detection([near, confident], 0.) == 0
    assert select_detection([near, confident], 100.) == 1
    assert select_detection([near, confident], 20.) == 0
    assert select_detection([near, confident], 80.) == 1


def test_selection_uses_camera_distance_and_rejects_invalid_candidates():
    off_axis = SimpleNamespace(x=10., y=0., z=1., score=0.8)
    centered = SimpleNamespace(x=0., y=0., z=2., score=0.8)
    invalid = SimpleNamespace(x=float('nan'), y=0., z=1., score=1.)
    assert select_detection([off_axis, centered, invalid], 0.) == 1
    assert select_detection([invalid]) is None
    assert select_detection([]) is None
    with pytest.raises(ValueError):
        select_detection([], 101.)
    with pytest.raises(ValueError):
        select_detection([], 50., 0.)


def test_fixed_orientation_axes_and_stability_when_wrist_rotates(pipeline):
    process, node = pipeline
    message = SimpleNamespace(header=Header(frame_id='optical', stamp=Time(sec=100)))
    process(node, message)
    first = node.pub_pose.messages[-1]
    transform = TransformStamped()
    transform.transform.rotation.y = float(np.sqrt(0.5))
    transform.transform.rotation.w = float(np.sqrt(0.5))
    node.tf_buffer.lookup_transform = lambda *args, **kwargs: transform
    process(node, message)
    second = node.pub_pose.messages[-1]
    assert first.pose.orientation == second.pose.orientation
    assert first.pose.position != second.pose.position
    q = second.pose.orientation
    rotation = np.array([
        [1 - 2*(q.y*q.y + q.z*q.z), 2*(q.x*q.y - q.w*q.z), 2*(q.x*q.z + q.w*q.y)],
        [2*(q.x*q.y + q.w*q.z), 1 - 2*(q.x*q.x + q.z*q.z), 2*(q.y*q.z - q.w*q.x)],
        [2*(q.x*q.z - q.w*q.y), 2*(q.y*q.z + q.w*q.x), 1 - 2*(q.x*q.x + q.y*q.y)],
    ])
    assert rotation[:, 0] == pytest.approx([-1., 0., 0.])
    assert rotation[:, 1] == pytest.approx([0., -1., 0.])
    assert rotation[:, 2] == pytest.approx([0., 0., 1.])
    assert np.linalg.det(rotation) == pytest.approx(1.)
