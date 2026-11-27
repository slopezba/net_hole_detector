#!/usr/bin/env python3
"""ROS 2 perception: infer and estimate scale on the same camera frame."""
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose, PoseStamped
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from tf2_geometry_msgs import do_transform_pose
from tf2_ros import Buffer, TransformException, TransformListener
from ultralytics import YOLO

from net_hole_detector.msg import (
    BoundingBox, BoundingBoxArray, Detection3D, Detection3DArray, NetStats,
)
from net_hole_detector_core.camera_geometry import CameraGeometry
from net_hole_detector_core.scale_estimator import ScaleEstimator
from net_hole_detector_core.selection import select_detection


class NetHoleDetectorNode(Node):
    def __init__(self):
        super().__init__('net_hole_detector')
        defaults = {
            'model_path': 'weights/yolov8_hole_detector_5_best.pt',
            'image_transport': 'raw', 'is_rectified': False,
            'calibration_file': '', 'camera_frame': '',
            'target_frame': 'world_ned', 'tf_timeout_s': 0.2,
            'confidence_weight_percent': 50.0, 'distance_scale_m': 1.0,
            'confidenceThreshold': 0.4, 'period': 0.5,
            'max_detections': 5, 'device': 'cpu', 'input_size': 640,
            'mesh_cell_size_m': 0.015,
            'use_clahe': False, 'clip_limit': 2.5, 'grid_size': 8,
            'blur_kernel': 7, 'morph_kernel': 5, 'thresh_block_size': 41,
            'thresh_c': 5.0, 'min_area_px': 25.0, 'max_percent_area': 0.1,
        }
        self.declare_parameters('', list(defaults.items()))
        self.p = {key: self.get_parameter(key).value for key in defaults}
        if self.p['image_transport'] not in ('raw', 'compressed'):
            raise ValueError('image_transport must be raw or compressed')
        if not self.p['target_frame'] or self.p['tf_timeout_s'] < 0:
            raise ValueError('target_frame must be nonempty and tf_timeout_s nonnegative')
        select_detection([], self.p['confidence_weight_percent'], self.p['distance_scale_m'])
        if not 0 <= self.p['confidenceThreshold'] <= 1:
            raise ValueError('confidenceThreshold must be between 0 and 1')
        if (self.p['period'] < 0 or self.p['mesh_cell_size_m'] <= 0
                or self.p['max_detections'] < 1 or self.p['input_size'] < 32
                or self.p['grid_size'] < 1 or self.p['clip_limit'] <= 0):
            raise ValueError('Invalid period, mesh size, detection limit or image settings')
        share = Path(get_package_share_directory('net_hole_detector'))
        model_path = Path(self.p['model_path']).expanduser()
        if not model_path.is_absolute():
            model_path = share / model_path
        if not model_path.is_file():
            raise FileNotFoundError(f'Model weights not found: {model_path}')
        self.get_logger().info(f'Loading weights: {model_path}')
        self.model = YOLO(str(model_path))
        self.geo = CameraGeometry(self.p['calibration_file'] or None)
        self.geo.select_matrix(self.p['is_rectified'])
        self.estimator = ScaleEstimator(**{
            key: self.p[key] for key in (
                'blur_kernel', 'morph_kernel', 'thresh_block_size', 'thresh_c',
                'min_area_px', 'max_percent_area',
            )
        })
        self.bridge = CvBridge()
        self.clahe = cv2.createCLAHE(
            self.p['clip_limit'], (self.p['grid_size'], self.p['grid_size']))
        self.last_process_ns = None
        self.last_warning_ns = None
        self.tf_buffer = Buffer(node=self)
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.pub_boxes = self.create_publisher(BoundingBoxArray, 'detections', 1)
        self.pub_3d = self.create_publisher(Detection3DArray, 'detections_3d', 1)
        self.pub_pose = self.create_publisher(PoseStamped, 'selected_pose', 1)
        self.pub_stats = self.create_publisher(NetStats, 'net_stats', 1)
        self.image_pubs = {
            topic: self.create_publisher(Image, topic, 1) for topic in (
                'image_processed', 'debug_image', 'blobs/binary',
                'blobs/overlay', 'net_mask_yolo_fused',
            )
        }
        self.sub_info = self.create_subscription(
            CameraInfo, 'camera_info', self.on_info, qos_profile_sensor_data)
        compressed = self.p['image_transport'] == 'compressed'
        self.sub_image = self.create_subscription(
            CompressedImage if compressed else Image,
            'image/compressed' if compressed else 'image',
            self.on_image, qos_profile_sensor_data)

    def on_info(self, msg):
        self.geo.set_camera_info(msg)
        self.geo.select_matrix(self.p['is_rectified'])

    def publish_selected_pose(self, detections):
        index = select_detection(detections.detections,
                                 self.p['confidence_weight_percent'], self.p['distance_scale_m'])
        if index is None:
            return
        selected = detections.detections[index]
        position = Pose()
        position.position.x = selected.x
        position.position.y = selected.y
        position.position.z = selected.z
        position.orientation.w = 1.0
        try:
            if detections.header.frame_id != self.p['target_frame']:
                transform = self.tf_buffer.lookup_transform(
                    self.p['target_frame'], detections.header.frame_id,
                    Time.from_msg(detections.header.stamp),
                    timeout=Duration(seconds=self.p['tf_timeout_s']),
                )
                position = do_transform_pose(position, transform)
        except TransformException as exc:
            self.get_logger().warning(
                f'Cannot publish selected pose in {self.p["target_frame"]}: {exc}',
                throttle_duration_sec=2.0,
            )
            return
        output = PoseStamped()
        output.header = deepcopy(detections.header)
        output.header.frame_id = self.p['target_frame']
        output.pose.position = position.position
        # Fixed in the output frame: local X -> -X, Y -> -Y, Z -> +Z.
        # Apply after TF so wrist rotation cannot change this orientation.
        output.pose.orientation.x = 0.0
        output.pose.orientation.y = 0.0
        output.pose.orientation.z = 1.0
        output.pose.orientation.w = 0.0
        self.pub_pose.publish(output)

    def publish_image(self, topic, frame, header, encoding='bgr8'):
        if frame is not None and self.image_pubs[topic].get_subscription_count():
            msg = self.bridge.cv2_to_imgmsg(frame, encoding)
            msg.header = header
            self.image_pubs[topic].publish(msg)

    def warn_projection(self):
        now = self.get_clock().now().nanoseconds
        if (self.last_warning_ns is None or now < self.last_warning_ns
                or now - self.last_warning_ns >= 2_000_000_000):
            self.get_logger().warning(
                '3D unavailable: need valid calibration matching image resolution '
                'and a valid net scale. Publishing an empty detections_3d array.')
            self.last_warning_ns = now

    def on_image(self, msg):
        now = self.get_clock().now().nanoseconds
        if (self.last_process_ns is not None and now >= self.last_process_ns
                and now - self.last_process_ns < self.p['period'] * 1e9):
            return
        self.last_process_ns = now
        try:
            self.process_image(msg)
        except Exception as exc:
            self.get_logger().error(f'Image processing failed: {exc}')

    def process_image(self, msg):
        if self.p['image_transport'] == 'compressed':
            image = self.bridge.compressed_imgmsg_to_cv2(msg, 'bgr8')
        else:
            image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        if image is None or not image.size:
            raise ValueError('Empty input image')
        if self.p['use_clahe']:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
            image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        height, width = image.shape[:2]
        result = self.model.predict(
            image, verbose=False, conf=self.p['confidenceThreshold'],
            max_det=self.p['max_detections'], imgsz=self.p['input_size'],
            device=self.p['device'],
        )[0]
        boxes_msg = BoundingBoxArray()
        boxes_msg.header = msg.header
        boxes_px = []
        if result.boxes is not None:
            coordinates = result.boxes.xywhn.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            for coords, score, class_id in zip(coordinates, scores, classes):
                x, y, w, h = (float(v) for v in coords)
                boxes_msg.boxes.append(BoundingBox(
                    class_id=str(int(class_id)), score=float(score), x=x, y=y, w=w, h=h))
                boxes_px.append(((x - w / 2) * width, (y - h / 2) * height,
                                 w * width, h * height))
        self.pub_boxes.publish(boxes_msg)
        scale, area, binary, fused, overlay = self.estimator.get_scale_and_images(
            image, real_area_m2=self.p['mesh_cell_size_m'] ** 2, yolo_bboxes=boxes_px)
        valid_scale = scale is not None and np.isfinite(scale) and scale > 0
        if valid_scale:
            stats = NetStats()
            stats.header = msg.header
            stats.scale_m_per_px = float(scale)
            stats.median_hole_area_px = float(area)
            stats.median_hole_area_m2 = float(area * scale ** 2)
            self.pub_stats.publish(stats)

        output = Detection3DArray()
        output.header = deepcopy(msg.header)
        # Coordinates remain in the optical frame; this is only a frame label.
        if self.p['camera_frame']:
            output.header.frame_id = self.p['camera_frame']
        calibrated = (self.geo.is_calibrated
                      and self.geo.img_w == width and self.geo.img_h == height)
        debug = image.copy()
        if calibrated and valid_scale:
            z = self.geo.get_z_distance(scale)
            for box, (left, top, w_px, h_px) in zip(boxes_msg.boxes, boxes_px):
                u, v = box.x * width, box.y * height
                # Raw pixels must be undistorted before pinhole projection.
                if not self.p['is_rectified'] and self.geo.dist_coeffs.size:
                    uv = cv2.undistortPoints(
                        np.array([[[u, v]]], dtype=np.float64),
                        self.geo.k_matrix, self.geo.dist_coeffs,
                        P=self.geo.k_matrix,
                    )[0, 0]
                    u, v = float(uv[0]), float(uv[1])
                point = self.geo.project_pixel_to_3d(u, v, z)
                real_w, real_h = self.geo.get_object_dimensions(box.w, box.h, z)
                output.detections.append(Detection3D(
                    class_id=box.class_id, score=box.score,
                    x=float(point[0]), y=float(point[1]), z=float(point[2]),
                    width=float(real_w), height=float(real_h),
                ))
        else:
            self.warn_projection()
        for box, (left, top, w_px, h_px) in zip(boxes_msg.boxes, boxes_px):
            a = (int(left), int(top))
            b = (int(left + w_px), int(top + h_px))
            cv2.rectangle(debug, a, b, (0, 255, 0), 2)
            cv2.putText(debug, f'{box.class_id} {box.score:.2f}', a,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        self.pub_3d.publish(output)
        self.publish_selected_pose(output)
        self.publish_image('image_processed', image, msg.header)
        self.publish_image('debug_image', debug, msg.header)
        self.publish_image('blobs/binary', binary, msg.header, 'mono8')
        self.publish_image('blobs/overlay', overlay, msg.header)
        self.publish_image('net_mask_yolo_fused', fused, msg.header, 'mono8')


def main(args=None):
    rclpy.init(args=args)
    node = None
    executor = MultiThreadedExecutor(num_threads=2)
    try:
        node = NetHoleDetectorNode()
        # TF callbacks must run while image processing waits for the image-time TF.
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
