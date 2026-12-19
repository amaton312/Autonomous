#!/usr/bin/env python3

import math

import cv2
import message_filters
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray


CLASSES = {
    "0": ("blue", (255, 80, 40)),
    "1": ("yellow", (0, 220, 255)),
    "2": ("orange", (0, 140, 255)),
}


def draw_detections(frame, detections):
    height, width = frame.shape[:2]
    count = 0

    for detection in detections:
        if not detection.results:
            continue

        bbox = detection.bbox
        cx = bbox.center.position.x
        cy = bbox.center.position.y
        if not all(math.isfinite(value) for value in (cx, cy, bbox.size_x, bbox.size_y)):
            continue

        x1 = max(0, round(cx - bbox.size_x / 2))
        y1 = max(0, round(cy - bbox.size_y / 2))
        x2 = min(width - 1, round(cx + bbox.size_x / 2))
        y2 = min(height - 1, round(cy + bbox.size_y / 2))
        if x2 <= x1 or y2 <= y1:
            continue

        result = detection.results[0].hypothesis
        label, color = CLASSES.get(result.class_id, (result.class_id, (255, 255, 255)))
        caption = f"{label} {result.score:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text_position = (x1, max(18, y1 - 5))
        cv2.putText(frame, caption, text_position, cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, caption, text_position, cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)
        count += 1

    cv2.putText(frame, f"Cones: {count}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, f"Cones: {count}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


class ConeOverlayNode(Node):
    def __init__(self):
        super().__init__("cone_overlay_node")
        self.bridge = CvBridge()
        self.image_sub = message_filters.Subscriber(
            self, Image, "/sim/camera/image_raw", qos_profile=qos_profile_sensor_data
        )
        self.detection_sub = message_filters.Subscriber(
            self, Detection2DArray, "/cone_detections", qos_profile=10
        )
        # The detector copies the input image's timestamp to its detections.
        self.sync = message_filters.TimeSynchronizer(
            [self.image_sub, self.detection_sub], queue_size=20
        )
        self.sync.registerCallback(self.image_callback)
        self.overlay_pub = self.create_publisher(Image, "/debug/cone_overlay", 10)
        self.get_logger().info("Publishing camera detections on /debug/cone_overlay")

    def image_callback(self, image_msg, detection_msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(image_msg, desired_encoding="bgr8").copy()
            draw_detections(frame, detection_msg.detections)
            overlay = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        except CvBridgeError as error:
            self.get_logger().warning(f"Could not convert camera image: {error}")
            return

        overlay.header = image_msg.header
        self.overlay_pub.publish(overlay)


def main(args=None):
    rclpy.init(args=args)
    node = ConeOverlayNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
