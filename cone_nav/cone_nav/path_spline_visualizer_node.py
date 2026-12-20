#!/usr/bin/env python3
"""Publish a top-down image of the path planner's actual spline and inputs."""

import math
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from visualization_msgs.msg import Marker, MarkerArray


WIDTH, HEIGHT = 1000, 740
PLOT_LEFT, PLOT_TOP, PLOT_RIGHT, PLOT_BOTTOM = 55, 65, 715, 690
BACKGROUND = (22, 24, 29)
GRID = (52, 56, 64)
TEXT = (218, 223, 232)
YELLOW = (0, 210, 255)
BLUE = (255, 130, 45)
PAIR = (125, 130, 140)
MIDPOINT = (218, 90, 255)
KNOT = (245, 245, 245)
SPLINE = (100, 230, 85)


def marker_points(message):
    """Read a single coherent planning snapshot from the planner's markers."""
    if message is None:
        return {}
    return {
        marker.ns: [(point.x, point.y) for point in marker.points]
        for marker in message.markers
        if marker.action == Marker.ADD
    }


def render_plan(points, waiting=False):
    frame = np.full((HEIGHT, WIDTH, 3), BACKGROUND, dtype=np.uint8)
    visible = [
        (x, y) for group in points.values() for x, y in group
        if math.isfinite(x) and math.isfinite(y)
    ]
    x_min = min(-1, math.floor(min((x for x, _ in visible), default=0) - 0.5))
    x_max = max(8, math.ceil(max((x for x, _ in visible), default=0) + 0.5))
    half_width = max(3, math.ceil(max((abs(y) for _, y in visible), default=0) + 0.5))
    scale = min((PLOT_RIGHT - PLOT_LEFT) / (2 * half_width),
                (PLOT_BOTTOM - PLOT_TOP) / (x_max - x_min))
    origin_x = (PLOT_LEFT + PLOT_RIGHT) / 2
    origin_y = PLOT_BOTTOM + x_min * scale

    def pixel(point):
        # ROS base_link: +X forward (up on screen), +Y left.
        x, y = point
        return round(origin_x - y * scale), round(origin_y - x * scale)

    def finite(points_list):
        return [point for point in points_list if all(math.isfinite(v) for v in point)]

    def text(value, position, color=TEXT, size=0.48, thickness=1):
        cv2.putText(frame, value, position, cv2.FONT_HERSHEY_SIMPLEX,
                    size, color, thickness, cv2.LINE_AA)

    cv2.rectangle(frame, (PLOT_LEFT, PLOT_TOP), (PLOT_RIGHT, PLOT_BOTTOM), GRID, 1)
    step = max(1, math.ceil(max(x_max - x_min, 2 * half_width) / 12))
    for x in range(math.ceil(x_min / step) * step, x_max + 1, step):
        row = pixel((x, 0))[1]
        cv2.line(frame, (PLOT_LEFT, row), (PLOT_RIGHT, row), GRID, 1, cv2.LINE_AA)
        text(f"{x}m", (6, row + 5), size=0.42)
    for y in range(-half_width, half_width + 1, step):
        column = pixel((0, y))[0]
        cv2.line(frame, (column, PLOT_TOP), (column, PLOT_BOTTOM), GRID, 1, cv2.LINE_AA)
        text(f"{y}m", (column - 14, PLOT_BOTTOM + 22), size=0.42)

    pairs = points.get("cone_pairs", [])
    for first, second in zip(pairs[::2], pairs[1::2]):
        if len(finite([first, second])) == 2:
            cv2.line(frame, pixel(first), pixel(second), PAIR, 1, cv2.LINE_AA)

    left = finite(points.get("left_cones", []))
    right = finite(points.get("right_cones", []))
    for group, color in ((left, YELLOW), (right, BLUE)):
        for point in group:
            cv2.circle(frame, pixel(point), 7, color, -1, cv2.LINE_AA)
            cv2.circle(frame, pixel(point), 7, BACKGROUND, 1, cv2.LINE_AA)

    spline = finite(points.get("centerline", []))
    if len(spline) > 1:
        curve = np.array([pixel(point) for point in spline], dtype=np.int32)
        cv2.polylines(frame, [curve], False, BACKGROUND, 7, cv2.LINE_AA)
        cv2.polylines(frame, [curve], False, SPLINE, 3, cv2.LINE_AA)

    midpoints = finite(points.get("raw_midpoints", []))
    for point in midpoints:
        cv2.circle(frame, pixel(point), 10, MIDPOINT, 2, cv2.LINE_AA)

    knots = finite(points.get("spline_control_points", []))
    knot_labels = {}
    for index, point in enumerate(knots):
        center = pixel(point)
        cv2.drawMarker(frame, center, KNOT, cv2.MARKER_DIAMOND, 11, 2, cv2.LINE_AA)
        knot_labels.setdefault(center, []).append(str(index))
    for center, indices in knot_labels.items():
        # The rolling average can produce coincident knots. Keep every index visible.
        label = (center[0] + 13, center[1] - 9)
        caption = ",".join(indices)
        text(caption, label, BACKGROUND, 0.42, 3)
        text(caption, label, KNOT, 0.42)

    origin = pixel((0.0, 0.0))
    cv2.arrowedLine(frame, origin, (origin[0], origin[1] - 24), TEXT, 2,
                    cv2.LINE_AA, tipLength=0.35)
    text("Car", (origin[0] + 12, origin[1] + 17), size=0.45)
    text("Nominal path planner", (55, 34), size=0.82, thickness=2)
    text("Forward +X", (PLOT_LEFT + 8, PLOT_TOP + 20), size=0.44)
    text("Lateral +Y to the left", (PLOT_LEFT + 5, HEIGHT - 8), size=0.44)

    legend_x = 755
    if waiting:
        text("Waiting for planner", (legend_x, 83), size=0.58)
    elif not spline:
        text("No valid path", (legend_x, 83), MIDPOINT, size=0.58)
    else:
        text("Path available", (legend_x, 83), SPLINE, size=0.58)

    legend = [
        (YELLOW, f"Planner left ({len(left)})"),
        (BLUE, f"Planner right ({len(right)})"),
        (PAIR, f"Matched pairs ({len(pairs) // 2})"),
        (MIDPOINT, f"Raw midpoint / offset ({len(midpoints)})"),
        (KNOT, f"Spline knots ({len(knots)})"),
        (SPLINE, f"Spline ({len(spline)} samples)"),
    ]
    for index, (color, label) in enumerate(legend):
        row = 124 + 33 * index
        center = (legend_x, row - 5)
        if index == 2 or index == 5:
            cv2.line(frame, (legend_x - 9, row - 5), (legend_x + 9, row - 5),
                     color, 3, cv2.LINE_AA)
        elif index == 4:
            cv2.drawMarker(frame, center, color, cv2.MARKER_DIAMOND, 11, 2, cv2.LINE_AA)
        else:
            cv2.circle(frame, center, 7, color, 2 if index == 3 else -1, cv2.LINE_AA)
        text(label, (legend_x + 16, row), size=0.44)
    text("Numbers show knot order.", (legend_x, 345), size=0.44)
    text(f"Grid: {step} m", (legend_x, 375), size=0.44)
    return frame


class PathSplineVisualizerNode(Node):
    def __init__(self):
        super().__init__("path_spline_visualizer_node")
        self.declare_parameter("image_rate_hz", 8.0)
        self.bridge = CvBridge()
        self.latest_message = None
        self.last_received = None
        self.subscription = self.create_subscription(
            MarkerArray, "/path/nominal_markers", self._marker_callback, qos_profile_sensor_data
        )
        self.publisher = self.create_publisher(Image, "/debug/path_spline", qos_profile_sensor_data)
        rate = max(1.0, float(self.get_parameter("image_rate_hz").value))
        self.timer = self.create_timer(1.0 / rate, self._publish_image)
        self.get_logger().info("Publishing planner visualization on /debug/path_spline")

    def _marker_callback(self, message):
        self.latest_message = message
        self.last_received = time.monotonic()

    def _publish_image(self):
        waiting = self.last_received is None or time.monotonic() - self.last_received > 1.0
        message = None if waiting else self.latest_message
        frame = render_plan(marker_points(message), waiting)
        image = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        image.header.stamp = self.get_clock().now().to_msg()
        if message is not None:
            for marker in message.markers:
                if marker.action == Marker.ADD:
                    image.header = marker.header
                    break
        self.publisher.publish(image)


def main(args=None):
    rclpy.init(args=args)
    node = PathSplineVisualizerNode()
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
