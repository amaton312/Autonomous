#!/usr/bin/env python3
"""Keyboard driving for the Isaac simulation."""

import os
import select
import sys
import termios
import time
import tty

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.signals import SignalHandlerOptions


def publish_drive(node, publisher, speed, steering):
    command = AckermannDriveStamped()
    command.header.stamp = node.get_clock().now().to_msg()
    command.header.frame_id = "base_link"
    command.drive.speed = speed
    command.drive.steering_angle = steering
    publisher.publish(command)


def main(args=None):
    if not sys.stdin.isatty():
        raise SystemExit("Run keyboard driving in an interactive terminal.")

    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = Node("isaac_keyboard_drive", parameter_overrides=[
        Parameter("use_sim_time", value=True)
    ])
    publisher = node.create_publisher(AckermannDriveStamped, "/drive", 10)
    terminal = None

    try:
        # Allow time for DDS to discover the simulator and any other drivers.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)

        if node.count_publishers("/clock") == 0:
            node.get_logger().error("Start Isaac Sim before keyboard driving.")
            return
        if node.count_publishers("/drive") > 1:
            node.get_logger().error(
                "Another /drive publisher is active. Launch Isaac with manual_drive:=true."
            )
            return

        terminal = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
        print("W/S: forward/reverse | A/D: left/right | X: center steering")
        print("Space: stop | Q: quit | Repeat keys to keep moving")

        speed = 0.0
        steering = 0.0
        last_key = time.monotonic()

        while rclpy.ok():
            if node.count_publishers("/drive") > 1:
                node.get_logger().error("Another /drive publisher appeared. Exiting.")
                break

            if select.select([sys.stdin], [], [], 0.05)[0]:
                key = os.read(sys.stdin.fileno(), 1).decode(errors="ignore").lower()
                if key == "q":
                    break
                if key == "w":
                    speed = 1.0
                elif key == "s":
                    speed = -0.5
                elif key == "a":
                    steering = 0.35
                elif key == "d":
                    steering = -0.35
                elif key == "x":
                    steering = 0.0
                elif key == " ":
                    speed = steering = 0.0

                if key in ("w", "s", "a", "d", "x", " "):
                    last_key = time.monotonic()

            if time.monotonic() - last_key > 0.75:
                speed = steering = 0.0

            publish_drive(node, publisher, speed, steering)
            rclpy.spin_once(node, timeout_sec=0.0)
    except KeyboardInterrupt:
        pass
    finally:
        if terminal is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, terminal)
            if rclpy.ok() and node.count_publishers("/drive") == 1:
                publish_drive(node, publisher, 0.0, 0.0)
                time.sleep(0.1)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
