#!/usr/bin/env python3
"""Save overhead-camera frames, robot-camera frames and the robot pose at a fixed rate (for demo videos).

Usage (ROS sourced): record_frames.py <out_dir> [rate_hz]
Writes <out_dir>/over_NNNNN.png, robot_NNNNN.png and poses.jsonl (one line per saved frame).
"""
import json
import pathlib
import sys

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from PIL import Image as PImage
from rclpy.node import Node
from sensor_msgs.msg import Image


def to_pil(msg):
    a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 3]
    return PImage.fromarray(a.reshape(msg.height, msg.width, 3))


class Recorder(Node):
    def __init__(self, out, rate):
        super().__init__("demo_recorder")
        self.out, self.n = out, 0
        self.last = {}
        self.create_subscription(Image, "/demo/overhead", lambda m: self.last.__setitem__("over", m), 2)
        self.create_subscription(Image, "/rig/rgb/image_raw", lambda m: self.last.__setitem__("robot", m), 2)
        self.create_subscription(Odometry, "/rig/odom", lambda m: self.last.__setitem__("odom", m), 10)
        self.poses = open(out / "poses.jsonl", "w")
        self.create_timer(1.0 / rate, self.save)

    def save(self):
        if not all(k in self.last for k in ("over", "robot", "odom")):
            return
        p, q = self.last["odom"].pose.pose.position, self.last["odom"].pose.pose.orientation
        yaw = float(np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        to_pil(self.last["over"]).save(self.out / f"over_{self.n:05d}.png")
        to_pil(self.last["robot"]).save(self.out / f"robot_{self.n:05d}.png")
        t = self.get_clock().now().nanoseconds * 1e-9
        self.poses.write(json.dumps(dict(i=self.n, t=t, x=p.x, y=p.y, yaw=yaw)) + "\n")
        self.poses.flush()
        self.n += 1


def main():
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = Recorder(out, float(sys.argv[2]) if len(sys.argv) > 2 else 2.0)
    node.set_parameters([rclpy.parameter.Parameter("use_sim_time", rclpy.Parameter.Type.BOOL, True)])
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
