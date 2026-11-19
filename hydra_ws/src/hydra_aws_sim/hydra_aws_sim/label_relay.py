"""Convert gz-sim segmentation `labels_map` (rgb8, label replicated per channel) to mono8."""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class LabelRelay(Node):
    def __init__(self):
        super().__init__("label_relay")
        self.pub = self.create_publisher(Image, "labels_out", 10)
        self.sub = self.create_subscription(Image, "labels_in", self.callback, qos_profile_sensor_data)

    def callback(self, msg):
        if msg.encoding in ("mono8", "8UC1"):
            self.pub.publish(msg)
            return
        if msg.encoding not in ("rgb8", "bgr8"):
            self.get_logger().error(f"unsupported label encoding {msg.encoding}", once=True)
            return
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
        labels = img[:, : msg.width * 3].reshape(msg.height, msg.width, 3)[:, :, 0]
        out = Image()
        out.header = msg.header
        out.height = msg.height
        out.width = msg.width
        out.encoding = "mono8"
        out.is_bigendian = 0
        out.step = msg.width
        out.data = np.ascontiguousarray(labels).tobytes()
        self.pub.publish(out)


def main():
    rclpy.init()
    rclpy.spin(LabelRelay())


if __name__ == "__main__":
    main()
