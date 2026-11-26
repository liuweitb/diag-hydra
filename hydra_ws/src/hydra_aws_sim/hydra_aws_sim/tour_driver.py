"""Drive the floating camera rig on a collision-free tour of the house.

Plans A* paths on the (inflated) 2D occupancy map between a list of waypoints and
tracks them with a simple P controller publishing body-frame cmd_vel. Optionally
spins in place at each waypoint to improve coverage.
"""
import heapq
import math
import os

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from PIL import Image
from rclpy.node import Node
from scipy import ndimage


def load_map(map_yaml, clearance):
    with open(map_yaml) as f:
        info = yaml.safe_load(f)
    img = np.array(Image.open(os.path.join(os.path.dirname(map_yaml), info["image"])))
    occ_p = (255 - img.astype(float)) / 255.0
    free = occ_p < info["free_thresh"]
    # distance (m) from each cell to nearest non-free cell
    dist = ndimage.distance_transform_edt(free) * info["resolution"]
    return dist, info["resolution"], info["origin"], img.shape


def astar(dist, start, goal, clearance):
    h, w = dist.shape
    passable = dist >= clearance
    # prefer cells far from obstacles
    cost_extra = np.clip(1.0 - dist / (2.0 * clearance), 0.0, 1.0) * 4.0
    nbrs = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1),
            (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    openq = [(0.0, start)]
    g = {start: 0.0}
    parent = {}
    while openq:
        _, cur = heapq.heappop(openq)
        if cur == goal:
            path = [cur]
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            return path[::-1]
        for dr, dc, c in nbrs:
            nr, nc = cur[0] + dr, cur[1] + dc
            if not (0 <= nr < h and 0 <= nc < w) or not passable[nr, nc]:
                continue
            ng = g[cur] + c * (1.0 + cost_extra[nr, nc])
            if ng < g.get((nr, nc), math.inf):
                g[(nr, nc)] = ng
                parent[(nr, nc)] = cur
                heur = math.hypot(goal[0] - nr, goal[1] - nc)
                heapq.heappush(openq, (ng + heur, (nr, nc)))
    return None


class TourDriver(Node):
    def __init__(self):
        super().__init__("tour_driver")
        self.declare_parameter("map_yaml", "")
        self.declare_parameter("waypoints_yaml", "")
        self.declare_parameter("clearance", 0.45)
        self.declare_parameter("speed", 0.35)
        self.declare_parameter("yaw_rate", 0.6)
        self.declare_parameter("height", 1.0)
        self.declare_parameter("spin_at_waypoints", True)
        self.declare_parameter("start_delay", 5.0)
        p = lambda n: self.get_parameter(n).value  # noqa: E731

        self.clearance = p("clearance")
        self.speed = p("speed")
        self.max_yaw_rate = p("yaw_rate")
        self.height = p("height")
        self.spin = p("spin_at_waypoints")
        self.dist, self.res, self.origin, self.shape = load_map(p("map_yaml"), self.clearance)
        # largest connected free region: snapping must not land in a small isolated pocket
        lab, _ = ndimage.label(self.dist >= self.clearance)
        self.main = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
        with open(p("waypoints_yaml")) as f:
            self.waypoints = [tuple(w) for w in yaml.safe_load(f)["waypoints"]]

        self.pose = None
        self.segments = []  # list of (kind, data)
        self.pub = self.create_publisher(Twist, "cmd_vel", 10)
        self.create_subscription(Odometry, "odom", self.odom_cb, 10)
        self.start_time = None
        self.start_delay = p("start_delay")
        self.done = False
        self.timer = self.create_timer(0.05, self.step)

    # map helpers
    def to_cell(self, x, y):
        c = int((x - self.origin[0]) / self.res)
        r = self.shape[0] - 1 - int((y - self.origin[1]) / self.res)
        return (r, c)

    def to_world(self, cell):
        r, c = cell
        return ((c + 0.5) * self.res + self.origin[0],
                (self.shape[0] - 1 - r + 0.5) * self.res + self.origin[1])

    def snap(self, cell):
        """Nearest passable cell (waypoints may be slightly inside inflation)."""
        if self.main[cell]:
            return cell
        rr, cc = np.where(self.main)
        i = np.argmin((rr - cell[0]) ** 2 + (cc - cell[1]) ** 2)
        return (int(rr[i]), int(cc[i]))

    def plan(self):
        pts = [(self.pose[0], self.pose[1])] + self.waypoints
        for a, b in zip(pts[:-1], pts[1:]):
            path = astar(self.dist, self.snap(self.to_cell(*a)), self.snap(self.to_cell(*b)),
                         self.clearance)
            if path is None:
                self.get_logger().error(f"no path {a} -> {b}, skipping")
                continue
            world = [self.to_world(c) for c in path[::4]] + [self.to_world(path[-1])]
            self.segments.append(("path", world))
            if self.spin:
                self.segments.append(("spin", None))
        total = sum(len(s[1]) for s in self.segments if s[0] == "path")
        self.get_logger().info(f"planned {len(self.waypoints)} waypoints, {total} path points")

    def odom_cb(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (p.x, p.y, p.z, yaw)

    def step(self):
        if self.pose is None or self.done:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.start_time is None:
            self.start_time = now
            self.plan()
            self.spin_accum = None
        if now - self.start_time < self.start_delay:
            return
        cmd = Twist()
        x, y, z, yaw = self.pose
        cmd.linear.z = 1.0 * (self.height - z)
        if not self.segments:
            self.get_logger().info("tour finished")
            self.pub.publish(cmd)
            self.done = True
            return
        kind, data = self.segments[0]
        if kind == "spin":
            if self.spin_accum is None:
                self.spin_accum, self.last_yaw = 0.0, yaw
            d = math.atan2(math.sin(yaw - self.last_yaw), math.cos(yaw - self.last_yaw))
            self.spin_accum += abs(d)
            self.last_yaw = yaw
            if self.spin_accum >= 2 * math.pi:
                self.segments.pop(0)
                self.spin_accum = None
            else:
                cmd.angular.z = self.max_yaw_rate
        else:
            # pure-pursuit-ish: drop reached points, steer to lookahead
            while len(data) > 1 and math.hypot(data[0][0] - x, data[0][1] - y) < 0.3:
                data.pop(0)
            tx, ty = data[0]
            dx, dy = tx - x, ty - y
            d = math.hypot(dx, dy)
            if len(data) == 1 and d < 0.1:
                self.segments.pop(0)
            else:
                heading = math.atan2(dy, dx)
                err = math.atan2(math.sin(heading - yaw), math.cos(heading - yaw))
                cmd.angular.z = max(-self.max_yaw_rate, min(self.max_yaw_rate, 1.5 * err))
                # slow down when misaligned; never drive sideways much
                v = self.speed * max(0.0, math.cos(err)) ** 2
                v = min(v, 0.8 * d + 0.05)
                cmd.linear.x = v
        self.pub.publish(cmd)


def main():
    rclpy.init()
    rclpy.spin(TourDriver())


if __name__ == "__main__":
    main()
