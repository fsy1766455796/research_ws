"""ROS 2 node: play a recorded lab sequence as if it were the live colour camera.

Publishes every ``--every``-th colour frame of <seq-dir>/color.txt on /camera/color/image_raw (bgr8).
With ``--depth-dir`` it also publishes the stored depth of the same frame on /camera/depth/image (32FC1);
without it a depth node (da3_depth_node.py) has to produce the depth live.
With ``--lidar-csv`` the LiDAR reference trajectory is published on /lidar/path for visual comparison only.

Flow control (default): the next frame is sent only after mono_slam_live acknowledges the previous one
(/mono/ack), so every frame is processed exactly as in the offline pipeline (stride 6 = 5 frames/s of data).
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as PathMsg
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Header, String


def to_time(t):
    s = int(t)
    return Time(sec=s, nanosec=int(round((t - s) * 1e9)))


def image_msg(header, arr, encoding):
    m = Image()
    m.header = header
    m.height, m.width = arr.shape[:2]
    m.encoding = encoding
    m.is_bigendian = 0
    m.step = arr.strides[0]
    m.data = arr.tobytes()
    return m


class Player(Node):
    def __init__(self, args):
        super().__init__('camera_player')
        self.args = args
        seq = Path(args.seq_dir)
        lines = [ln.split() for ln in open(seq / 'color.txt') if ln.strip() and not ln.startswith('#')]
        self.frames = [(float(t), seq / p) for t, p in lines][args.start::args.every]
        if args.max_frames:
            self.frames = self.frames[:args.max_frames]
        self.pub_color = self.create_publisher(Image, '/camera/color/image_raw', 2)
        self.pub_depth = self.create_publisher(Image, '/camera/depth/image', 2) if args.depth_dir else None
        # /lidar/path exists only when --lidar-csv is given (run_live.sh does not give it: camera only)
        self.pub_lidar = self.create_publisher(PathMsg, '/lidar/path', 1) if args.lidar_csv else None
        self.pub_done = self.create_publisher(String, '/player/done', 1)
        self.create_subscription(Header, '/mono/ack', self.on_ack, 10)
        self.lidar = self.load_lidar(args.lidar_csv) if args.lidar_csv else None
        self.i, self.waiting, self.sent_at = 0, False, 0.0
        self.create_timer(1.0 / args.rate, self.tick)
        if self.pub_lidar is not None:
            self.create_timer(2.0, self.publish_lidar)
        self.get_logger().info(f'{len(self.frames)} frames from {seq} (every {args.every})')

    def load_lidar(self, path):
        rows = list(csv.DictReader(open(path)))
        return [(float(r['x']), float(r['y'])) for r in rows]

    def publish_lidar(self):
        if not self.lidar:
            return
        msg = PathMsg()
        msg.header.frame_id = 'odom'
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in self.lidar[::3]:
            p = PoseStamped()
            p.header.frame_id = 'odom'
            p.pose.position.x, p.pose.position.y = x, y
            p.pose.orientation.w = 1.0
            msg.poses.append(p)
        self.pub_lidar.publish(msg)

    def on_ack(self, _):
        self.waiting = False

    def tick(self):
        if self.i == 0:
            if self.count_subscribers('/mono/ack') == 0 and self.count_publishers('/mono/ack') == 0:
                return                  # mono_slam_live not up yet
            if self.pub_depth is None and self.count_publishers('/camera/depth/image') == 0:
                return                  # live DA3 node still loading its model
        if self.waiting and not self.args.no_sync and time.time() - self.sent_at < 30.0:
            return
        if self.i >= len(self.frames):
            self.pub_done.publish(String(data='done'))
            return
        t, path = self.frames[self.i]
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        h = Header(frame_id='camera_color_optical_frame', stamp=to_time(t))
        if self.pub_depth is not None:
            d = np.load(Path(self.args.depth_dir) / (path.stem + '.npy')).astype(np.float32)
            self.pub_depth.publish(image_msg(h, np.ascontiguousarray(d), '32FC1'))
        self.pub_color.publish(image_msg(h, img, 'bgr8'))
        self.i += 1
        self.waiting, self.sent_at = True, time.time()
        if self.i % 50 == 0:
            self.get_logger().info(f'frame {self.i}/{len(self.frames)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seq-dir', required=True)
    ap.add_argument('--depth-dir', default='', help='folder of stored depth .npy (e.g. floor-curve DA3); empty = live DA3 node')
    ap.add_argument('--lidar-csv', default='')
    ap.add_argument('--every', type=int, default=6)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--rate', type=float, default=5.0, help='upper bound on frames per second')
    ap.add_argument('--no-sync', action='store_true', help='do not wait for /mono/ack')
    args, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = Player(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
