"""ROS 2 node: live monocular depth = Depth Anything 3 + floor range curve, one frame at a time.

Subscribes /camera/color/image_raw, publishes /camera/depth/image (32FC1, metres, half resolution,
same header).  Same settings as the offline gen_da3_depth.py (DA3METRIC-LARGE, process_res 504,
metric = focal * net / 300 with focal rescaled to the processed size, output at 0.5 scale) and
scale_da3_by_floor_curve.py (camera height, pitch, robust line fit of true/DA3 range on floor pixels).
Difference from offline: the (a, b) smoothing is causal (median of the last --window fits), because
future frames are not available live.
Run with the DA3 Python environment (it must see rclpy: venv created with --system-site-packages).
"""

import argparse
import json
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import rclpy
import torch
from depth_anything_3.api import DepthAnything3
from rclpy.node import Node
from sensor_msgs.msg import Image

from orbbec_bev_odometry.scale_da3_by_floor_curve import fit_curve


class DepthNode(Node):
    def __init__(self, args):
        super().__init__('da3_depth_node')
        c = json.load(open(Path(args.seq_dir) / 'conversion.json'))
        self.fx, self.fy, self.cx, self.cy = c['intrinsics_fx_fy_cx_cy']
        self.W, self.H = c['image_size']
        self.args = args
        pd = math.radians(args.pitch_down_deg)
        self.n = np.array([0.0, math.cos(pd), math.sin(pd)])
        self.hist = deque(maxlen=args.window)
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.get_logger().info(f'loading {args.model} on {dev}')
        self.model = DepthAnything3.from_pretrained(args.model).to(dev).eval()
        self.pub = self.create_publisher(Image, '/camera/depth/image', 2)
        self.create_subscription(Image, '/camera/color/image_raw', self.on_image, 2)
        self.count = 0
        self.get_logger().info('ready')

    def on_image(self, msg):
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)[..., ::-1].copy()  # bgr -> rgb
        h, w = img.shape[:2]
        with torch.inference_mode():
            pred = self.model.inference([img], process_res=self.args.process_res)
        d = np.asarray(pred.depth[0], dtype=np.float32)
        ph, pw = d.shape
        d = d * (0.5 * (self.fx * pw / w + self.fy * ph / h)) / 300.0
        oh, ow = int(round(h * 0.5)), int(round(w * 0.5))
        z = cv2.resize(d, (ow, oh), interpolation=cv2.INTER_LINEAR)
        # floor range curve
        k = ow / self.W
        r = fit_curve(z, (self.fx * k, self.fy * k, self.cx * k, self.cy * k), self.args.height, self.n)
        if r is not None:
            self.hist.append(r[:4])
        if len(self.hist) >= 1:
            a, b, zlo, zhi = np.median(np.array(self.hist), 0)
            z = z * (a + b * np.clip(z, zlo, zhi))
        z = np.ascontiguousarray(z.astype(np.float32))
        out = Image()
        out.header = msg.header
        out.height, out.width = z.shape
        out.encoding = '32FC1'
        out.step = z.strides[0]
        out.data = z.tobytes()
        self.pub.publish(out)
        self.count += 1
        if self.count % 50 == 0:
            self.get_logger().info(f'{self.count} depth frames')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seq-dir', required=True, help='sequence folder with conversion.json (intrinsics)')
    ap.add_argument('--model', default='depth-anything/DA3METRIC-LARGE')
    ap.add_argument('--process-res', type=int, default=504)
    ap.add_argument('--height', type=float, default=0.345)
    ap.add_argument('--pitch-down-deg', type=float, default=0.0)
    ap.add_argument('--window', type=int, default=15)
    args, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = DepthNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
