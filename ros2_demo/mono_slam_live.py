"""ROS 2 node: live monocular front end + occupancy map (same method as the offline v9 pipeline).

Inputs : /camera/color/image_raw (bgr8) and /camera/depth/image (32FC1, half resolution), paired by stamp.
Per new frame (previous frame = A, new frame = B):
  1. SuperPoint + LightGlue matches between A and B (full resolution colour).
  2. Matched pixels of A lifted to 3D with A's depth; solvePnPRansac (EPnP) + LM refinement.
  3. Camera motion -> robot motion (forward, yaw) with the sequence's T_base_color; steps > --max-step-m
     or > --max-step-yaw-deg are rejected; left = forward * tan(yaw / 2) (wheeled robot, no side slip).
     A failed pair reuses the previous motion (constant velocity), as offline.
  4. Pose integrated in 'odom'; published as TF odom->base_link, /mono/odom and /mono/path.
  5. B's depth -> BEV (multichannel_bev, as offline) -> obstacle cells (height 0.25-1.8 m) and free cells
     (ray casting inside the field of view; rules in occupancy_rules.py, shared with export_nav2_map.py)
     accumulated in a world grid,
     published as nav_msgs/OccupancyGrid on /mono/map.
No loop closure here (that is the offline back end, appearance_slam.py).  Nothing from LiDAR or the depth
camera is read.  After each frame /mono/ack is sent so the player can send the next one.
"""

import argparse
import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
import torch
from geometry_msgs.msg import PoseStamped, TransformStamped
from lightglue import LightGlue, SuperPoint
from lightglue.utils import numpy_image_to_torch
from nav_msgs.msg import OccupancyGrid, Odometry
from nav_msgs.msg import Path as PathMsg
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Header, String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from orbbec_bev_odometry.multichannel_bev import MultiChannelBEVConfig, depth_to_multichannel_bev, scale_intrinsics
from orbbec_bev_odometry.openloris_data import sequence_calibration
from orbbec_bev_odometry import occupancy_rules as rules


def quat_z(yaw):
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


def base_motion(rvec, tvec, t_bc):
    r, _ = cv2.Rodrigues(rvec)
    t_c = np.eye(4)
    t_c[:3, :3], t_c[:3, 3] = r, tvec.ravel()
    t_b = t_bc @ np.linalg.inv(t_c) @ np.linalg.inv(t_bc)
    return t_b[0, 3], t_b[1, 3], math.atan2(t_b[1, 0], t_b[0, 0])


def bev_cells(bev, cfg, rule):
    """Obstacle and free points [forward, left] of one frame; same rule as export_nav2_map (occupancy_rules)."""
    return rules.frame_cells(bev, cfg.resolution_m, cfg.forward_min_m, cfg.left_min_m,
                             max_range=rule['max_range'], floor_clear=rule['floor_clear'])


class MonoSlam(Node):
    def __init__(self, args):
        super().__init__('mono_slam_live')
        self.args = args
        self.intr, self.size, self.t_bc = sequence_calibration(args.dataset_root, args.sequence)
        fx, fy, cx, cy = self.intr
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.get_logger().info(f'loading SuperPoint + LightGlue on {self.dev}')
        self.sp = SuperPoint(max_num_keypoints=2000).eval().to(self.dev)
        self.lg = LightGlue(features='superpoint').eval().to(self.dev)
        self.cfg = MultiChannelBEVConfig()
        self.rule = dict(rules.LEGACY if args.legacy_map_rules else rules.DEFAULTS)
        # world grid
        self.res, self.half = 0.05, args.map_half_size_m
        n = int(round(2 * self.half / self.res))
        self.occ = np.zeros((n, n), np.int32)
        self.free = np.zeros((n, n), np.int32)
        self.pose = np.zeros(3)
        self.last_motion = (0.0, 0.0, 0.0)
        self.prev = None            # (feats, depth)
        self.color, self.depth = {}, {}
        self.n_frames = self.n_ok = 0
        self.t_start = None
        self.traj = []
        self.path = PathMsg()
        self.path.header.frame_id = 'odom'
        self.tf = TransformBroadcaster(self)
        st = StaticTransformBroadcaster(self)
        cam = TransformStamped()
        cam.header.frame_id, cam.child_frame_id = 'base_link', 'camera_color_optical_frame'
        q = self.rot_to_quat(self.t_bc[:3, :3])
        cam.transform.translation.x, cam.transform.translation.y, cam.transform.translation.z = self.t_bc[:3, 3]
        (cam.transform.rotation.x, cam.transform.rotation.y, cam.transform.rotation.z, cam.transform.rotation.w) = q
        mo = TransformStamped()
        mo.header.frame_id, mo.child_frame_id = 'map', 'odom'
        mo.transform.rotation.w = 1.0
        st.sendTransform([cam, mo])
        self.pub_odom = self.create_publisher(Odometry, '/mono/odom', 10)
        self.pub_path = self.create_publisher(PathMsg, '/mono/path', 2)
        self.pub_map = self.create_publisher(OccupancyGrid, '/mono/map', 1)
        self.pub_ack = self.create_publisher(Header, '/mono/ack', 10)
        self.create_subscription(Image, '/camera/color/image_raw', self.on_color, 2)
        self.create_subscription(Image, '/camera/depth/image', self.on_depth, 2)
        self.create_subscription(String, '/player/done', self.on_done, 1)
        self.finished = False
        self.get_logger().info('ready')

    @staticmethod
    def rot_to_quat(r):
        w = math.sqrt(max(0.0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
        x = math.copysign(math.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
        y = math.copysign(math.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
        z = math.copysign(math.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
        return x, y, z, w

    @staticmethod
    def key(h):
        return (h.stamp.sec, h.stamp.nanosec)

    def on_color(self, msg):
        self.color[self.key(msg.header)] = msg
        self.try_process(self.key(msg.header))

    def on_depth(self, msg):
        self.depth[self.key(msg.header)] = msg
        self.try_process(self.key(msg.header))

    def try_process(self, k):
        if k not in self.color or k not in self.depth:
            return
        c, d = self.color.pop(k), self.depth.pop(k)
        for old in [x for x in self.color if x < k]:
            del self.color[old]
        for old in [x for x in self.depth if x < k]:
            del self.depth[old]
        self.process(c, d)

    def process(self, cmsg, dmsg):
        if self.t_start is None:
            self.t_start = time.time()
        img = np.frombuffer(cmsg.data, np.uint8).reshape(cmsg.height, cmsg.width, 3)[..., ::-1].copy()
        depth = np.frombuffer(dmsg.data, np.float32).reshape(dmsg.height, dmsg.width)
        with torch.no_grad():
            feats = self.sp.extract(numpy_image_to_torch(img).to(self.dev))
        motion = None
        if self.prev is not None:
            motion = self.pnp(self.prev, feats)
        if self.prev is not None:
            if motion is None:
                motion = self.last_motion
            else:
                self.last_motion = motion
                self.n_ok += 1
            f, l, y = motion
            x0, y0, th = self.pose
            self.pose = np.array([x0 + f * math.cos(th) - l * math.sin(th),
                                  y0 + f * math.sin(th) + l * math.cos(th),
                                  math.atan2(math.sin(th + y), math.cos(th + y))])
        self.prev = (feats, depth)
        self.n_frames += 1
        self.publish_pose(cmsg.header)
        self.update_map(depth)
        t = cmsg.header.stamp.sec + cmsg.header.stamp.nanosec * 1e-9
        self.traj.append((t, *self.pose))
        if self.n_frames % 5 == 0:
            self.publish_map(cmsg.header)
        self.pub_ack.publish(cmsg.header)
        if self.n_frames % 50 == 0:
            el = time.time() - self.t_start
            self.get_logger().info(f'{self.n_frames} frames, {self.n_frames / el:.1f} frames/s, '
                                   f'PnP ok {self.n_ok}/{self.n_frames - 1}')

    def pnp(self, prev, feats):
        a_feats, a_depth = prev
        with torch.no_grad():
            m = self.lg({'image0': a_feats, 'image1': feats})['matches'][0].cpu().numpy()
        if len(m) < 12:
            return None
        k0 = a_feats['keypoints'][0].cpu().numpy().astype(np.float64)[m[:, 0]]
        k1 = feats['keypoints'][0].cpu().numpy().astype(np.float64)[m[:, 1]]
        sx, sy = a_depth.shape[1] / self.size[0], a_depth.shape[0] / self.size[1]
        ui = np.clip((k0[:, 0] * sx).astype(int), 0, a_depth.shape[1] - 1)
        vi = np.clip((k0[:, 1] * sy).astype(int), 0, a_depth.shape[0] - 1)
        z = a_depth[vi, ui].astype(np.float64)
        sel = np.isfinite(z) & (z > 0.3) & (z < 6.0)
        if sel.sum() < 8:
            return None
        fx, fy, cx, cy = self.intr
        xyz = np.column_stack(((k0[sel, 0] - cx) / fx * z[sel], (k0[sel, 1] - cy) / fy * z[sel], z[sel]))
        found, rvec, tvec, inl = cv2.solvePnPRansac(xyz, k1[sel], self.K, None, reprojectionError=2.0,
                                                    iterationsCount=300, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
        if not found or inl is None or len(inl) < 20:
            return None
        rvec, tvec = cv2.solvePnPRefineLM(xyz[inl.ravel()], k1[sel][inl.ravel()], self.K, None, rvec, tvec)
        fwd, _, yaw = base_motion(rvec, tvec, self.t_bc)
        if abs(fwd) > self.args.max_step_m or abs(math.degrees(yaw)) > self.args.max_step_yaw_deg:
            return None
        return fwd, fwd * math.tan(yaw / 2), yaw

    def publish_pose(self, header):
        x, y, th = self.pose
        q = quat_z(th)
        tf = TransformStamped()
        tf.header.stamp, tf.header.frame_id, tf.child_frame_id = header.stamp, 'odom', 'base_link'
        tf.transform.translation.x, tf.transform.translation.y = float(x), float(y)
        (tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w) = q
        self.tf.sendTransform(tf)
        od = Odometry()
        od.header.stamp, od.header.frame_id, od.child_frame_id = header.stamp, 'odom', 'base_link'
        od.pose.pose.position.x, od.pose.pose.position.y = float(x), float(y)
        (od.pose.pose.orientation.x, od.pose.pose.orientation.y, od.pose.pose.orientation.z,
         od.pose.pose.orientation.w) = q
        self.pub_odom.publish(od)
        p = PoseStamped()
        p.header.stamp, p.header.frame_id = header.stamp, 'odom'
        p.pose = od.pose.pose
        self.path.poses.append(p)
        self.path.header.stamp = header.stamp
        self.pub_path.publish(self.path)

    def update_map(self, depth):
        intr = scale_intrinsics(self.intr, self.size, (depth.shape[1], depth.shape[0]))
        bev = depth_to_multichannel_bev(depth, config=self.cfg, intrinsics=intr, t_base_camera=self.t_bc,
                                        pixel_stride=2)
        o, f = bev_cells(bev, self.cfg, self.rule)
        c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
        for pts, acc in ((o, self.occ), (f, self.free)):
            if len(pts) == 0:
                continue
            wx = c * pts[:, 0] - s * pts[:, 1] + self.pose[0]
            wy = s * pts[:, 0] + c * pts[:, 1] + self.pose[1]
            ix = np.floor((wx + self.half) / self.res).astype(int)
            iy = np.floor((wy + self.half) / self.res).astype(int)
            keep = (ix >= 0) & (ix < acc.shape[1]) & (iy >= 0) & (iy < acc.shape[0])
            np.add.at(acc, (iy[keep], ix[keep]), 1)

    def grid_values(self):
        occupied, is_free = rules.classify(self.occ, self.free, self.rule['min_occ_hits'],
                                           self.rule['min_occ_share'], self.rule['min_free_hits'],
                                           self.rule['min_blob'])
        g = np.full(self.occ.shape, -1, np.int8)
        g[is_free] = 0
        g[occupied] = 100
        return g

    def publish_map(self, header):
        g = self.grid_values()
        m = OccupancyGrid()
        m.header.stamp, m.header.frame_id = header.stamp, 'odom'
        m.info.resolution = self.res
        m.info.width, m.info.height = g.shape[1], g.shape[0]
        m.info.origin.position.x = m.info.origin.position.y = -self.half
        m.info.origin.orientation.w = 1.0
        m.data = g.ravel().tolist()
        self.pub_map.publish(m)

    def on_done(self, _):
        if self.finished or not self.traj:
            return
        self.finished = True
        out = Path(self.args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / 'trajectory.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['t', 'x', 'y', 'yaw'])
            w.writerows(self.traj)
        # map in map_server format (row 0 = max y)
        from PIL import Image as PILImage
        g = self.grid_values()
        img = np.full(g.shape, 205, np.uint8)
        img[g == 0] = 254
        img[g == 100] = 0
        PILImage.fromarray(np.flipud(img), mode='L').save(out / 'map.pgm')
        (out / 'map.yaml').write_text(
            f'image: map.pgm\nmode: trinary\nresolution: {self.res}\norigin: [{-self.half}, {-self.half}, 0.0]\n'
            'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n')
        xy = np.array([r[1:3] for r in self.traj])
        length = float(np.sum(np.hypot(*np.diff(xy, axis=0).T)))
        msg = f'finished: {self.n_frames} frames, PnP ok {self.n_ok}/{self.n_frames - 1}, path {length:.2f} m'
        if self.args.lidar_csv:
            lid = np.array([[float(r['x']), float(r['y'])] for r in csv.DictReader(open(self.args.lidar_csv))])
            ll = float(np.sum(np.hypot(*np.diff(lid, axis=0).T)))
            msg += f', LiDAR path {ll:.2f} m, ratio {length / ll:.3f}'
        self.get_logger().info(msg + f' -> {out}')
        (out / 'summary.txt').write_text(msg + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset-root', required=True, help='folder containing <sequence>/ (sensors.yaml, trans_matrix.yaml)')
    ap.add_argument('--sequence', required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--lidar-csv', default='', help='only for the path-length comparison printed at the end')
    ap.add_argument('--max-step-m', type=float, default=0.4)
    ap.add_argument('--max-step-yaw-deg', type=float, default=30.0)
    ap.add_argument('--map-half-size-m', type=float, default=10.0)
    ap.add_argument('--legacy-map-rules', action='store_true', help='map rules used before 2026-12-01')
    args, ros_args = ap.parse_known_args()
    if Path(args.output_dir).exists():
        ap.error(f'output exists: {args.output_dir}')
    rclpy.init(args=ros_args)
    node = MonoSlam(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
