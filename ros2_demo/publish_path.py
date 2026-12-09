"""ROS 2 node: publish a finished trajectory CSV as nav_msgs/Path (for showing the offline SLAM result in RViz).

Accepts appearance_slam trajectories.csv (columns optimized_x_m, optimized_y_m, optional session filter)
or a plain t,x,y,yaw CSV (LiDAR reference, live run).  Repeats every 2 s so RViz picks it up any time.
"""

import argparse
import csv

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as PathMsg
from rclpy.node import Node


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv', required=True)
    ap.add_argument('--topic', default='/slam/path')
    ap.add_argument('--frame', default='map')
    ap.add_argument('--session', default='', help='only rows of this session (e.g. lab2-1#0)')
    args, ros_args = ap.parse_known_args()
    rows = list(csv.DictReader(open(args.csv, encoding='utf-8-sig')))
    if args.session:
        rows = [r for r in rows if r.get('session') == args.session]
    kx, ky = ('optimized_x_m', 'optimized_y_m') if 'optimized_x_m' in rows[0] else ('x', 'y')
    rclpy.init(args=ros_args)
    node = Node('publish_path')
    pub = node.create_publisher(PathMsg, args.topic, 1)
    msg = PathMsg()
    msg.header.frame_id = args.frame
    for r in rows:
        p = PoseStamped()
        p.header.frame_id = args.frame
        p.pose.position.x, p.pose.position.y = float(r[kx]), float(r[ky])
        p.pose.orientation.w = 1.0
        msg.poses.append(p)

    def tick():
        msg.header.stamp = node.get_clock().now().to_msg()
        pub.publish(msg)

    node.create_timer(2.0, tick)
    node.get_logger().info(f'{len(rows)} poses on {args.topic}')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
