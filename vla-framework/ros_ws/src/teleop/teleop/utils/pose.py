from dataclasses import dataclass
import numpy as np
from transforms3d.quaternions import mat2quat

from geometry_msgs.msg import PoseStamped


@dataclass
class Pose:
    xyz: np.ndarray
    wxyz: np.ndarray

    def __post_init__(self):
        self.xyz = np.asarray(self.xyz, dtype=np.float64).reshape(3)
        self.wxyz = np.asarray(self.wxyz, dtype=np.float64).reshape(4)

        norm = np.linalg.norm(self.wxyz)
        if norm == 0:
            raise ValueError("Quaternion norm cannot be zero.")

        self.wxyz = self.wxyz / norm

    @classmethod
    def identity(cls):
        return cls(
            xyz=np.zeros(3),
            wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        )
    
    @classmethod
    def from_posestamped(cls, msg: PoseStamped):
        xyz = np.array([
            msg.pose.position.x,
            msg.pose.position.y,
            msg.pose.position.z,
        ])
        wxyz = np.array([
            msg.pose.orientation.w,
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z,
        ])

        return cls(xyz=xyz, wxyz=wxyz)

    @classmethod
    def from_matrix(cls, matrix):
        matrix = np.asarray(matrix, dtype=np.float64).reshape(4, 4)

        return cls(
            xyz=matrix[:3, 3],
            wxyz=mat2quat(matrix[:3, :3]),
        )


    @staticmethod
    def quat_multiply(q1, q2):
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2

        return np.array([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
        ])

    @staticmethod
    def quat_conjugate(q):
        w, x, y, z = q
        return np.array([w, -x, -y, -z])

    @staticmethod
    def rotate_vector(q, v):
        w, x, y, z = q
        q_vec = np.array([x, y, z])

        return (
            2.0 * np.dot(q_vec, v) * q_vec
            + (w*w - np.dot(q_vec, q_vec)) * v
            + 2.0 * w * np.cross(q_vec, v)
        )

    def inverse(self):
        q_inv = self.quat_conjugate(self.wxyz)
        p_inv = -self.rotate_vector(q_inv, self.xyz)

        return Pose(
            xyz=p_inv,
            wxyz=q_inv,
        )

    def __matmul__(self, other):
        if not isinstance(other, Pose):
            return NotImplemented

        xyz = (
            self.xyz
            + self.rotate_vector(self.wxyz, other.xyz)
        )

        wxyz = self.quat_multiply(
            self.wxyz,
            other.wxyz,
        )

        return Pose(
            xyz=xyz,
            wxyz=wxyz,
        )

    def transform_point(self, point):
        point = np.asarray(point, dtype=np.float64).reshape(3)

        return (
            self.xyz
            + self.rotate_vector(self.wxyz, point)
        )

    def copy(self):
        return Pose(xyz=self.xyz.copy(), wxyz=self.wxyz.copy())

    def to_matrix(self):
        w, x, y, z = self.wxyz

        R = np.array([
            [
                1 - 2*(y*y + z*z),
                2*(x*y - z*w),
                2*(x*z + y*w),
            ],
            [
                2*(x*y + z*w),
                1 - 2*(x*x + z*z),
                2*(y*z - x*w),
            ],
            [
                2*(x*z - y*w),
                2*(y*z + x*w),
                1 - 2*(x*x + y*y),
            ],
        ])

        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = self.xyz

        return T

    def to_posestamped(self, stamp=None, frame_id=""):
        msg = PoseStamped()

        if stamp is not None:
            msg.header.stamp = stamp
        msg.header.frame_id = frame_id

        msg.pose.position.x = float(self.xyz[0])
        msg.pose.position.y = float(self.xyz[1])
        msg.pose.position.z = float(self.xyz[2])

        msg.pose.orientation.w = float(self.wxyz[0])
        msg.pose.orientation.x = float(self.wxyz[1])
        msg.pose.orientation.y = float(self.wxyz[2])
        msg.pose.orientation.z = float(self.wxyz[3])

        return msg