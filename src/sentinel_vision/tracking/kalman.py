"""8-state Constant Velocity Kalman Filter for bounding box tracking (SORT/ByteTrack)."""

from __future__ import annotations

import numpy as np


def xyxy_to_xyah(bbox: tuple[float, float, float, float]) -> np.ndarray:
    """Convert [x1, y1, x2, y2] to [cx, cy, aspect_ratio, height]."""
    x1, y1, x2, y2 = bbox
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    return np.array([cx, cy, w / h, h], dtype=np.float64)


def xyah_to_xyxy(xyah: np.ndarray) -> tuple[float, float, float, float]:
    """Convert [cx, cy, aspect_ratio, height] to [x1, y1, x2, y2]."""
    cx, cy, a, h = float(xyah[0]), float(xyah[1]), float(xyah[2]), max(1.0, float(xyah[3]))
    w = max(1.0, a * h)
    return (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)


class KalmanBoxTracker:
    """Constant-velocity Kalman filter over [cx, cy, a, h, vx, vy, va, vh]."""

    def __init__(self) -> None:
        ndim = 4
        dt = 1.0
        self._motion_mat = np.eye(2 * ndim, dtype=np.float64)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim, dtype=np.float64)
        self._std_weight_position = 1.0 / 20.0
        self._std_weight_velocity = 1.0 / 160.0

    def initiate(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean_pos = measurement
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        h = max(1.0, float(measurement[3]))
        std = [
            2 * self._std_weight_position * h,
            2 * self._std_weight_position * h,
            1e-2,
            2 * self._std_weight_position * h,
            10 * self._std_weight_velocity * h,
            10 * self._std_weight_velocity * h,
            1e-5,
            10 * self._std_weight_velocity * h,
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = max(1.0, float(mean[3]))
        std_pos = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-2,
            self._std_weight_position * h,
        ]
        std_vel = [
            self._std_weight_velocity * h,
            self._std_weight_velocity * h,
            1e-5,
            self._std_weight_velocity * h,
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
        mean = self._motion_mat @ mean
        covariance = self._motion_mat @ covariance @ self._motion_mat.T + motion_cov
        # Guard against negative height/aspect drift
        mean[2] = max(0.05, float(mean[2]))
        mean[3] = max(1.0, float(mean[3]))
        return mean, covariance

    def update(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurement: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        h = max(1.0, float(mean[3]))
        std = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-1,
            self._std_weight_position * h,
        ]
        innovation_cov = np.diag(np.square(std))

        projected_mean = self._update_mat @ mean
        projected_cov = self._update_mat @ covariance @ self._update_mat.T + innovation_cov

        # Solve S * K^T = H * P  => K = P H^T S^{-1}
        chol_or_inv = np.linalg.solve(projected_cov, self._update_mat @ covariance).T
        innovation = measurement - projected_mean

        new_mean = mean + chol_or_inv @ innovation
        new_covariance = covariance - chol_or_inv @ projected_cov @ chol_or_inv.T
        return new_mean, new_covariance
