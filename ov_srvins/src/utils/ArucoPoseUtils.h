// Metric ArUco observation conversion. No ROS dependency and no filter update.
#ifndef OV_SRVINS_ARUCO_POSE_UTILS_H
#define OV_SRVINS_ARUCO_POSE_UTILS_H

#include "track/TrackAruco.h"
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <cstdint>
#include <limits>

namespace ov_srvins {

struct ArucoImuPose {
  int tag_id = -1;
  size_t camera_id = 0;
  double camera_timestamp = 0.0;
  double imu_timestamp = 0.0;
  cv::Matx33d R_I_T = cv::Matx33d::eye();
  cv::Vec3d t_I_T = cv::Vec3d(0.0, 0.0, 0.0);
  // Row-major [dt, dtheta], both perturbations expressed in IMU axes.
  std::array<double, 36> covariance = {};
  double reprojection_error_px = 0.0;
};

struct ArucoImuPoseBatch {
  size_t camera_id = 0;
  double camera_timestamp = 0.0;
  std::vector<ArucoImuPose> poses;
};

/** Convert a camera-frame tag measurement using SqrtVINS extrinsics:
 * p_C = R_ItoC * p_I + p_IinC.
 * The timestamp offset is applied exactly once, in double precision.
 * Calibration is treated as known. The covariance is conditional on that
 * calibration and does not include its uncertainty or filter correlations.
 *
 * The input perturbation is t' = t + dt, R' = Exp(dtheta) R, about the TAG
 * centre. Therefore G = diag(R_CtoI, R_CtoI); the SE(3) adjoint's lever-arm
 * block would be incorrect for this particular additive-position convention.
 */
inline bool aruco_pose_camera_to_imu(
    const ov_core::ArucoTagPose &input, const Eigen::Matrix3d &R_ItoC,
    const Eigen::Vector3d &p_IinC, double camera_to_imu_time_offset,
    ArucoImuPose &output) {
  const double imu_time = input.timestamp + camera_to_imu_time_offset;
  if (!std::isfinite(input.timestamp) ||
      !std::isfinite(camera_to_imu_time_offset) || !std::isfinite(imu_time) ||
      imu_time < 0.0 ||
      imu_time >= static_cast<double>(std::numeric_limits<int32_t>::max()) ||
      !R_ItoC.allFinite() || !p_IinC.allFinite())
    return false;
  if ((R_ItoC.transpose() * R_ItoC - Eigen::Matrix3d::Identity()).norm() > 1e-3 ||
      std::abs(R_ItoC.determinant() - 1.0) > 1e-3)
    return false;

  Eigen::Matrix3d R_C_T;
  Eigen::Vector3d t_C_T;
  Eigen::Matrix<double, 6, 6> covariance_C;
  for (int r = 0; r < 3; ++r) {
    t_C_T(r) = input.t_C_T[r];
    for (int c = 0; c < 3; ++c)
      R_C_T(r, c) = input.R_C_T(r, c);
  }
  for (int r = 0; r < 6; ++r)
    for (int c = 0; c < 6; ++c)
      covariance_C(r, c) = input.covariance[6 * r + c];
  if (!R_C_T.allFinite() || !t_C_T.allFinite() || !covariance_C.allFinite() ||
      !std::isfinite(input.reprojection_error_px))
    return false;

  const Eigen::Matrix3d R_CtoI = R_ItoC.transpose();
  const Eigen::Matrix3d R_I_T = R_CtoI * R_C_T;
  const Eigen::Vector3d t_I_T = R_CtoI * (t_C_T - p_IinC);
  Eigen::Matrix<double, 6, 6> G = Eigen::Matrix<double, 6, 6>::Zero();
  G.topLeftCorner<3, 3>() = R_CtoI;
  G.bottomRightCorner<3, 3>() = R_CtoI;
  Eigen::Matrix<double, 6, 6> covariance_I = G * covariance_C * G.transpose();
  covariance_I = (0.5 * (covariance_I + covariance_I.transpose())).eval();
  if (!R_I_T.allFinite() || !t_I_T.allFinite() || !covariance_I.allFinite())
    return false;

  output.tag_id = input.tag_id;
  output.camera_id = input.camera_id;
  output.camera_timestamp = input.timestamp;
  output.imu_timestamp = imu_time;
  output.reprojection_error_px = input.reprojection_error_px;
  for (int r = 0; r < 3; ++r) {
    output.t_I_T[r] = t_I_T(r);
    for (int c = 0; c < 3; ++c)
      output.R_I_T(r, c) = R_I_T(r, c);
  }
  for (int r = 0; r < 6; ++r)
    for (int c = 0; c < 6; ++c)
      output.covariance[6 * r + c] = covariance_I(r, c);
  return true;
}

} // namespace ov_srvins
#endif