/*
 * Sqrt-VINS: A Sqrt-filter-based Visual-Inertial Navigation System
 * Copyright (C) 2025-2026 Yuxiang Peng
 * Copyright (C) 2025-2026 Chuchu Chen
 * Copyright (C) 2025-2026 Kejian Wu
 * Copyright (C) 2018-2026 Guoquan Huang
 * Copyright (C) 2018-2023 OpenVINS Contributors
 * Copyright (C) 2018-2023 Patrick Geneva
 * Copyright (C) 2018-2019 Kevin Eckenhoff
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 3.0 of the License, or (at your option) any later version.
 * 
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 * 
 * You should have received a copy of the GNU Lesser General Public
 * License along with this program. If not, see
 * <https://www.gnu.org/licenses/>.
 */





#ifndef OV_CORE_TRACK_ARUCO_H
#define OV_CORE_TRACK_ARUCO_H

#if ENABLE_ARUCO_TAGS
#include <opencv2/aruco.hpp>
#endif

#include "TrackBase.h"

#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

namespace ov_core {

// Preserve the previous detector default when the new YAML key is absent.
constexpr bool kDefaultArucoNativeRefine =
    CV_MAJOR_VERSION > 4 || (CV_MAJOR_VERSION == 4 && CV_MINOR_VERSION >= 7);

/** Settings for the optional, independent metric-pose output. Configure at
 * construction, before starting the camera threads. These are C++ options;
 * they are not ROS/YAML parameters until wired through VioManagerOptions. */
struct ArucoPoseOptions {
  bool enabled = true;
  double frequency_hz = 5.0;
  double tag_size_m = 0.180; // Outer black square, excluding the white margin.
  std::vector<int> allowed_ids = {0, 1, 2, 3, 4, 5};
  // Standard deviation in DETECTOR-image pixels. Scaled when pyrDown is used.
  double corner_sigma_px = 1.0;
  // Thresholds below are in the INPUT-image pixels, after restoring the scale.
  double max_reprojection_error_px = 3.0;
  double min_second_solution_gap_px = 0.5;
};

/** A tag pose in the camera OPTICAL frame: p_C = R_C_T * p_T + t_C_T.
 * Tag origin is its centre; axes follow OpenCV's IPPE_SQUARE corner ordering.
 * Covariance is row-major [dt_x, dt_y, dt_z, dtheta_x, dtheta_y, dtheta_z],
 * with R' = Exp(dtheta) * R and t' = t + dt (camera axes, radians/metres).
 * This is NOT a covariance of the Rodrigues vector or Euler angles.
 * It assumes known calibration and tag size, independent corner noise and one
 * selected pose solution; it does not include calibration/map uncertainty. */
struct ArucoTagPose {
  int tag_id = -1;
  size_t camera_id = 0;
  double timestamp = 0.0; // Camera timestamp, NOT wall time or IMU time.
  cv::Matx33d R_C_T = cv::Matx33d::eye();
  cv::Vec3d t_C_T = cv::Vec3d(0.0, 0.0, 0.0);
  std::array<double, 36> covariance = {};
  double reprojection_error_px = 0.0; // RMS Euclidean error per corner.
};

/** One selected image, including an empty list if no pose passed validation. */
struct ArucoPoseBatch {
  size_t camera_id = 0;
  double timestamp = 0.0;
  std::vector<ArucoTagPose> poses;
};

/**
 * @brief Tracking of OpenCV Aruoc tags.
 *
 * This class handles the tracking of [OpenCV Aruco
 * tags](https://github.com/opencv/opencv_contrib/tree/master/modules/aruco). We
 * track the corners of the tag as compared to the pose of the tag or any other
 * corners. Right now we hardcode the dictionary to be
 * `cv::aruco::DICT_6X6_1000`, so please generate tags in this family of tags.
 * You can generate these tags using an online utility:
 * https://chev.me/arucogen/ The native filter tracks the four corners without
 * requiring a tag size. The optional metric-pose output DOES require the true
 * physical size and reuses the detections without changing native tracking.
 */
class TrackAruco : public TrackBase {

public:
  /**
   * @brief Public constructor with configuration variables
   * @param cameras camera calibration object which has all camera intrinsics in
   * it
   * @param numaruco number of reserved tag IDs; native IDs must be in
   * [0, numaruco). Each tag uses four distinct internal corner IDs.
   * @param stereo if we should do stereo feature tracking or binocular
   * @param histmethod what type of histogram pre-processing should be done
   * (histogram eq?)
   * @param downsize we can scale the image by 1/2 to increase Aruco tag
   * extraction speed
   * @param native_refine enable detector SUBPIX refinement on every image
   */
  explicit TrackAruco(
      std::unordered_map<size_t, std::shared_ptr<CamBase>> cameras,
      int numaruco, bool stereo, HistogramMethod histmethod, bool downsize,
      const ArucoPoseOptions &pose_options = ArucoPoseOptions(),
      bool native_refine = kDefaultArucoNativeRefine)
      : TrackBase(cameras, 0, numaruco, stereo, histmethod),
        tag_pose_options(pose_options), max_tag_id(numaruco),
        do_downsizing(downsize) {
    if (tag_pose_options.enabled &&
        (!std::isfinite(tag_pose_options.frequency_hz) ||
         tag_pose_options.frequency_hz <= 0.0 ||
         !std::isfinite(tag_pose_options.tag_size_m) ||
         tag_pose_options.tag_size_m <= 0.0 ||
         !std::isfinite(tag_pose_options.corner_sigma_px) ||
         tag_pose_options.corner_sigma_px <= 0.0 ||
         !std::isfinite(tag_pose_options.max_reprojection_error_px) ||
         tag_pose_options.max_reprojection_error_px <= 0.0 ||
         !std::isfinite(tag_pose_options.min_second_solution_gap_px) ||
         tag_pose_options.min_second_solution_gap_px < 0.0)) {
      throw std::invalid_argument("Invalid ArucoPoseOptions");
    }
    for (int id : tag_pose_options.allowed_ids) {
      if (id < 0 || id >= 1000)
        throw std::invalid_argument("Tag ID outside DICT_6X6_1000");
    }
    // All keys exist before parallel camera processing; no concurrent inserts.
    for (const auto &camera : cameras)
      pose_timing.emplace(camera.first, PoseTiming());
#if ENABLE_ARUCO_TAGS
#if CV_MAJOR_VERSION > 4 || (CV_MAJOR_VERSION == 4 && CV_MINOR_VERSION >= 7)
    aruco_dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_6X6_1000);
    aruco_params.cornerRefinementMethod = native_refine
        ? cv::aruco::CORNER_REFINE_SUBPIX : cv::aruco::CORNER_REFINE_NONE;
    aruco_detector = cv::aruco::ArucoDetector(aruco_dict, aruco_params);
#else
    aruco_dict = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_6X6_1000);
    aruco_params = cv::aruco::DetectorParameters::create();
    aruco_params->cornerRefinementMethod = native_refine
        ? cv::aruco::CORNER_REFINE_SUBPIX : cv::aruco::CORNER_REFINE_NONE;
#endif
    PRINT_INFO("[ARUCO-NATIVE] refinement=%s (detector image, every processed frame)\n",
               native_refine ? "SUBPIX" : "NONE");
#else
    PRINT_ERROR(
        RED "[ERROR]: you have not compiled with aruco tag support!!!\n" RESET);
    std::exit(EXIT_FAILURE);
#endif
  }

  /**
   * @brief Process a new image
   * @param message Contains our timestamp, images, and camera ids
   */
  void feed_new_camera(const CameraData &message) override;

  /** Drain the newest pending batch per camera, at most once. A slow reader
   * loses intermediate batches instead of accumulating a stale queue.
   * Safe to call from the ROS publisher thread. No ROS dependency here. */
  std::vector<ArucoPoseBatch> consume_pose_batches();

#if ENABLE_ARUCO_TAGS
  /**
   * @brief We override the display equation so we can show the tags we extract.
   * @param img_out image to which we will overlayed features on
   * @param r1,g1,b1 first color to draw in
   * @param r2,g2,b2 second color to draw in
   * @param overlay Text overlay to replace to normal "cam0" in the top left of
   * screen
   */
  void display_active(cv::Mat &img_out, int r1, int g1, int b1, int r2, int g2,
                      int b2, std::string overlay = "") override;
#endif

protected:
#if ENABLE_ARUCO_TAGS
  /**
   * @brief Process a new monocular image
   * @param timestamp timestamp the new image occurred at
   * @param imgin new cv:Mat grayscale image
   * @param cam_id the camera id that this new image corresponds too
   * @param maskin tracking mask for the given input image
   */
  void perform_tracking(double timestamp, const cv::Mat &imgin, size_t cam_id,
                        const cv::Mat &maskin);

  void update_tag_poses(double timestamp, size_t cam_id,
                        const cv::Mat &image, const cv::Mat &mask);
  // Refine a private copy in tracker-input pixels; never change native tracks.
  bool refine_pose_corners(const cv::Mat &image, const cv::Mat &mask,
                           const std::vector<cv::Point2f> &detected,
                           std::vector<cv::Point2f> &refined) const;
  bool estimate_tag_pose(int tag_id, double timestamp, size_t cam_id,
                         const std::vector<cv::Point2f> &image_corners,
                         ArucoTagPose &pose);
#endif

  struct PoseTiming {
    double last_image = std::numeric_limits<double>::quiet_NaN();
    double last_attempt = std::numeric_limits<double>::quiet_NaN();
  };
  const ArucoPoseOptions tag_pose_options;
  // Access each camera's timing only under its existing mtx_feeds lock.
  std::map<size_t, PoseTiming> pose_timing;
  std::mutex pose_results_mutex;
  std::map<size_t, ArucoPoseBatch> pending_pose_batches;

  // Max tag ID we should extract from (i.e., number of aruco tags starting from
  // zero)
  int max_tag_id;

  // If we should downsize the image
  bool do_downsizing;

#if ENABLE_ARUCO_TAGS
#if CV_MAJOR_VERSION > 4 || (CV_MAJOR_VERSION == 4 && CV_MINOR_VERSION >= 7)
  // Our dictionary that we will extract aruco tags with
  cv::aruco::Dictionary aruco_dict;
  // Parameters the opencv extractor uses
  cv::aruco::DetectorParameters aruco_params;
  // Actual detector class
  cv::aruco::ArucoDetector aruco_detector;
#else
  // Our dictionary that we will extract aruco tags with
  cv::Ptr<cv::aruco::Dictionary> aruco_dict;
  // Parameters the opencv extractor uses
  cv::Ptr<cv::aruco::DetectorParameters> aruco_params;
#endif

  // Our tag IDs and corner we will get from the extractor
  std::unordered_map<size_t, std::vector<int>> ids_aruco;
  std::unordered_map<size_t, std::vector<std::vector<cv::Point2f>>> corners,
      rejects;
#endif
};

} // namespace ov_core

#endif /* OV_CORE_TRACK_ARUCO_H */