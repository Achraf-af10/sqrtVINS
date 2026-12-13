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





#include "TrackAruco.h"

#include "cam/CamBase.h"
#include "feat/Feature.h"
#include "feat/FeatureDatabase.h"
#include "utils/opencv_lambda_body.h"

#include <algorithm>
#include <utility>

#if ENABLE_ARUCO_TAGS
#include <Eigen/SVD>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#endif

using namespace ov_core;

std::vector<ArucoPoseBatch> TrackAruco::consume_pose_batches() {
  std::lock_guard<std::mutex> lock(pose_results_mutex);
  std::vector<ArucoPoseBatch> batches;
  batches.reserve(pending_pose_batches.size());
  for (auto &item : pending_pose_batches)
    batches.push_back(std::move(item.second));
  pending_pose_batches.clear();
  return batches;
}

void TrackAruco::feed_new_camera(const CameraData &message) {

  // Error check that we have all the data
  if (message.sensor_ids.empty() ||
      message.sensor_ids.size() != message.images.size() ||
      message.images.size() != message.masks.size()) {
    PRINT_ERROR(RED
                "[ERROR]: MESSAGE DATA SIZES DO NOT MATCH OR EMPTY!!!\n" RESET);
    PRINT_ERROR(RED "[ERROR]:   - message.sensor_ids.size() = %zu\n" RESET,
                message.sensor_ids.size());
    PRINT_ERROR(RED "[ERROR]:   - message.images.size() = %zu\n" RESET,
                message.images.size());
    PRINT_ERROR(RED "[ERROR]:   - message.masks.size() = %zu\n" RESET,
                message.masks.size());
    std::exit(EXIT_FAILURE);
  }

  // There is not such thing as stereo tracking for aruco
  // Thus here we should just call the monocular version two times
#if ENABLE_ARUCO_TAGS
  size_t num_images = message.images.size();
  parallel_for_(
      cv::Range(0, (int)num_images), LambdaBody([&](const cv::Range &range) {
        for (int i = range.start; i < range.end; i++) {
          perform_tracking(message.timestamp, message.images.at(i),
                           message.sensor_ids.at(i), message.masks.at(i));
        }
      }));
#else
  PRINT_ERROR(
      RED "[ERROR]: you have not compiled with aruco tag support!!!\n" RESET);
  std::exit(EXIT_FAILURE);
#endif
}

#if ENABLE_ARUCO_TAGS

void TrackAruco::perform_tracking(double timestamp, const cv::Mat &imgin,
                                  size_t cam_id, const cv::Mat &maskin) {

  // Start timing
  rT1 = boost::posix_time::microsec_clock::local_time();

  // Lock this data feed for this camera
  std::lock_guard<std::mutex> lck(mtx_feeds.at(cam_id));

  // Histogram equalize
  cv::Mat img;
  if (histogram_method == HistogramMethod::HISTOGRAM) {
    cv::equalizeHist(imgin, img);
  } else if (histogram_method == HistogramMethod::CLAHE) {
    DataType eq_clip_limit = 10.0;
    cv::Size eq_win_size = cv::Size(8, 8);
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(eq_clip_limit, eq_win_size);
    clahe->apply(imgin, img);
  } else {
    img = imgin;
  }

  // Clear the old data from the last timestep
  ids_aruco[cam_id].clear();
  corners[cam_id].clear();
  rejects[cam_id].clear();

  // If we are downsizing, then downsize
  cv::Mat img0;
  if (do_downsizing) {
    cv::pyrDown(img, img0, cv::Size(img.cols / 2, img.rows / 2));
  } else {
    img0 = img;
  }

  //===================================================================================
  //===================================================================================

  // Perform extraction
#if CV_MAJOR_VERSION > 4 || (CV_MAJOR_VERSION == 4 && CV_MINOR_VERSION >= 7)
  aruco_detector.detectMarkers(img0, corners[cam_id], ids_aruco[cam_id],
                               rejects[cam_id]);
#else
  cv::aruco::detectMarkers(img0, aruco_dict, corners[cam_id], ids_aruco[cam_id],
                           aruco_params, rejects[cam_id]);
#endif
  rT2 = boost::posix_time::microsec_clock::local_time();

  //===================================================================================
  //===================================================================================

  // If we downsized, scale all our u,v measurements by a factor of two
  // Note: we do this so we can use these results for visulization later
  // Note: and so that the uv added is in the same image size
  if (do_downsizing) {
    for (size_t i = 0; i < corners[cam_id].size(); i++) {
      for (size_t j = 0; j < corners[cam_id].at(i).size(); j++) {
        corners[cam_id].at(i).at(j).x *= 2;
        corners[cam_id].at(i).at(j).y *= 2;
      }
    }
    for (size_t i = 0; i < rejects[cam_id].size(); i++) {
      for (size_t j = 0; j < rejects[cam_id].at(i).size(); j++) {
        rejects[cam_id].at(i).at(j).x *= 2;
        rejects[cam_id].at(i).at(j).y *= 2;
      }
    }
  }

  //===================================================================================
  //===================================================================================

  // ID vectors, of all currently tracked IDs
  std::vector<size_t> ids_new;
  std::vector<cv::KeyPoint> pts_new;

  // Append to our feature database this new information
  for (size_t i = 0; i < ids_aruco[cam_id].size(); i++) {
    // Reserve exactly max_tag_id IDs: allowing id == max_tag_id would
    // collide with the next corner's ID (tag 0).
    if (ids_aruco[cam_id].at(i) < 0 || ids_aruco[cam_id].at(i) >= max_tag_id)
      continue;
    // Assert we have 4 points (we will only use one of them)
    assert(corners[cam_id].at(i).size() == 4);
    for (int n = 0; n < 4; n++) {
      // Check if it is in the mask
      // NOTE: mask has max value of 255 (white) if it should be
      if (maskin.at<uint8_t>((int)corners[cam_id].at(i).at(n).y,
                             (int)corners[cam_id].at(i).at(n).x) > 127)
        continue;
      // Try to undistort the point
      cv::Point2f npt_l =
          camera_calib.at(cam_id)->undistort(corners[cam_id].at(i).at(n));
      // Append to the ids vector and database
      size_t tmp_id = (size_t)ids_aruco[cam_id].at(i) + n * max_tag_id;
      database->update_feature(tmp_id, timestamp, cam_id,
                               corners[cam_id].at(i).at(n).x,
                               corners[cam_id].at(i).at(n).y, npt_l.x, npt_l.y);
      // Append to active tracked point list
      cv::KeyPoint kpt;
      kpt.pt = corners[cam_id].at(i).at(n);
      ids_new.push_back(tmp_id);
      pts_new.push_back(kpt);
    }
  }

  // Move forward in time
  {
    std::lock_guard<std::mutex> lckv(mtx_last_vars);
    img_last[cam_id] = img;
    img_mask_last[cam_id] = maskin;
    ids_last[cam_id] = ids_new;
    pts_last[cam_id] = pts_new;
  }
  rT3 = boost::posix_time::microsec_clock::local_time();

  // Timing information
  PRINT_ALL("[TIME-ARUCO]: %.4f seconds for detection\n",
            (rT2 - rT1).total_microseconds() * 1e-6);
  PRINT_ALL("[TIME-ARUCO]: %.4f seconds for feature DB update (%d features)\n",
            (rT3 - rT2).total_microseconds() * 1e-6, (int)ids_new.size());
  PRINT_ALL("[TIME-ARUCO]: %.4f seconds for total\n",
            (rT3 - rT1).total_microseconds() * 1e-6);

  // Extra output only: all native corner updates above still run every frame.
  // The corners are already restored to the input image resolution here.
  // Use the original grayscale image: no extra copy, resize or CLAHE pass.
  update_tag_poses(timestamp, cam_id, imgin, maskin);
}

namespace {

// Project through SqrtVINS's own model (radtan OR equidistant). Optionally form
// the Jacobian with respect to translation and left, camera-axis rotation.
bool project_tag(const std::shared_ptr<CamBase> &camera,
                 const std::vector<cv::Point3d> &object_points,
                 const cv::Matx33d &rotation, const cv::Vec3d &translation,
                 std::vector<cv::Point2d> &pixels,
                 Eigen::Matrix<double, 8, 6> *jacobian = nullptr) {
  pixels.clear();
  for (size_t i = 0; i < object_points.size(); ++i) {
    const auto &point = object_points.at(i);
    const cv::Vec3d rotated = rotation * cv::Vec3d(point.x, point.y, point.z);
    const cv::Vec3d p = rotated + translation;
    if (!std::isfinite(p[0]) || !std::isfinite(p[1]) ||
        !std::isfinite(p[2]) || p[2] <= 1e-6)
      return false;

    const Vec2 normalized(p[0] / p[2], p[1] / p[2]);
    const Vec2 pixel = camera->distort(normalized);
    if (!pixel.allFinite())
      return false;
    pixels.emplace_back(pixel(0), pixel(1));

    if (jacobian != nullptr) {
      Mat2 distortion_jacobian;
      Eigen::Matrix<DataType, 2, 8> unused_calibration_jacobian;
      camera->compute_distort_jacobian(normalized, distortion_jacobian,
                                       unused_calibration_jacobian, false);
      const double iz = 1.0 / p[2];
      Eigen::Matrix<double, 2, 3> normalization_jacobian;
      normalization_jacobian << iz, 0.0, -p[0] * iz * iz,
                                0.0, iz, -p[1] * iz * iz;
      Eigen::Matrix<double, 3, 6> pose_jacobian;
      pose_jacobian.leftCols<3>().setIdentity();
      // -skew(R * p_T): translation t stays fixed during this perturbation.
      pose_jacobian.rightCols<3>() <<
          0.0, rotated[2], -rotated[1],
          -rotated[2], 0.0, rotated[0],
          rotated[1], -rotated[0], 0.0;
      jacobian->block<2, 6>(2 * i, 0) =
          distortion_jacobian.cast<double>() * normalization_jacobian *
          pose_jacobian;
    }
  }
  return jacobian == nullptr || jacobian->allFinite();
}

} // namespace

bool TrackAruco::refine_pose_corners(
    const cv::Mat &image, const cv::Mat &mask,
    const std::vector<cv::Point2f> &detected,
    std::vector<cv::Point2f> &refined) const {
  refined.clear();
  if (image.empty() || image.type() != CV_8UC1 ||
      mask.type() != CV_8UC1 || mask.size() != image.size() ||
      detected.size() != 4)
    return false;
  for (const auto &p : detected)
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < 0 || p.y < 0 ||
        p.x >= image.cols || p.y >= image.rows)
      return false;
  if (!cv::isContourConvex(detected))
    return false;

  double min_side = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < 4; ++i)
    min_side = std::min(min_side, cv::norm(detected[i] - detected[(i + 1) % 4]));
  // DICT_6X6_1000 + one black border cell on each side = 8 modules.
  // Keep the half-window below half a module to avoid internal bit corners.
  const int window = static_cast<int>(std::min(5.0, std::floor(0.4 * min_side / 8.0)));
  if (window < 1)
    return false;
  const int margin = window + 2; // interpolation/gradient support
  const auto valid_neighbourhood = [&](const cv::Point2f &p) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) ||
        p.x < margin || p.y < margin || p.x >= image.cols - margin ||
        p.y >= image.rows - margin)
      return false;
    double maximum = 0;
    cv::minMaxLoc(mask(cv::Rect(static_cast<int>(p.x) - margin,
                               static_cast<int>(p.y) - margin,
                               2 * margin + 1, 2 * margin + 1)),
                  nullptr, &maximum);
    return maximum <= 127;
  };
  for (const auto &p : detected)
    if (!valid_neighbourhood(p))
      return false;

  auto candidate = detected;
  cv::cornerSubPix(image, candidate, cv::Size(window, window), cv::Size(-1, -1),
                   cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS,
                                    30, 0.01));
  for (size_t i = 0; i < 4; ++i)
    if (!valid_neighbourhood(candidate[i]) ||
        cv::norm(candidate[i] - detected[i]) > window)
      return false;
  if (!cv::isContourConvex(candidate) ||
      cv::contourArea(candidate, true) * cv::contourArea(detected, true) <= 0)
    return false;
  refined = std::move(candidate);
  return true;
}

void TrackAruco::update_tag_poses(double timestamp, size_t cam_id,
                                 const cv::Mat &image, const cv::Mat &mask) {
  if (!tag_pose_options.enabled || !std::isfinite(timestamp))
    return;
  PoseTiming &timing = pose_timing.at(cam_id);
  if (std::isfinite(timing.last_image) && timestamp < timing.last_image) {
    // A bag seek/new epoch must not wait until the old timestamp is reached.
    timing.last_attempt = std::numeric_limits<double>::quiet_NaN();
    std::lock_guard<std::mutex> lock(pose_results_mutex);
    pending_pose_batches.erase(cam_id);
  }
  timing.last_image = timestamp;
  if (std::isfinite(timing.last_attempt) &&
      timestamp - timing.last_attempt + 1e-9 <
          1.0 / tag_pose_options.frequency_hz)
    return;
  // Rate-limit attempts, including frames with no valid tags.
  timing.last_attempt = timestamp;

  ArucoPoseBatch batch;
  batch.camera_id = cam_id;
  batch.timestamp = timestamp;
  const auto camera = camera_calib.at(cam_id);
  const bool matching_calibration = image.type() == CV_8UC1 &&
                                    mask.type() == CV_8UC1 &&
                                    image.size() == mask.size() &&
                                    image.cols == camera->w() &&
                                    image.rows == camera->h();
  if (matching_calibration) {
    const auto &ids = ids_aruco.at(cam_id);
    const auto &all_corners = corners.at(cam_id);
    for (size_t i = 0; i < ids.size(); ++i) {
      const int id = ids.at(i);
      if (std::find(tag_pose_options.allowed_ids.begin(),
                    tag_pose_options.allowed_ids.end(), id) ==
          tag_pose_options.allowed_ids.end())
        continue;
      const auto &tag_corners = all_corners.at(i);
      bool usable = tag_corners.size() == 4;
      for (const auto &corner : tag_corners) {
        if (!std::isfinite(corner.x) || !std::isfinite(corner.y) ||
            corner.x < 0 || corner.y < 0 || corner.x >= mask.cols ||
            corner.y >= mask.rows ||
            mask.at<uint8_t>(static_cast<int>(corner.y),
                             static_cast<int>(corner.x)) > 127) {
          usable = false;
          break;
        }
      }
      if (!usable)
        continue;
      ArucoTagPose pose;
      try {
        std::vector<cv::Point2f> refined;
        // This block is after the per-camera frequency gate. Both the PnP
        // residual and its covariance use exactly these refined observations.
        if (refine_pose_corners(image, mask, tag_corners, refined) &&
            estimate_tag_pose(id, timestamp, cam_id, refined, pose))
          batch.poses.push_back(std::move(pose));
      } catch (const cv::Exception &error) {
        PRINT_WARNING("[ARUCO-POSE] tag %d, camera %zu: %s\n", id, cam_id,
                      error.what());
      }
    }
  }
  // Replace, including empty batches: never relabel old results as current.
  std::lock_guard<std::mutex> lock(pose_results_mutex);
  pending_pose_batches[cam_id] = std::move(batch);
}

bool TrackAruco::estimate_tag_pose(
    int tag_id, double timestamp, size_t cam_id,
    const std::vector<cv::Point2f> &image_corners, ArucoTagPose &pose) {
  const double half = 0.5 * tag_pose_options.tag_size_m;
  // IPPE_SQUARE requires this exact order (matching decoded ArUco corners).
  const std::vector<cv::Point3d> object_points = {
      {-half, half, 0.0}, {half, half, 0.0},
      {half, -half, 0.0}, {-half, -half, 0.0}};
  const auto camera = camera_calib.at(cam_id);
  std::vector<cv::Point2d> normalized_corners;
  for (const auto &corner : image_corners) {
    const Vec2 normalized = camera->undistort(Vec2(corner.x, corner.y));
    if (!normalized.allFinite())
      return false;
    normalized_corners.emplace_back(normalized(0), normalized(1));
  }

  // Use normalized points: identity K, and NO second distortion correction.
  std::vector<cv::Mat> rotations, translations;
  cv::solvePnPGeneric(object_points, normalized_corners, cv::Matx33d::eye(),
                     cv::noArray(), rotations, translations, false,
                     cv::SOLVEPNP_IPPE_SQUARE);

  double best_error = std::numeric_limits<double>::infinity();
  double second_error = std::numeric_limits<double>::infinity();
  cv::Matx33d best_rotation;
  cv::Vec3d best_translation;
  for (size_t i = 0; i < rotations.size(); ++i) {
    cv::Mat rvec, tvec;
    rotations.at(i).convertTo(rvec, CV_64F);
    translations.at(i).convertTo(tvec, CV_64F);
    if (!cv::checkRange(rvec) || !cv::checkRange(tvec))
      continue;
    cv::Matx33d rotation;
    cv::Rodrigues(rvec, rotation);
    const cv::Vec3d translation(tvec.at<double>(0), tvec.at<double>(1),
                               tvec.at<double>(2));
    std::vector<cv::Point2d> pixels;
    if (!project_tag(camera, object_points, rotation, translation, pixels))
      continue;
    double squared_error = 0.0;
    for (size_t j = 0; j < pixels.size(); ++j) {
      const double dx = pixels[j].x - image_corners[j].x;
      const double dy = pixels[j].y - image_corners[j].y;
      squared_error += dx * dx + dy * dy;
    }
    const double error = std::sqrt(squared_error / 4.0);
    if (error < best_error) {
      second_error = best_error;
      best_error = error;
      best_rotation = rotation;
      best_translation = translation;
    } else if (error < second_error) {
      second_error = error;
    }
  }
  if (!std::isfinite(best_error) ||
      best_error > tag_pose_options.max_reprojection_error_px ||
      second_error - best_error < tag_pose_options.min_second_solution_gap_px)
    return false;

  Eigen::Matrix<double, 8, 6> J;
  std::vector<cv::Point2d> pixels;
  if (!project_tag(camera, object_points, best_rotation, best_translation,
                   pixels, &J))
    return false;
  const Eigen::JacobiSVD<Eigen::Matrix<double, 8, 6>> svd(J, Eigen::ComputeFullV);
  const auto singular_values = svd.singularValues();
  // Do not return an artificial zero variance for an unobservable direction.
  if (!singular_values.allFinite() || singular_values(0) <= 0.0 ||
      singular_values(5) <= singular_values(0) * 1e-6)
    return false;
  // Keep the configured noise floor after refinement. If detection was
  // downsized, retain the previous conservative factor rather than assuming
  // the subpixel fit recovered full-resolution measurement precision.
  const double sigma = tag_pose_options.corner_sigma_px *
                       (do_downsizing ? 2.0 : 1.0);
  // 8 scalar measurements - 6 pose unknowns = 2 residual degrees of freedom.
  const double variance = std::max(sigma * sigma, 2.0 * best_error * best_error);
  Eigen::Matrix<double, 6, 6> covariance =
      variance * svd.matrixV() *
      singular_values.array().square().inverse().matrix().asDiagonal() *
      svd.matrixV().transpose();
  covariance = (0.5 * (covariance + covariance.transpose())).eval();
  if (!covariance.allFinite())
    return false;

  pose.tag_id = tag_id;
  pose.camera_id = cam_id;
  pose.timestamp = timestamp;
  pose.R_C_T = best_rotation;
  pose.t_C_T = best_translation;
  pose.reprojection_error_px = best_error;
  for (int row = 0; row < 6; ++row)
    for (int col = 0; col < 6; ++col)
      pose.covariance.at(6 * row + col) = covariance(row, col);
  return true;
}

void TrackAruco::display_active(cv::Mat &img_out, int r1, int g1, int b1,
                                int r2, int g2, int b2, std::string overlay) {

  // Cache the images to prevent other threads from editing while we viz (which
  // can be slow)
  std::map<size_t, cv::Mat> img_last_cache, img_mask_last_cache;
  {
    std::lock_guard<std::mutex> lckv(mtx_last_vars);
    img_last_cache = img_last;
    img_mask_last_cache = img_mask_last;
  }
  auto ids_aruco_cache = ids_aruco;
  auto corners_cache = corners;
  auto rejects_cache = rejects;

  // Get the largest width and height
  int max_width = -1;
  int max_height = -1;
  for (auto const &pair : img_last_cache) {
    if (max_width < pair.second.cols)
      max_width = pair.second.cols;
    if (max_height < pair.second.rows)
      max_height = pair.second.rows;
  }

  // Return if we didn't have a last image
  if (img_last_cache.empty() || max_width == -1 || max_height == -1)
    return;

  // If the image is "small" thus we shoudl use smaller display codes
  bool is_small = (std::min(max_width, max_height) < 400);

  // If the image is "new" then draw the images from scratch
  // Otherwise, we grab the subset of the main image and draw on top of it
  bool image_new = ((int)img_last_cache.size() * max_width != img_out.cols ||
                    max_height != img_out.rows);

  // If new, then resize the current image
  if (image_new)
    img_out = cv::Mat(max_height, (int)img_last_cache.size() * max_width,
                      CV_8UC3, cv::Scalar(0, 0, 0));

  // Loop through each image, and draw
  int index_cam = 0;
  for (auto const &pair : img_last_cache) {
    // select the subset of the image
    cv::Mat img_temp;
    if (image_new)
      cv::cvtColor(img_last_cache[pair.first], img_temp, cv::COLOR_GRAY2RGB);
    else
      img_temp =
          img_out(cv::Rect(max_width * index_cam, 0, max_width, max_height));
    // draw...
    if (!ids_aruco_cache[pair.first].empty())
      cv::aruco::drawDetectedMarkers(img_temp, corners_cache[pair.first],
                                     ids_aruco_cache[pair.first]);
    if (!rejects_cache[pair.first].empty())
      cv::aruco::drawDetectedMarkers(img_temp, rejects_cache[pair.first],
                                     cv::noArray(), cv::Scalar(100, 0, 255));
    // Draw what camera this is
    auto txtpt = (is_small) ? cv::Point(10, 30) : cv::Point(30, 60);
    if (overlay == "") {
      cv::putText(img_temp, "CAM:" + std::to_string((int)pair.first), txtpt,
                  cv::FONT_HERSHEY_COMPLEX_SMALL, (is_small) ? 1.5 : 3.0,
                  cv::Scalar(0, 255, 0), 3);
    } else {
      cv::putText(img_temp, overlay, txtpt, cv::FONT_HERSHEY_COMPLEX_SMALL,
                  (is_small) ? 1.5 : 3.0, cv::Scalar(0, 0, 255), 3);
    }
    // Overlay the mask
    cv::Mat mask =
        cv::Mat::zeros(img_mask_last_cache[pair.first].rows,
                       img_mask_last_cache[pair.first].cols, CV_8UC3);
    mask.setTo(cv::Scalar(0, 0, 255), img_mask_last_cache[pair.first]);
    cv::addWeighted(mask, 0.1, img_temp, 1.0, 0.0, img_temp);
    // Replace the output image
    img_temp.copyTo(img_out(cv::Rect(max_width * index_cam, 0,
                                     img_last_cache[pair.first].cols,
                                     img_last_cache[pair.first].rows)));
    index_cam++;
  }
}

#endif
