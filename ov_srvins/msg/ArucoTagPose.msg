# One accepted measurement of a physical DICT_6X6_1000 tag (not a corner ID).
int32 id
uint32 camera_id

# Pose of the tag centre in the IMU frame (header.frame_id = "imu").
# Stamp = image time + calibrated camera-to-IMU offset, applied once.
# Covariance: additive position and fixed-axis small rotation, in IMU axes.
# Conditional on known calibration/tag size; not a global/map covariance.
geometry_msgs/PoseWithCovarianceStamped pose

# RMS Euclidean reprojection error per corner, in tracker-input pixels.
float64 reprojection_error_px