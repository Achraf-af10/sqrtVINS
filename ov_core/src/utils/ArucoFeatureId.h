#ifndef OV_CORE_ARUCO_FEATURE_ID_H
#define OV_CORE_ARUCO_FEATURE_ID_H

#include <cstddef>

namespace ov_core {

// TrackAruco encodes corner n of tag k as k + n * numaruco, n in [0,3].
// numaruco is the number of reserved tag IDs, not the number of visible tags.
// TrackBase starts ordinary features at 4*numaruco+1 (one unused boundary ID).
inline bool is_aruco_feature(std::size_t feature_id, int numaruco) {
  return numaruco > 0 && feature_id < 4 * static_cast<std::size_t>(numaruco);
}

} // namespace ov_core
#endif
