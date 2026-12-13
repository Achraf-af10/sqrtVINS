// Optional queue instrumentation. No ROS dependency; all durations use steady_clock.
#ifndef OV_SRVINS_QUEUE_PROBE_H
#define OV_SRVINS_QUEUE_PROBE_H
#include <chrono>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace ov_srvins {
class QueueProbe {
public:
  struct Row {
    const char *kind = "unknown";
    double steady_s = 0, stamp_s = 0;
    int camera = -1;
    double wait_ms = 0, hold_ms = 0;
    size_t depth = 0;
    double residence_ms = 0, filter_ms = 0, visualize_ms = 0, imu_lead_ms = 0;
    size_t processed = 0;
    double prepare_ms = 0;
  };
  explicit QueueProbe(const char *path = std::getenv("SQRTVINS_QUEUE_CSV")) {
    if (!path || !*path) return;
    output.open(path);
    if (!output) throw std::runtime_error("Cannot open SQRTVINS_QUEUE_CSV");
    enabled_ = true;
    rows.reserve(capacity);
    batch.reserve(capacity);
    output << "kind,steady_s,stamp_s,camera,wait_ms,hold_ms,depth,residence_ms,filter_ms,visualize_ms,imu_lead_ms,processed,prepare_ms\n";
    output.flush();
  }
  bool enabled() const { return enabled_; }
  double now() const {
    if (!enabled_) return 0;
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  void add(Row row) {
    if (!enabled_) return;
    std::lock_guard<std::mutex> lock(rows_mutex);
    if (rows.size() == capacity) { ++lost; return; }
    rows.push_back(row);
  }
  // Both methods below must be called under camera_queue_mtx.
  void queued(double stamp, int camera) {
    if (enabled_) enqueued[{stamp, camera}].push_back(now());
  }
  double take(double stamp, int camera) {
    if (!enabled_) return 0;
    auto it = enqueued.find({stamp, camera});
    if (it == enqueued.end()) return std::numeric_limits<double>::quiet_NaN();
    const double age = 1000 * (now() - it->second.front());
    it->second.pop_front();
    if (it->second.empty()) enqueued.erase(it);
    return age;
  }
  // Timer callback only. Never called while holding camera_queue_mtx.
  void flush() {
    if (!enabled_) return;
    std::lock_guard<std::mutex> writer_lock(writer_mutex);
    batch.clear();
    size_t lost_batch;
    {
      std::lock_guard<std::mutex> lock(rows_mutex);
      batch.swap(rows);
      lost_batch = lost;
      lost = 0;
    }
    output << std::setprecision(17);
    for (const auto &r : batch)
      output << r.kind << ',' << r.steady_s << ',' << r.stamp_s << ',' << r.camera << ','
             << r.wait_ms << ',' << r.hold_ms << ',' << r.depth << ',' << r.residence_ms << ','
             << r.filter_ms << ',' << r.visualize_ms << ',' << r.imu_lead_ms << ','
             << r.processed << ',' << r.prepare_ms << '\n';
    if (lost_batch) output << "lost," << now() << ",0,-1,0,0,0,0,0,0,0," << lost_batch << ",0\n";
    output.flush();
    if (!output) throw std::runtime_error("Cannot write SQRTVINS_QUEUE_CSV");
  }
private:
  static constexpr size_t capacity = 16384;
  bool enabled_ = false;
  std::ofstream output;
  std::mutex rows_mutex, writer_mutex;
  std::vector<Row> rows, batch;
  size_t lost = 0;
  std::map<std::pair<double, int>, std::deque<double>> enqueued;
};
} // namespace ov_srvins
#endif
