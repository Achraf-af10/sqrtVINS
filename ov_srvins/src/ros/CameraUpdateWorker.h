// A single reusable worker for the ROS camera update dispatcher.
// No ROS dependency. The caller owns the callback's captured objects until stop().
#ifndef OV_SRVINS_CAMERA_UPDATE_WORKER_H
#define OV_SRVINS_CAMERA_UPDATE_WORKER_H

#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace ov_srvins {
class CameraUpdateWorker {
public:
  explicit CameraUpdateWorker(std::function<void(double)> update)
      : update_(std::move(update)), thread_([this] { run(); }) {}

  ~CameraUpdateWorker() { stop(); }
  CameraUpdateWorker(const CameraUpdateWorker &) = delete;
  CameraUpdateWorker &operator=(const CameraUpdateWorker &) = delete;

  // Exactly one outstanding trigger: discard triggers received while busy,
  // matching the original IMU callback's thread_update_running gate.
  // This never drops IMU samples: feed_measurement_imu runs before this call.
  bool try_submit(double timestamp) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopping_ || busy_) return false;
      timestamp_ = timestamp;
      busy_ = true;
      pending_ = true;
    }
    ready_.notify_one();
    return true;
  }

  // Called by the owning thread, never by update_ itself.
  // Sequential repeated calls are safe. No concurrent stop() calls.
  // Finish any accepted trigger (including one not yet started), then join.
  void stop() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    ready_.notify_one();
    if (thread_.joinable()) thread_.join();
  }

private:
  void run() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
      ready_.wait(lock, [this] { return stopping_ || pending_; });
      if (!pending_) return; // Only the stop predicate can be true here.
      const double timestamp = timestamp_;
      pending_ = false;
      lock.unlock();
      update_(timestamp); // No dispatcher mutex held during camera processing.
      lock.lock();
      busy_ = false;
      if (stopping_) return;
    }
  }

  std::function<void(double)> update_;
  std::mutex mutex_;
  std::condition_variable ready_;
  bool pending_ = false, busy_ = false, stopping_ = false;
  double timestamp_ = 0;
  // Last member: all shared state must be initialized before the thread starts.
  std::thread thread_;
};
} // namespace ov_srvins
#endif
