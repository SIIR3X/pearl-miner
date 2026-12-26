// GPU telemetry for the Windows interface, read through NVML (nvml.dll, part of
// the NVIDIA driver). The library is loaded at run time: without it, or if a
// query is not supported by the card, the values are simply reported as absent.
//
// Sampling runs on its own thread (NVML calls may take a few milliseconds), the
// window only reads the last snapshot.
#pragma once
#include <atomic>
#include <mutex>
#include <string>
#include <thread>

namespace gui {

struct GpuSample {
    bool nvml = false;        // NVML loaded and the device found
    std::string name;         // as NVML reports it
    int temp_c = -1;          // core temperature
    double power_w = -1;      // board power draw
    double power_limit_w = -1;
    int sm_mhz = -1, mem_mhz = -1;
    int fan_pct = -1;
    int util_pct = -1;        // GPU utilisation
    std::string error;        // why NVML is not available
};

class GpuMonitor {
   public:
    GpuMonitor() = default;
    ~GpuMonitor() { stop(); }
    // pci_bus_id: the CUDA device's PCI bus id ("0000:01:00.0"), empty = first device.
    void start(const std::string& pci_bus_id, int period_ms = 1000);
    void stop();
    GpuSample sample();

   private:
    void loop(std::string pci_bus_id, int period_ms);
    std::thread thread_;
    std::atomic<bool> stop_{false};
    std::mutex mu_;
    GpuSample last_;
};

}  // namespace gui
