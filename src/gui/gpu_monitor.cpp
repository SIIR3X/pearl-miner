#include "gpu_monitor.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <chrono>
#include <cstdlib>

namespace gui {

namespace {

// The few NVML entry points used here (stable C ABI, nvml.h is not needed).
using nvmlReturn_t = int;
using nvmlDevice_t = void*;
struct nvmlUtilization_t {
    unsigned int gpu, memory;
};
constexpr nvmlReturn_t NVML_SUCCESS = 0;
constexpr int NVML_TEMPERATURE_GPU = 0;
constexpr int NVML_CLOCK_SM = 1, NVML_CLOCK_MEM = 2;

struct Nvml {
    HMODULE dll = nullptr;
    nvmlReturn_t (*init)() = nullptr;
    nvmlReturn_t (*shutdown)() = nullptr;
    nvmlReturn_t (*by_pci)(const char*, nvmlDevice_t*) = nullptr;
    nvmlReturn_t (*by_index)(unsigned int, nvmlDevice_t*) = nullptr;
    nvmlReturn_t (*name)(nvmlDevice_t, char*, unsigned int) = nullptr;
    nvmlReturn_t (*temperature)(nvmlDevice_t, int, unsigned int*) = nullptr;
    nvmlReturn_t (*power)(nvmlDevice_t, unsigned int*) = nullptr;
    nvmlReturn_t (*power_limit)(nvmlDevice_t, unsigned int*) = nullptr;
    nvmlReturn_t (*clock)(nvmlDevice_t, int, unsigned int*) = nullptr;
    nvmlReturn_t (*fan)(nvmlDevice_t, unsigned int*) = nullptr;
    nvmlReturn_t (*util)(nvmlDevice_t, nvmlUtilization_t*) = nullptr;

    template <class F>
    void get(F& f, const char* sym) {
        f = reinterpret_cast<F>(GetProcAddress(dll, sym));
    }
    bool load(std::string& error) {
        // The driver installs nvml.dll in System32; older drivers only in NVSMI.
        dll = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!dll) {
            wchar_t pf[MAX_PATH];
            DWORD n = GetEnvironmentVariableW(L"ProgramW6432", pf, MAX_PATH);
            if (n && n < MAX_PATH) {
                std::wstring p = std::wstring(pf) + L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
                dll = LoadLibraryExW(p.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
            }
        }
        if (!dll) {
            error = "nvml.dll not found";
            return false;
        }
        get(init, "nvmlInit_v2");
        get(shutdown, "nvmlShutdown");
        get(by_pci, "nvmlDeviceGetHandleByPciBusId_v2");
        get(by_index, "nvmlDeviceGetHandleByIndex_v2");
        get(name, "nvmlDeviceGetName");
        get(temperature, "nvmlDeviceGetTemperature");
        get(power, "nvmlDeviceGetPowerUsage");
        get(power_limit, "nvmlDeviceGetEnforcedPowerLimit");
        get(clock, "nvmlDeviceGetClockInfo");
        get(fan, "nvmlDeviceGetFanSpeed");
        get(util, "nvmlDeviceGetUtilizationRates");
        if (!init || !shutdown || !by_index) {
            error = "nvml.dll lacks the expected functions";
            return false;
        }
        if (init() != NVML_SUCCESS) {
            error = "NVML initialisation failed";
            return false;
        }
        return true;
    }
    void unload() {
        if (dll) {
            if (shutdown) shutdown();
            FreeLibrary(dll);
        }
        dll = nullptr;
    }
};

}  // namespace

void GpuMonitor::start(const std::string& pci_bus_id, int period_ms) {
    stop();
    stop_ = false;
    thread_ = std::thread(&GpuMonitor::loop, this, pci_bus_id, period_ms);
}

void GpuMonitor::stop() {
    stop_ = true;
    if (thread_.joinable()) thread_.join();
}

GpuSample GpuMonitor::sample() {
    std::lock_guard<std::mutex> lk(mu_);
    return last_;
}

void GpuMonitor::loop(std::string pci_bus_id, int period_ms) {
    Nvml nv;
    GpuSample s;
    nvmlDevice_t dev = nullptr;
    if (nv.load(s.error)) {
        if (!pci_bus_id.empty() && nv.by_pci && nv.by_pci(pci_bus_id.c_str(), &dev) != NVML_SUCCESS) dev = nullptr;
        if (!dev && nv.by_index(0, &dev) != NVML_SUCCESS) dev = nullptr;
        if (!dev) s.error = "no NVML device";
    }
    if (dev) {
        s.nvml = true;
        char buf[96] = {};
        if (nv.name && nv.name(dev, buf, sizeof buf) == NVML_SUCCESS) s.name = buf;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        last_ = s;
    }
    while (dev && !stop_) {
        unsigned int v = 0;
        s.temp_c = nv.temperature && nv.temperature(dev, NVML_TEMPERATURE_GPU, &v) == NVML_SUCCESS ? (int)v : -1;
        s.power_w = nv.power && nv.power(dev, &v) == NVML_SUCCESS ? v / 1000.0 : -1;
        s.power_limit_w = nv.power_limit && nv.power_limit(dev, &v) == NVML_SUCCESS ? v / 1000.0 : -1;
        s.sm_mhz = nv.clock && nv.clock(dev, NVML_CLOCK_SM, &v) == NVML_SUCCESS ? (int)v : -1;
        s.mem_mhz = nv.clock && nv.clock(dev, NVML_CLOCK_MEM, &v) == NVML_SUCCESS ? (int)v : -1;
        s.fan_pct = nv.fan && nv.fan(dev, &v) == NVML_SUCCESS ? (int)v : -1;
        nvmlUtilization_t u{};
        s.util_pct = nv.util && nv.util(dev, &u) == NVML_SUCCESS ? (int)u.gpu : -1;
        {
            std::lock_guard<std::mutex> lk(mu_);
            last_ = s;
        }
        for (int waited = 0; waited < period_ms && !stop_; waited += 50) Sleep(50);
    }
    nv.unload();
}

}  // namespace gui
