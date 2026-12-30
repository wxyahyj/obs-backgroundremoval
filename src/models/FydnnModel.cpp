#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "FydnnModel.h"
#include "ModelYOLO.h"
#include "TrtDirect.h"

#include <obs-module.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
#include "../../tools/fydnn_bridge/FydnnBridgeApi.h"
}

namespace {
template <typename T> void Resolve(HMODULE mod, const char *name, T &fn)
{
    fn = reinterpret_cast<T>(GetProcAddress(mod, name));
    if (!fn) throw std::runtime_error(std::string("fydnn_bridge export missing: ") + name);
}

std::wstring PluginDirectory()
{
    HMODULE self = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&PluginDirectory), &self))
        throw std::runtime_error("cannot resolve OBS plugin module");
    wchar_t path[MAX_PATH * 4] = {};
    const DWORD n = GetModuleFileNameW(self, path, static_cast<DWORD>(std::size(path)));
    if (n == 0 || n >= std::size(path)) throw std::runtime_error("cannot resolve OBS plugin path");
    std::wstring out(path, path + n);
    const auto slash = out.find_last_of(L"\\/");
    return slash == std::wstring::npos ? std::wstring(L".") : out.substr(0, slash);
}

struct BridgeApi {
    HMODULE module = nullptr;
    FyDnnSession *(*create)(void) = nullptr;
    void (*destroy)(FyDnnSession *) = nullptr;
    int (*load)(FyDnnSession *, const char *) = nullptr;
    int (*inputInfo)(FyDnnSession *, int *, int *, int64_t *, int) = nullptr;
    int (*outputCount)(FyDnnSession *) = nullptr;
    int (*outputInfo)(FyDnnSession *, int, int *, int *, int64_t *, int) = nullptr;
    int (*run)(FyDnnSession *, const float *, size_t, float *, size_t, size_t *) = nullptr;
    const char *(*error)(const FyDnnSession *) = nullptr;

    void Load()
    {
        if (module) return;
        std::wstring dll = PluginDirectory() + L"\\fydnn_bridge.dll";
        module = LoadLibraryW(dll.c_str());
        if (!module) {
            char msg[96];
            std::snprintf(msg, sizeof(msg), "cannot load fydnn_bridge.dll (winerr=%lu)",
                          static_cast<unsigned long>(GetLastError()));
            throw std::runtime_error(std::string(msg) + "; expected next to plugin at plugin directory");
        }
        try {
            Resolve(module, "fydnn_bridge_create", create);
            Resolve(module, "fydnn_bridge_destroy", destroy);
            Resolve(module, "fydnn_bridge_load", load);
            Resolve(module, "fydnn_bridge_input_info", inputInfo);
            Resolve(module, "fydnn_bridge_output_count", outputCount);
            Resolve(module, "fydnn_bridge_output_info", outputInfo);
            Resolve(module, "fydnn_bridge_run", run);
            Resolve(module, "fydnn_bridge_error", error);
        } catch (...) {
            FreeLibrary(module);
            module = nullptr;
            throw;
        }
    }

    void Unload()
    {
        if (module) {
            FreeLibrary(module);
            module = nullptr;
        }
    }
};
} // namespace

struct FydnnModel::Impl {
    BridgeApi api;
    FyDnnSession *session = nullptr;
    std::unique_ptr<ModelYOLO> codec;
    std::vector<std::vector<int64_t>> outputShapes;
    std::vector<std::string> classNames;
    std::vector<float> inputBlob;
    std::vector<float> outputBlob;
    size_t inputElements = 0;
    size_t outputElements = 0;
    int inputWidth = 0;
    int inputHeight = 0;
    int inputDtype = 0;
    int outputDtype = 0;
    bool loaded = false;
    mutable std::mutex runMutex;
    unsigned long long lastLogRun = 0;
    unsigned long long runs = 0;
    double lastMs = 0.0, totalMs = 0.0, minMs = 1e30, maxMs = 0.0;

    ~Impl()
    {
        if (api.destroy && session) api.destroy(session);
        session = nullptr;
        api.Unload();
    }

    std::vector<std::string> Errors() const
    {
        std::vector<std::string> out;
        if (api.error && session) {
            const char *e = api.error(session);
            if (e && *e) out.emplace_back(e);
        }
        return out;
    }
    void ThrowIf(bool ok, int code, const char *what) const
    {
        if (ok) return;
        auto errs = Errors();
        std::string msg = std::string("fydnn ") + what + " failed (code=" + std::to_string(code) + ")";
        for (const auto &e : errs) msg += ": " + e;
        throw std::runtime_error(msg);
    }
};

FydnnModel::FydnnModel(Version version) : impl_(std::make_unique<Impl>())
{
    impl_->codec = std::make_unique<ModelYOLO>(version);
}

FydnnModel::~FydnnModel() = default;

void FydnnModel::loadModel(const std::string& modelPath, const std::string& useGPU,
                           int numThreads, int inputResolution)
{
    (void)useGPU;
    (void)numThreads;
    (void)inputResolution;
    if (modelPath.size() < 5 ||
        _stricmp(modelPath.c_str() + modelPath.size() - 5, ".fymf") != 0) {
        throw std::runtime_error("fydnn backend requires a converted .fymf model (use onnx2fymf.exe on .onnx first)");
    }
    auto &d = *impl_;
    d.api.Load();
    d.session = d.api.create();
    if (!d.session) throw std::runtime_error("fydnn_bridge_create returned null");
    int code = d.api.load(d.session, modelPath.c_str());
    d.ThrowIf(code == FYDNN_BRIDGE_OK, code, "load");
    int rank = 0;
    int64_t dims[16] = {};
    code = d.api.inputInfo(d.session, &d.inputDtype, &rank, dims, 16);
    d.ThrowIf(code == FYDNN_BRIDGE_OK, code, "input_info");
    if (rank != 4 || dims[0] != 1 || dims[1] != 3 || dims[2] <= 0 || dims[3] <= 0) {
        throw std::runtime_error("fydnn backend expects one NCHW RGB input [1,3,H,W]");
    }
    d.inputHeight = static_cast<int>(dims[2]);
    d.inputWidth = static_cast<int>(dims[3]);
    d.inputElements = 3ull * static_cast<size_t>(d.inputWidth) * static_cast<size_t>(d.inputHeight);
    const int outCount = d.api.outputCount(d.session);
    if (outCount < 1) throw std::runtime_error("fydnn backend model has no outputs");
    d.outputShapes.clear();
    for (int i = 0; i < outCount; ++i) {
        int type = 0, r = 0;
        int64_t od[16] = {};
        code = d.api.outputInfo(d.session, i, &type, &r, od, 16);
        d.ThrowIf(code == FYDNN_BRIDGE_OK, code, "output_info");
        if (i == 0) d.outputDtype = type;
        d.outputShapes.emplace_back(od, od + r);
    }
    size_t elems = 1;
    for (auto v : d.outputShapes[0]) {
        if (v <= 0) throw std::runtime_error("fydnn primary output has dynamic/negative shape");
        elems *= static_cast<size_t>(v);
    }
    d.outputElements = elems;
    d.outputBlob.resize(elems);
    d.codec->configureExternalCodec(d.inputWidth, d.inputHeight, d.outputShapes);
    if (!d.classNames.empty()) d.classNames.clear();
    d.loaded = true;
    obs_log(LOG_INFO, "[FydnnModel] Loaded Vulkan backend: input=%dx%d dtype=%s outputs=%d primary_elems=%zu",
            d.inputWidth, d.inputHeight, d.inputDtype == FYDNN_BRIDGE_TYPE_FP16 ? "FP16" : "FP32",
            outCount, d.outputElements);
}

std::vector<Detection> FydnnModel::inference(const cv::Mat& input)
{
    auto &d = *impl_;
    if (!d.loaded || input.empty()) return {};
    try {
        std::lock_guard<std::mutex> lock(d.runMutex);
        auto t0 = std::chrono::steady_clock::now();
        d.inputBlob = d.codec->preprocessForExternalBackend(input);
        if (d.inputBlob.size() != d.inputElements)
            throw std::runtime_error("fydnn preprocessed blob size mismatch");
        size_t written = 0;
        int code = d.api.run(d.session, d.inputBlob.data(), d.inputBlob.size(),
                             d.outputBlob.data(), d.outputBlob.size(), &written);
        d.ThrowIf(code == FYDNN_BRIDGE_OK, code, "run");
        if (written != d.outputElements) throw std::runtime_error("fydnn output size mismatch");
        auto det = d.codec->decodeExternalOutput(d.outputBlob.data(), d.outputShapes[0],
                                                 cv::Size(input.cols, input.rows));
        auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        d.runs++;
        d.lastMs = ms;
        d.totalMs += ms;
        d.minMs = std::min(d.minMs, ms);
        d.maxMs = std::max(d.maxMs, ms);
        if (d.runs == 1 || d.runs - d.lastLogRun >= 500) {
            d.lastLogRun = d.runs;
            obs_log(LOG_INFO, "[FydnnModel] Vulkan end-to-end p_avg=%.3fms last=%.3fms min=%.3f max=%.3f frames=%llu detections=%zu",
                    d.totalMs / static_cast<double>(d.runs), d.lastMs, d.minMs, d.maxMs,
                    d.runs, det.size());
        }
        return det;
    } catch (const std::exception &e) {
        obs_log(LOG_ERROR, "[FydnnModel] %s", e.what());
        return {};
    }
}

std::future<std::vector<Detection>> FydnnModel::asyncInference(const cv::Mat& input)
{
    return std::async(std::launch::async, [this, input]() { return inference(input); });
}

void FydnnModel::setConfidenceThreshold(float threshold) { impl_->codec->setConfidenceThreshold(threshold); }
void FydnnModel::setNMSThreshold(float threshold) { impl_->codec->setNMSThreshold(threshold); }
void FydnnModel::setTargetClass(int classId) { impl_->codec->setTargetClass(classId); }
void FydnnModel::setTargetClasses(const std::vector<int>& classIds) { impl_->codec->setTargetClasses(classIds); }
void FydnnModel::loadClassNames(const std::string& namesFile) { impl_->codec->loadClassNames(namesFile); }
void FydnnModel::setInputResolution(int resolution)
{
    if (impl_->loaded && resolution != impl_->inputWidth) {
        obs_log(LOG_WARNING, "[FydnnModel] .fymf input is fixed %dx%d; requested resolution %d ignored",
                impl_->inputWidth, impl_->inputHeight, resolution);
    }
}

FydnnModel::Version FydnnModel::getVersion() const { return impl_->codec->getVersion(); }
int FydnnModel::getInputWidth() const { return impl_->inputWidth; }
int FydnnModel::getInputHeight() const { return impl_->inputHeight; }
int FydnnModel::getNumClasses() const { return impl_->codec->getNumClasses(); }
const std::vector<std::string>& FydnnModel::getClassNames() const { return impl_->codec->getClassNames(); }

std::vector<Detection> FydnnModel::inferenceFromTextureDml(const DmlPreprocessedFrame&, int, int,
                                                           InferenceLatency*)
{
    return {};
}
std::vector<Detection> FydnnModel::inferenceFromTexture(void*, int, int, int, int, int, int,
                                                       InferenceLatency*)
{
    return {};
}

std::string FydnnModel::getLatencySummary() const
{
    const auto &d = *impl_;
    std::lock_guard<std::mutex> lock(d.runMutex);
    if (d.runs == 0) return "[FydnnModel] no completed inference yet\n";
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "[FydnnModel] Vulkan end-to-end (preproc+submit+sync+readback+decode) frames=%llu avg=%.3fms last=%.3f min=%.3f max=%.3f\n",
                  d.runs, d.totalMs / static_cast<double>(d.runs), d.lastMs, d.minMs, d.maxMs);
    return buf;
}
void FydnnModel::resetLatencyStats()
{
    auto &d = *impl_;
    std::lock_guard<std::mutex> lock(d.runMutex);
    d.runs = 0; d.lastLogRun = 0; d.lastMs = d.totalMs = d.maxMs = 0.0; d.minMs = 1e30;
}
