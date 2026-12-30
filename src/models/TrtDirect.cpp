#include "TrtDirect.h"

#ifdef HAVE_TENSORRT_DIRECT

#include <windows.h>
#include <d3d11.h>
#include <dxgi.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_d3d11_interop.h>
#pragma warning(push)
#pragma warning(disable : 4996 4251 4275 4100)
#include <NvInfer.h>
#pragma warning(pop)
#include <obs-module.h>
#include <plugin-support.h>

#include "CudaPreprocessor.cuh"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

namespace {

class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            fprintf(stderr, "[TrtDirect] %s\n", msg);
    }
};

std::vector<char> readBinaryFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    std::streamsize n = f.tellg();
    if (n <= 0) return {};
    f.seekg(0, std::ios::beg);
    std::vector<char> buf(static_cast<size_t>(n));
    if (!f.read(buf.data(), n)) return {};
    return buf;
}

// Load nvinfer_10.dll from the plugin directory first so the delay-loaded
// import resolves even when TensorRT\lib is not on PATH.
bool ensureTensorRtDllLoaded() {
    if (GetModuleHandleW(L"nvinfer_10.dll")) return true;

    HMODULE self = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                           GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&ensureTensorRtDllLoaded),
                           &self)) {
        wchar_t path[MAX_PATH] = {};
        DWORD n = GetModuleFileNameW(self, path, MAX_PATH);
        if (n > 0 && n < MAX_PATH) {
            std::wstring p(path, n);
            size_t slash = p.find_last_of(L"\\/");
            if (slash != std::wstring::npos) {
                std::wstring dllPath = p.substr(0, slash + 1) + L"nvinfer_10.dll";
                if (GetFileAttributesW(dllPath.c_str()) != INVALID_FILE_ATTRIBUTES)
                    LoadLibraryExW(dllPath.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
            }
        }
    }
    if (GetModuleHandleW(L"nvinfer_10.dll")) return true;
    return LoadLibraryW(L"nvinfer_10.dll") != nullptr;
}

std::string cudaErrText(cudaError_t e) {
    return std::string(cudaGetErrorString(e)) + " (" + std::to_string(static_cast<int>(e)) + ")";
}

void logInteropDiag(ID3D11Texture2D* tex) {
    int devs = 0;
    cudaGetDeviceCount(&devs);
    for (int i = 0; i < devs && i < 8; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) == cudaSuccess) {
            unsigned long long luid = 0;
            memcpy(&luid, prop.luid, 8);
            obs_log(LOG_INFO, "[TrtDirect] cuda device %d LUID=%016llx nodeMask=%u",
                    i, luid, prop.luidDeviceNodeMask);
        }
    }
    if (!tex) {
        obs_log(LOG_INFO, "[TrtDirect] d3d11Texture is null");
        return;
    }
    D3D11_TEXTURE2D_DESC td{};
    tex->GetDesc(&td);
    obs_log(LOG_INFO, "[TrtDirect] tex %ux%u fmt=%u bind=0x%x misc=0x%x usage=%u",
            td.Width, td.Height, static_cast<unsigned>(td.Format), td.BindFlags,
            td.MiscFlags, static_cast<unsigned>(td.Usage));
    ID3D11Device* dev = nullptr;
    tex->GetDevice(&dev);
    if (dev) {
        IDXGIDevice* dxdev = nullptr;
        if (SUCCEEDED(dev->QueryInterface(__uuidof(IDXGIDevice),
                                          reinterpret_cast<void**>(&dxdev))) && dxdev) {
            IDXGIAdapter* adapter = nullptr;
            if (SUCCEEDED(dxdev->GetAdapter(&adapter)) && adapter) {
                DXGI_ADAPTER_DESC ad{};
                adapter->GetDesc(&ad);
                obs_log(LOG_INFO, "[TrtDirect] obs d3d11 adapter LUID=%08x%08x desc=%ls",
                        static_cast<unsigned>(ad.AdapterLuid.HighPart),
                        static_cast<unsigned>(ad.AdapterLuid.LowPart), ad.Description);
                adapter->Release();
            }
            dxdev->Release();
        }
        dev->Release();
    }
}

} // namespace

struct TrtDirect::Impl {
    TrtLogger logger;
    nvinfer1::IRuntime* runtime = nullptr;
    nvinfer1::ICudaEngine* engine = nullptr;
    nvinfer1::IExecutionContext* context = nullptr;
    std::string inputName;
    std::string outputName;

    int inW = 0, inH = 0;
    int outRows = 0, outCols = 0;
    size_t inElems = 0;
    size_t outElems = 0;

    int device = -1;
    cudaStream_t stream = nullptr;
    float* dInput = nullptr;
    float* dOutput = nullptr;
    float* hOutput = nullptr;

    // texture interop state
    void* registeredTex = nullptr;
    int registeredW = 0, registeredH = 0;
    cudaGraphicsResource_t resource = nullptr;
    cudaArray_t capturedArray = nullptr;
    cudaSurfaceObject_t surface = 0;

    // OBS texrender textures are DXGI_FORMAT_B8G8R8A8_TYPELESS, which CUDA
    // interop cannot register. We mirror them into our own typed BGRA8 texture
    // on the same D3D11 device via a GPU CopyResource.
    ID3D11Texture2D* typedCopy = nullptr;
    ID3D11Device* typedCopyDevice = nullptr;
    ID3D11DeviceContext* typedCopyCtx = nullptr;
    int typedCopyW = 0, typedCopyH = 0;
    DXGI_FORMAT typedCopyFormat = DXGI_FORMAT_UNKNOWN;

    // Last source texture description (avoid GetDesc per frame)
    ID3D11Texture2D* cachedSrcTex = nullptr;
    D3D11_TEXTURE2D_DESC cachedSrcDesc{};

    // CUDA Graph captured for the current crop rectangle
    int capCropX = -1, capCropY = -1, capCropW = -1, capCropH = -1;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graphExec = nullptr;
    bool graphValid = false;
    bool graphDisabled = false; // capture failed or mapped array unstable

    bool initialized = false;
    std::string error;

    // per-stage wall-clock accumulators (render thread only)
    double sumCopyMs = 0, sumPrepMs = 0, sumMapMs = 0;
    double sumLaunchMs = 0, sumUnmapMs = 0, sumSyncMs = 0, sumTotalMs = 0;
    int stageCount = 0;
};

namespace {

void clearGraph(TrtDirect::Impl& d) {
    if (d.graphExec) { cudaGraphExecDestroy(d.graphExec); d.graphExec = nullptr; }
    if (d.graph) { cudaGraphDestroy(d.graph); d.graph = nullptr; }
    if (d.surface) { cudaDestroySurfaceObject(d.surface); d.surface = 0; }
    d.capturedArray = nullptr;
    d.graphValid = false;
    d.capCropX = d.capCropY = d.capCropW = d.capCropH = -1;
}

void releaseInterop(TrtDirect::Impl& d) {
    clearGraph(d);
    if (d.resource) {
        cudaGraphicsUnregisterResource(d.resource);
        d.resource = nullptr;
    }
    d.registeredTex = nullptr;
    d.registeredW = d.registeredH = 0;
    d.graphDisabled = false;
}

bool ensureTypedCopy(TrtDirect::Impl& d, ID3D11Texture2D* src, const D3D11_TEXTURE2D_DESC& sd,
                     int mirrorW, int mirrorH) {
    if (!src) return false;
    DXGI_FORMAT typedFmt = DXGI_FORMAT_UNKNOWN;
    switch (sd.Format) {
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: typedFmt = DXGI_FORMAT_B8G8R8A8_UNORM; break;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: typedFmt = DXGI_FORMAT_R8G8B8A8_UNORM; break;
    case DXGI_FORMAT_B8G8R8X8_TYPELESS: typedFmt = DXGI_FORMAT_B8G8R8A8_UNORM; break;
    default: typedFmt = sd.Format; break;
    }
    if (d.typedCopy && d.typedCopyDevice && d.typedCopyCtx &&
        d.typedCopyW == mirrorW && d.typedCopyH == mirrorH &&
        d.typedCopyFormat == typedFmt) {
        return true;
    }
    // (Re)create the typed mirror; first drop any registration that points at it.
    releaseInterop(d);
    if (d.typedCopy) { d.typedCopy->Release(); d.typedCopy = nullptr; }
    if (d.typedCopyCtx) { d.typedCopyCtx->Release(); d.typedCopyCtx = nullptr; }
    if (d.typedCopyDevice) { d.typedCopyDevice->Release(); d.typedCopyDevice = nullptr; }
    ID3D11Device* dev = nullptr;
    src->GetDevice(&dev);
    if (!dev) return false;

    D3D11_TEXTURE2D_DESC td{};
    td.Width = static_cast<UINT>(mirrorW);
    td.Height = static_cast<UINT>(mirrorH);
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = typedFmt;
    td.SampleDesc.Count = 1;
    td.SampleDesc.Quality = 0;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    td.CPUAccessFlags = 0;
    td.MiscFlags = 0;
    HRESULT hr = dev->CreateTexture2D(&td, nullptr, &d.typedCopy);
    if (FAILED(hr) || !d.typedCopy) {
        d.typedCopy = nullptr;
        d.typedCopyDevice = nullptr;
        dev->Release();
        d.error = "[TrtDirect] CreateTexture2D(typed mirror) failed";
        return false;
    }
    dev->GetImmediateContext(&d.typedCopyCtx);
    if (!d.typedCopyCtx) {
        d.typedCopy->Release();
        d.typedCopy = nullptr;
        dev->Release();
        d.error = "[TrtDirect] GetImmediateContext failed";
        return false;
    }
    d.typedCopyDevice = dev; // keeps the ref from GetDevice
    d.typedCopyW = mirrorW;
    d.typedCopyH = mirrorH;
    d.typedCopyFormat = typedFmt;
    obs_log(LOG_INFO, "[TrtDirect] typed mirror created: %ux%u fmt=%u (src fmt=%u)",
            td.Width, td.Height, static_cast<unsigned>(typedFmt),
            static_cast<unsigned>(sd.Format));
    return true;
}

bool captureGraphForCrop(TrtDirect::Impl& d, int cropX, int cropY, int cropW, int cropH) {
    clearGraph(d);
    if (d.graphDisabled) return false;
    if (cudaStreamSynchronize(d.stream) != cudaSuccess) return false;

    cudaError_t e = cudaGraphicsMapResources(1, &d.resource, d.stream);
    if (e != cudaSuccess) {
        d.error = "[TrtDirect] cudaGraphicsMapResources failed: " + cudaErrText(e);
        return false;
    }

    cudaArray_t arr = nullptr;
    e = cudaGraphicsSubResourceGetMappedArray(&arr, d.resource, 0, 0);
    if (e != cudaSuccess || !arr) {
        cudaGraphicsUnmapResources(1, &d.resource, d.stream);
        cudaStreamSynchronize(d.stream);
        d.error = "[TrtDirect] cudaGraphicsSubResourceGetMappedArray failed: " + cudaErrText(e);
        d.graphDisabled = true;
        return false;
    }

    cudaResourceDesc rd;
    memset(&rd, 0, sizeof(rd));
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = arr;
    cudaSurfaceObject_t surf = 0;
    e = cudaCreateSurfaceObject(&surf, &rd);
    if (e != cudaSuccess || !surf) {
        cudaGraphicsUnmapResources(1, &d.resource, d.stream);
        cudaStreamSynchronize(d.stream);
        d.error = "[TrtDirect] cudaCreateSurfaceObject failed: " + cudaErrText(e);
        d.graphDisabled = true;
        return false;
    }

    bool ok = true;
    e = cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal);
    if (e != cudaSuccess) {
        d.error = "[TrtDirect] cudaStreamBeginCapture failed: " + cudaErrText(e);
        ok = false;
    }

    if (ok) {
        LetterboxParams params = calculateLetterboxParams(cropW, cropH, d.inW, d.inH);
        ok = cudaLetterboxAndPreprocessWithParamsCropSurface(
            surf, d.dInput, params, cropX, cropY, d.stream);
        if (!ok) d.error = "[TrtDirect] letterbox kernel launch failed during capture";
    }
    if (ok && !d.context->enqueueV3(d.stream)) {
        ok = false;
        d.error = "[TrtDirect] enqueueV3 failed during capture";
    }
    if (ok) {
        e = cudaMemcpyAsync(d.hOutput, d.dOutput, d.outElems * sizeof(float),
                            cudaMemcpyDeviceToHost, d.stream);
        if (e != cudaSuccess) {
            ok = false;
            d.error = "[TrtDirect] cudaMemcpyAsync failed during capture: " + cudaErrText(e);
        }
    }

    cudaGraph_t g = nullptr;
    cudaError_t endErr = cudaStreamEndCapture(d.stream, &g);
    if (endErr != cudaSuccess) {
        if (ok) d.error = "[TrtDirect] cudaStreamEndCapture failed: " + cudaErrText(endErr);
        ok = false;
        g = nullptr;
    }

    cudaGraphicsUnmapResources(1, &d.resource, d.stream);
    cudaStreamSynchronize(d.stream);
    cudaGetLastError(); // clear any sticky state from a failed capture

    if (!ok || !g) {
        if (g) cudaGraphDestroy(g);
        cudaDestroySurfaceObject(surf);
        d.graphDisabled = true;
        return false;
    }

    cudaGraphExec_t exec = nullptr;
    e = cudaGraphInstantiate(&exec, g, 0);
    if (e != cudaSuccess || !exec) {
        cudaGraphDestroy(g);
        cudaDestroySurfaceObject(surf);
        d.error = "[TrtDirect] cudaGraphInstantiate failed: " + cudaErrText(e);
        d.graphDisabled = true;
        return false;
    }
    cudaGraphUpload(exec, d.stream);
    cudaStreamSynchronize(d.stream);

    // The graph nodes reference the mapped CUDA array; verify the pointer is
    // stable across map/unmap before trusting replay.
    cudaArray_t arr2 = nullptr;
    e = cudaGraphicsMapResources(1, &d.resource, d.stream);
    if (e == cudaSuccess) {
        cudaGraphicsSubResourceGetMappedArray(&arr2, d.resource, 0, 0);
        cudaGraphicsUnmapResources(1, &d.resource, d.stream);
        cudaStreamSynchronize(d.stream);
    }
    if (arr2 != arr) {
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(g);
        cudaDestroySurfaceObject(surf);
        d.error = "[TrtDirect] mapped array pointer unstable across map/unmap; using non-graph path";
        d.graphDisabled = true;
        return false;
    }

    d.graph = g;
    d.graphExec = exec;
    d.surface = surf;
    d.capturedArray = arr;
    d.capCropX = cropX;
    d.capCropY = cropY;
    d.capCropW = cropW;
    d.capCropH = cropH;
    d.graphValid = true;
    d.error.clear();
    return true;
}

} // namespace

TrtDirect::TrtDirect() : impl_(nullptr) {}

TrtDirect::~TrtDirect() {
    shutdown();
}

bool TrtDirect::init(const std::string& enginePath) {
    shutdown();
    impl_ = new Impl();
    Impl& d = *impl_;

    if (!ensureTensorRtDllLoaded()) {
        d.error = "[TrtDirect] nvinfer_10.dll not found (put it beside obs-backgroundremoval.dll or add TensorRT\\lib to PATH)";
        obs_log(LOG_WARNING, "%s", d.error.c_str());
        return false;
    }

    int devCount = 0;
    if (cudaGetDeviceCount(&devCount) != cudaSuccess || devCount <= 0) {
        d.error = "[TrtDirect] no CUDA device available";
        obs_log(LOG_WARNING, "%s", d.error.c_str());
        return false;
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        d.error = "[TrtDirect] cudaSetDevice(0) failed";
        obs_log(LOG_WARNING, "%s", d.error.c_str());
        return false;
    }
    d.device = 0;

    std::vector<char> blob = readBinaryFile(enginePath);
    if (blob.empty()) {
        d.error = "[TrtDirect] failed to read engine file: " + enginePath;
        obs_log(LOG_WARNING, "%s", d.error.c_str());
        return false;
    }

    d.runtime = nvinfer1::createInferRuntime(d.logger);
    if (!d.runtime) {
        d.error = "[TrtDirect] createInferRuntime failed";
        obs_log(LOG_WARNING, "%s", d.error.c_str());
        return false;
    }
    d.engine = d.runtime->deserializeCudaEngine(blob.data(), blob.size());
    if (!d.engine) {
        d.error = "[TrtDirect] deserializeCudaEngine failed: " + enginePath;
        obs_log(LOG_WARNING, "%s", d.error.c_str());
        return false;
    }
    d.context = d.engine->createExecutionContext();
    if (!d.context) {
        d.error = "[TrtDirect] createExecutionContext failed";
        obs_log(LOG_WARNING, "%s", d.error.c_str());
        return false;
    }

    for (int i = 0; i < d.engine->getNbIOTensors(); ++i) {
        const char* name = d.engine->getIOTensorName(i);
        if (!name) continue;
        auto mode = d.engine->getTensorIOMode(name);
        auto dims = d.engine->getTensorShape(name);
        auto dtype = d.engine->getTensorDataType(name);
        if (mode == nvinfer1::TensorIOMode::kINPUT && d.inputName.empty()) {
            if (dtype != nvinfer1::DataType::kFLOAT || dims.nbDims != 4 ||
                dims.d[0] != 1 || dims.d[1] != 3 || dims.d[2] <= 0 || dims.d[3] <= 0) {
                d.error = "[TrtDirect] unsupported input tensor layout (need float [1,3,H,W])";
                obs_log(LOG_WARNING, "%s", d.error.c_str());
                return false;
            }
            d.inputName = name;
            d.inH = static_cast<int>(dims.d[2]);
            d.inW = static_cast<int>(dims.d[3]);
            d.inElems = static_cast<size_t>(3) * static_cast<size_t>(d.inH) * static_cast<size_t>(d.inW);
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT && d.outputName.empty()) {
            if (dtype != nvinfer1::DataType::kFLOAT) {
                d.error = "[TrtDirect] unsupported output dtype (need float)";
                obs_log(LOG_WARNING, "%s", d.error.c_str());
                return false;
            }
            int rows = 0, cols = 0;
            if (dims.nbDims == 3) { rows = static_cast<int>(dims.d[1]); cols = static_cast<int>(dims.d[2]); }
            else if (dims.nbDims == 2) { rows = static_cast<int>(dims.d[0]); cols = static_cast<int>(dims.d[1]); }
            if (rows <= 0 || cols <= 0) {
                d.error = "[TrtDirect] dynamic/unsupported output tensor shape";
                obs_log(LOG_WARNING, "%s", d.error.c_str());
                return false;
            }
            d.outputName = name;
            d.outRows = rows;
            d.outCols = cols;
        }
    }
    if (d.inputName.empty() || d.outputName.empty()) {
        d.error = "[TrtDirect] engine is missing an input or output tensor";
        obs_log(LOG_WARNING, "%s", d.error.c_str());
        return false;
    }
    if (d.outCols != 6) {
        d.error = "[TrtDirect] only end2end [N,6] outputs are supported (engine output cols=" +
                  std::to_string(d.outCols) + ")";
        obs_log(LOG_WARNING, "%s", d.error.c_str());
        return false;
    }
    d.outElems = static_cast<size_t>(d.outRows) * static_cast<size_t>(d.outCols);

    cudaError_t e = cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) {
        d.error = "[TrtDirect] cudaStreamCreateWithFlags failed: " + cudaErrText(e);
        obs_log(LOG_WARNING, "%s", d.error.c_str());
        return false;
    }
    e = cudaMalloc(&d.dInput, d.inElems * sizeof(float));
    if (e != cudaSuccess) {
        d.error = "[TrtDirect] cudaMalloc(input) failed: " + cudaErrText(e);
        obs_log(LOG_WARNING, "%s", d.error.c_str());
        return false;
    }
    e = cudaMalloc(&d.dOutput, d.outElems * sizeof(float));
    if (e != cudaSuccess) {
        d.error = "[TrtDirect] cudaMalloc(output) failed: " + cudaErrText(e);
        obs_log(LOG_WARNING, "%s", d.error.c_str());
        return false;
    }
    e = cudaMallocHost(reinterpret_cast<void**>(&d.hOutput), d.outElems * sizeof(float));
    if (e != cudaSuccess) {
        d.error = "[TrtDirect] cudaMallocHost(output) failed: " + cudaErrText(e);
        obs_log(LOG_WARNING, "%s", d.error.c_str());
        return false;
    }
    cudaMemsetAsync(d.dInput, 0, d.inElems * sizeof(float), d.stream);
    cudaMemsetAsync(d.dOutput, 0, d.outElems * sizeof(float), d.stream);
    cudaStreamSynchronize(d.stream);

    if (!d.context->setTensorAddress(d.inputName.c_str(), d.dInput) ||
        !d.context->setTensorAddress(d.outputName.c_str(), d.dOutput)) {
        d.error = "[TrtDirect] setTensorAddress failed";
        obs_log(LOG_WARNING, "%s", d.error.c_str());
        return false;
    }

    d.initialized = true;
    obs_log(LOG_INFO, "[TrtDirect] Engine loaded: %s (input %dx%d, output %d x %d)",
            enginePath.c_str(), d.inW, d.inH, d.outRows, d.outCols);
    return true;
}

void TrtDirect::shutdown() {
    if (!impl_) return;
    Impl& d = *impl_;
    if (d.device >= 0) cudaSetDevice(d.device);

    releaseInterop(d);

    if (d.stream) {
        cudaStreamSynchronize(d.stream);
        cudaStreamDestroy(d.stream);
        d.stream = nullptr;
    }
    if (d.hOutput) { cudaFreeHost(d.hOutput); d.hOutput = nullptr; }
    if (d.dInput) { cudaFree(d.dInput); d.dInput = nullptr; }
    if (d.dOutput) { cudaFree(d.dOutput); d.dOutput = nullptr; }
    if (d.context) { delete d.context; d.context = nullptr; }
    if (d.engine) { delete d.engine; d.engine = nullptr; }
    if (d.runtime) { delete d.runtime; d.runtime = nullptr; }
    if (d.typedCopy) { d.typedCopy->Release(); d.typedCopy = nullptr; }
    if (d.typedCopyCtx) { d.typedCopyCtx->Release(); d.typedCopyCtx = nullptr; }
    if (d.typedCopyDevice) { d.typedCopyDevice->Release(); d.typedCopyDevice = nullptr; }

    d.initialized = false;
    delete impl_;
    impl_ = nullptr;
}

bool TrtDirect::ready() const {
    return impl_ && impl_->initialized;
}

int TrtDirect::inputWidth() const { return impl_ ? impl_->inW : 0; }
int TrtDirect::inputHeight() const { return impl_ ? impl_->inH : 0; }
int TrtDirect::outputRows() const { return impl_ ? impl_->outRows : 0; }
int TrtDirect::outputCols() const { return impl_ ? impl_->outCols : 0; }

const std::string& TrtDirect::lastError() const {
    static const std::string empty;
    return impl_ ? impl_->error : empty;
}

const float* TrtDirect::infer(void* d3d11Texture, int texW, int texH,
                              int cropX, int cropY, int cropW, int cropH,
                              double* outGpuMs) {
    if (!impl_ || !impl_->initialized || !d3d11Texture || texW <= 0 || texH <= 0)
        return nullptr;
    Impl& d = *impl_;
    if (cudaSetDevice(d.device) != cudaSuccess) {
        d.error = "[TrtDirect] cudaSetDevice failed";
        return nullptr;
    }

    if (cropX < 0) cropX = 0;
    if (cropY < 0) cropY = 0;
    if (cropW <= 0 || cropX + cropW > texW) cropW = texW - cropX;
    if (cropH <= 0 || cropY + cropH > texH) cropH = texH - cropY;
    if (cropW <= 0 || cropH <= 0) {
        d.error = "[TrtDirect] invalid crop rectangle";
        return nullptr;
    }

    auto t0 = std::chrono::steady_clock::now();
    auto tp = t0;
    auto lapMs = [&tp]() {
        auto now = std::chrono::steady_clock::now();
        double v = std::chrono::duration<double, std::milli>(now - tp).count();
        tp = now;
        return v;
    };

    ID3D11Texture2D* srcTex = static_cast<ID3D11Texture2D*>(d3d11Texture);
    if (d.cachedSrcTex != srcTex) {
        srcTex->GetDesc(&d.cachedSrcDesc);
        d.cachedSrcTex = srcTex;
    }
    const D3D11_TEXTURE2D_DESC& srcDesc = d.cachedSrcDesc;
    const bool needsMirror =
        srcDesc.Format == DXGI_FORMAT_B8G8R8A8_TYPELESS ||
        srcDesc.Format == DXGI_FORMAT_R8G8B8A8_TYPELESS ||
        srcDesc.Format == DXGI_FORMAT_B8G8R8X8_TYPELESS;
    ID3D11Texture2D* regTex = srcTex;
    int kCropX = cropX;
    int kCropY = cropY;
    if (needsMirror) {
        if (!ensureTypedCopy(d, srcTex, srcDesc, cropW, cropH)) return nullptr;
        ID3D11DeviceContext* ctx = d.typedCopyCtx;
        if (!ctx) {
            d.error = "[TrtDirect] no immediate context";
            return nullptr;
        }
        D3D11_BOX box{};
        box.left = static_cast<UINT>(cropX);
        box.top = static_cast<UINT>(cropY);
        box.front = 0;
        box.right = static_cast<UINT>(cropX + cropW);
        box.bottom = static_cast<UINT>(cropY + cropH);
        box.back = 1;
        ctx->CopySubresourceRegion(d.typedCopy, 0, 0, 0, 0, srcTex, 0, &box);
        ctx->Flush();
        regTex = d.typedCopy;
        kCropX = 0;
        kCropY = 0;
    }
    const double copyMs = lapMs();

    if (!d.resource || d.registeredTex != regTex ||
        d.registeredW != texW || d.registeredH != texH) {
        releaseInterop(d);
        cudaError_t re = cudaGraphicsD3D11RegisterResource(
            &d.resource, regTex, cudaGraphicsRegisterFlagsNone);
        if (re != cudaSuccess || !d.resource) {
            d.resource = nullptr;
            static bool diagLogged = false;
            if (!diagLogged) {
                diagLogged = true;
                logInteropDiag(regTex);
            }
            d.error = "[TrtDirect] cudaGraphicsD3D11RegisterResource failed: " + cudaErrText(re);
            return nullptr;
        }
        d.registeredTex = regTex;
        d.registeredW = texW;
        d.registeredH = texH;
    }

    if (!d.graphDisabled &&
        (!d.graphValid || d.capCropX != kCropX || d.capCropY != kCropY ||
         d.capCropW != cropW || d.capCropH != cropH)) {
        captureGraphForCrop(d, kCropX, kCropY, cropW, cropH);
    }
    const double prepMs = lapMs();

    cudaError_t e = cudaGraphicsMapResources(1, &d.resource, d.stream);
    if (e != cudaSuccess) {
        d.error = "[TrtDirect] cudaGraphicsMapResources failed: " + cudaErrText(e);
        return nullptr;
    }
    const double mapMs = lapMs();

    bool ok = false;
    if (d.graphValid) {
        e = cudaGraphLaunch(d.graphExec, d.stream);
        ok = (e == cudaSuccess);
        if (!ok) d.error = "[TrtDirect] cudaGraphLaunch failed: " + cudaErrText(e);
    } else {
        cudaArray_t arr = nullptr;
        e = cudaGraphicsSubResourceGetMappedArray(&arr, d.resource, 0, 0);
        if (e == cudaSuccess && arr) {
            LetterboxParams params = calculateLetterboxParams(cropW, cropH, d.inW, d.inH);
            ok = cudaLetterboxAndPreprocessWithParamsCrop(
                arr, d.dInput, params, kCropX, kCropY, d.stream);
            if (!ok) d.error = "[TrtDirect] letterbox kernel failed";
        } else {
            d.error = "[TrtDirect] GetMappedArray failed: " + cudaErrText(e);
        }
        if (ok) {
            ok = d.context->enqueueV3(d.stream);
            if (!ok) d.error = "[TrtDirect] enqueueV3 failed";
        }
        if (ok) {
            e = cudaMemcpyAsync(d.hOutput, d.dOutput, d.outElems * sizeof(float),
                                cudaMemcpyDeviceToHost, d.stream);
            ok = (e == cudaSuccess);
            if (!ok) d.error = "[TrtDirect] cudaMemcpyAsync failed: " + cudaErrText(e);
        }
    }
    const double launchMs = lapMs();

    cudaError_t unmapErr = cudaGraphicsUnmapResources(1, &d.resource, d.stream);
    if (ok && unmapErr != cudaSuccess) {
        ok = false;
        d.error = "[TrtDirect] cudaGraphicsUnmapResources failed: " + cudaErrText(unmapErr);
    }
    const double unmapMs = lapMs();
    if (ok) {
        cudaError_t syncErr = cudaStreamSynchronize(d.stream);
        if (syncErr != cudaSuccess) {
            ok = false;
            d.error = "[TrtDirect] cudaStreamSynchronize failed: " + cudaErrText(syncErr);
        }
    }
    if (!ok) return nullptr;
    const double syncMs = lapMs();

    const double totalMs = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
    d.sumCopyMs += copyMs;
    d.sumPrepMs += prepMs;
    d.sumMapMs += mapMs;
    d.sumLaunchMs += launchMs;
    d.sumUnmapMs += unmapMs;
    d.sumSyncMs += syncMs;
    d.sumTotalMs += totalMs;
    ++d.stageCount;
    if (d.stageCount >= 120) {
        const double n = static_cast<double>(d.stageCount);
        obs_log(LOG_INFO,
                "[TrtDirect] stage avg over %.0f frames: copy=%.3f prep=%.3f map=%.3f launch=%.3f unmap=%.3f sync=%.3f total=%.3f ms",
                n, d.sumCopyMs / n, d.sumPrepMs / n, d.sumMapMs / n,
                d.sumLaunchMs / n, d.sumUnmapMs / n, d.sumSyncMs / n,
                d.sumTotalMs / n);
        d.sumCopyMs = d.sumPrepMs = d.sumMapMs = d.sumLaunchMs = 0;
        d.sumUnmapMs = d.sumSyncMs = d.sumTotalMs = 0;
        d.stageCount = 0;
    }

    if (outGpuMs) {
        *outGpuMs = totalMs;
    }
    return d.hOutput;
}

#else // !HAVE_TENSORRT_DIRECT

struct TrtDirect::Impl {};

TrtDirect::TrtDirect() : impl_(nullptr) {}
TrtDirect::~TrtDirect() = default;
bool TrtDirect::init(const std::string&) { return false; }
void TrtDirect::shutdown() {}
bool TrtDirect::ready() const { return false; }
int TrtDirect::inputWidth() const { return 0; }
int TrtDirect::inputHeight() const { return 0; }
int TrtDirect::outputRows() const { return 0; }
int TrtDirect::outputCols() const { return 0; }
const std::string& TrtDirect::lastError() const {
    static const std::string e = "TrtDirect not compiled in (HAVE_TENSORRT_DIRECT undefined)";
    return e;
}
const float* TrtDirect::infer(void*, int, int, int, int, int, int, double*) { return nullptr; }

#endif
