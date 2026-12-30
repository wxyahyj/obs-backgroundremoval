// Standalone GPU texture -> CUDA preprocess -> TensorRT inference benchmark.
// Measures the full zero-copy chain that the OBS plugin is supposed to use:
//   D3D11 render texture (BGRA8) -> CUDA graphics interop -> letterbox kernel
//   -> TensorRT enqueueV3 -> async D2H of the small output -> host sync.
//
// Build: run build_bench.bat (nvcc for CudaPreprocessor.cu + MSVC for this file).

#include <windows.h>
#include <d3d11.h>
#include <dxgi.h>
#include <wrl/client.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_d3d11_interop.h>

#include <NvInfer.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "../../src/models/CudaPreprocessor.cuh"

using Microsoft::WRL::ComPtr;

#define CK(x)                                                                 \
    do {                                                                      \
        cudaError_t _e = (x);                                                 \
        if (_e != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %d (%s) at line %d\n", (int)_e,       \
                    cudaGetErrorString(_e), __LINE__);                        \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

class Logger : public nvinfer1::ILogger {
public:
    void log(Severity sev, const char* msg) noexcept override {
        if (sev <= Severity::kWARNING) fprintf(stderr, "[TRT] %s\n", msg);
    }
};

struct Stats {
    std::vector<double> wall, gpu, prep, trt, copy_ms;
};

static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    size_t i = (size_t)((v.size() - 1) * p);
    return v[i];
}

static void report(const char* name, std::vector<double>& v) {
    printf("  %-18s p50=%6.3f  p95=%6.3f  p99=%6.3f  min=%6.3f  avg=%6.3f ms\n",
           name, pct(v, 0.50), pct(v, 0.95), pct(v, 0.99),
           v.empty() ? 0 : *std::min_element(v.begin(), v.end()),
           v.empty() ? 0 : [&] { double s = 0; for (double x : v) s += x; return s / v.size(); }());
}

static std::vector<char> readFile(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "cannot open engine %s\n", path); exit(1); }
    size_t n = (size_t)f.tellg();
    f.seekg(0);
    std::vector<char> buf(n);
    f.read(buf.data(), (std::streamsize)n);
    return buf;
}

int main(int argc, char** argv) {
    const char* enginePath = argc > 1 ? argv[1] : "tests\\gpu_bench\\1210_320x320_fp16.engine";
    int frames = argc > 2 ? atoi(argv[2]) : 300;
    int texW = argc > 3 ? atoi(argv[3]) : 1920;
    int texH = argc > 4 ? atoi(argv[4]) : 1080;
    int warmup = 80;

    // ---- CUDA device + LUID ----
    int devCount = 0;
    CK(cudaGetDeviceCount(&devCount));
    CK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    unsigned long long luid = 0; unsigned nodeMask = 0;
    {
        CUdevice cuDev = 0;
        char luidBuf[8] = {};
        cuInit(0);
        if (cuDeviceGet(&cuDev, 0) != CUDA_SUCCESS ||
            cuDeviceGetLuid(luidBuf, &nodeMask, cuDev) != CUDA_SUCCESS) {
            fprintf(stderr, "cuDeviceGetLuid failed\n");
            return 1;
        }
        memcpy(&luid, luidBuf, sizeof(luid));
    }
    printf("CUDA device 0: %s  SMs=%d  LUID=%llx\n", prop.name, prop.multiProcessorCount, luid);

    // ---- DXGI adapter matching CUDA device LUID ----
    ComPtr<IDXGIFactory1> factory;
    HRESULT hr = CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void**)factory.GetAddressOf());
    if (FAILED(hr)) { fprintf(stderr, "CreateDXGIFactory1 failed %08lx\n", hr); return 1; }
    ComPtr<IDXGIAdapter1> adapter;
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> a;
        if (factory->EnumAdapters1(i, a.GetAddressOf()) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 d{};
        a->GetDesc1(&d);
        LUID l{};
        memcpy(&l, &d.AdapterLuid, sizeof(l));
        printf("  adapter %u: %ls  VRAM=%llu MB  LUID=%08lx:%08lx%s\n", i, d.Description,
               d.DedicatedVideoMemory / (1024 * 1024), l.HighPart, l.LowPart,
               (l.HighPart == (LONG)(luid >> 32) && l.LowPart == (DWORD)luid) ? "  <-- CUDA device" : "");
        if (l.HighPart == (LONG)(luid >> 32) && l.LowPart == (DWORD)luid) adapter = a;
    }
    if (!adapter) { fprintf(stderr, "no DXGI adapter matches CUDA LUID\n"); return 1; }

    // ---- D3D11 device ----
    D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    D3D_FEATURE_LEVEL got{};
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> ctx;
    hr = D3D11CreateDevice(adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
                           D3D11_CREATE_DEVICE_BGRA_SUPPORT, levels, 2,
                           D3D11_SDK_VERSION, device.GetAddressOf(), &got, ctx.GetAddressOf());
    if (FAILED(hr)) { fprintf(stderr, "D3D11CreateDevice failed %08lx\n", hr); return 1; }
    printf("D3D11 feature level: %x\n", (unsigned)got);

    // ---- BGRA8 texture (what OBS texrender / window capture delivers) ----
    D3D11_TEXTURE2D_DESC td{};
    td.Width = (UINT)texW; td.Height = (UINT)texH;
    td.MipLevels = 1; td.ArraySize = 1;
    td.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    ComPtr<ID3D11Texture2D> tex;
    hr = device->CreateTexture2D(&td, nullptr, tex.GetAddressOf());
    if (FAILED(hr)) { fprintf(stderr, "CreateTexture2D failed %08lx\n", hr); return 1; }

    D3D11_RENDER_TARGET_VIEW_DESC rv{};
    rv.Format = td.Format;
    rv.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D;
    ComPtr<ID3D11RenderTargetView> rtv;
    hr = device->CreateRenderTargetView(tex.Get(), &rv, rtv.GetAddressOf());
    if (FAILED(hr)) { fprintf(stderr, "CreateRTV failed %08lx\n", hr); return 1; }

    // initial content
    FLOAT color[4] = {0.2f, 0.4f, 0.6f, 1.0f};
    ctx->ClearRenderTargetView(rtv.Get(), color);
    ctx->Flush();

    // ---- CUDA stream + D3D11 interop ----
    cudaStream_t stream = nullptr;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraphicsResource_t res = nullptr;
    CK(cudaGraphicsD3D11RegisterResource(&res, tex.Get(), cudaGraphicsRegisterFlagsNone));
    printf("cudaGraphicsD3D11RegisterResource: OK\n");

    // ---- TensorRT engine ----
    Logger logger;
    std::vector<char> blob = readFile(enginePath);
    nvinfer1::IRuntime* runtime = nvinfer1::createInferRuntime(logger);
    if (!runtime) { fprintf(stderr, "createInferRuntime failed\n"); return 1; }
    nvinfer1::ICudaEngine* engine = runtime->deserializeCudaEngine(blob.data(), blob.size());
    if (!engine) { fprintf(stderr, "deserializeCudaEngine failed (%s, %zu bytes)\n", enginePath, blob.size()); return 1; }
    printf("Engine loaded: %s  (%zu bytes)\n", enginePath, blob.size());

    nvinfer1::IExecutionContext* context = engine->createExecutionContext();
    if (!context) { fprintf(stderr, "createExecutionContext failed\n"); return 1; }

    const char* inputName = nullptr;
    const char* outputName = nullptr;
    nvinfer1::Dims inputDims{}, outputDims{};
    for (int i = 0; i < engine->getNbIOTensors(); ++i) {
        const char* name = engine->getIOTensorName(i);
        auto mode = engine->getTensorIOMode(name);
        auto dims = engine->getTensorShape(name);
        printf("  IO[%d] name=%s mode=%s dtype=%d dims=[", i, name,
               mode == nvinfer1::TensorIOMode::kINPUT ? "INPUT" : "OUTPUT",
               (int)engine->getTensorDataType(name));
        for (int d = 0; d < dims.nbDims; ++d) printf("%s%lld", d ? "," : "", (long long)dims.d[d]);
        printf("]\n");
        if (mode == nvinfer1::TensorIOMode::kINPUT && !inputName) { inputName = name; inputDims = dims; }
        if (mode == nvinfer1::TensorIOMode::kOUTPUT && !outputName) { outputName = name; outputDims = dims; }
    }
    if (!inputName || !outputName) { fprintf(stderr, "missing input/output tensor\n"); return 1; }

    int inW = (int)inputDims.d[3], inH = (int)inputDims.d[2];
    size_t inElems = (size_t)inputDims.d[0] * inputDims.d[1] * inputDims.d[2] * inputDims.d[3];
    size_t outElems = 1;
    for (int d = 0; d < outputDims.nbDims; ++d) outElems *= (size_t)(outputDims.d[d] > 0 ? outputDims.d[d] : 1);
    printf("Input %dx%d (%zu floats), Output %zu floats\n", inW, inH, inElems, outElems);

    float* dInput = nullptr; float* dOutput = nullptr; float* hOutput = nullptr;
    CK(cudaMalloc(&dInput, inElems * sizeof(float)));
    CK(cudaMalloc(&dOutput, outElems * sizeof(float)));
    CK(cudaMallocHost((void**)&hOutput, outElems * sizeof(float)));
    CK(cudaMemsetAsync(dInput, 0, inElems * sizeof(float), stream));
    CK(cudaMemsetAsync(dOutput, 0, outElems * sizeof(float), stream));
    CK(cudaStreamSynchronize(stream));

    CK(context->setTensorAddress(inputName, dInput) ? cudaSuccess : cudaErrorUnknown);
    CK(context->setTensorAddress(outputName, dOutput) ? cudaSuccess : cudaErrorUnknown);

    cudaEvent_t evStart, evKernel, evTrt, evEnd;
    CK(cudaEventCreate(&evStart));
    CK(cudaEventCreate(&evKernel));
    CK(cudaEventCreate(&evTrt));
    CK(cudaEventCreate(&evEnd));

    // ---- Capture the whole chain (preprocess kernel + TRT enqueueV3 + D2H) into one CUDA graph ----
    // The mapped CUDA array for a registered D3D11 resource is stable across maps,
    // so the kernel node parameters stay valid for graph replay.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graphExec = nullptr;
    bool useGraph = (argc <= 5) || (atoi(argv[5]) != 0);
    cudaSurfaceObject_t capSurface = 0;
    if (useGraph) {
        CK(cudaGraphicsMapResources(1, &res, stream));
        cudaArray_t capArray = nullptr;
        CK(cudaGraphicsSubResourceGetMappedArray(&capArray, res, 0, 0));
        cudaResourceDesc rd{};
        rd.resType = cudaResourceTypeArray;
        rd.res.array.array = capArray;
        CK(cudaCreateSurfaceObject(&capSurface, &rd));
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        bool ok = cudaLetterboxAndPreprocessWithParamsCropSurface(
            capSurface, dInput, calculateLetterboxParams(texW, texH, inW, inH), 0, 0, stream);
        if (!ok) { fprintf(stderr, "capture preprocess failed\n"); return 1; }
        if (!context->enqueueV3(stream)) { fprintf(stderr, "capture enqueueV3 failed\n"); return 1; }
        CK(cudaMemcpyAsync(hOutput, dOutput, outElems * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamEndCapture(stream, &graph));
        CK(cudaGraphInstantiate(&graphExec, graph, 0));
        CK(cudaGraphUpload(graphExec, stream));
        CK(cudaGraphicsUnmapResources(1, &res, stream));
        CK(cudaStreamSynchronize(stream));
        cudaArray_t curArray = nullptr;
        CK(cudaGraphicsMapResources(1, &res, stream));
        CK(cudaGraphicsSubResourceGetMappedArray(&curArray, res, 0, 0));
        CK(cudaGraphicsUnmapResources(1, &res, stream));
        CK(cudaStreamSynchronize(stream));
        printf("CUDA graph: %s (mapped array stable=%d)\n", graphExec ? "OK" : "FAILED",
               curArray == capArray ? 1 : 0);
        if (curArray != capArray) {
            fprintf(stderr, "mapped array pointer changed; graph replay disabled\n");
            useGraph = false;
        }
    }

    Stats st;
    st.wall.reserve(frames); st.gpu.reserve(frames); st.prep.reserve(frames);
    st.trt.reserve(frames); st.copy_ms.reserve(frames);

    auto oneFrame = [&](bool record) -> double {
        // "Render thread" work: draw something into the texture.
        ctx->ClearRenderTargetView(rtv.Get(), color);
        ctx->Flush();

        using clock = std::chrono::steady_clock;
        auto t0 = clock::now();
        if (record) CK(cudaEventRecord(evStart, stream));

        CK(cudaGraphicsMapResources(1, &res, stream));
        cudaArray_t array = nullptr;
        CK(cudaGraphicsSubResourceGetMappedArray(&array, res, 0, 0));
        double tMap = std::chrono::duration<double, std::milli>(clock::now() - t0).count();

        if (useGraph) {
            CK(cudaGraphLaunch(graphExec, stream));
            CK(cudaGraphicsUnmapResources(1, &res, stream));
            if (record) {
                CK(cudaEventRecord(evKernel, stream));
                CK(cudaEventRecord(evTrt, stream));
                CK(cudaEventRecord(evEnd, stream));
            }
            CK(cudaStreamSynchronize(stream));
        } else {
            bool ok = cudaLetterboxAndPreprocessWithParamsCrop(
                array, dInput, calculateLetterboxParams(texW, texH, inW, inH), 0, 0, stream);
            if (!ok) { fprintf(stderr, "cudaLetterboxAndPreprocess failed\n"); exit(1); }
            CK(cudaGraphicsUnmapResources(1, &res, stream));
            if (record) CK(cudaEventRecord(evKernel, stream));

            if (!context->enqueueV3(stream)) { fprintf(stderr, "enqueueV3 failed\n"); exit(1); }
            if (record) CK(cudaEventRecord(evTrt, stream));

            CK(cudaMemcpyAsync(hOutput, dOutput, outElems * sizeof(float), cudaMemcpyDeviceToHost, stream));
            if (record) CK(cudaEventRecord(evEnd, stream));
            CK(cudaStreamSynchronize(stream));
        }

        double total = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
        if (record) {
            float msGpu = 0, msPrep = 0, msTrt = 0, msCopy = 0;
            CK(cudaEventElapsedTime(&msGpu, evStart, evEnd));
            CK(cudaEventElapsedTime(&msPrep, evStart, evKernel));
            CK(cudaEventElapsedTime(&msTrt, evKernel, evTrt));
            CK(cudaEventElapsedTime(&msCopy, evTrt, evEnd));
            st.gpu.push_back(msGpu);
            st.prep.push_back(msPrep);
            st.trt.push_back(msTrt);
            st.copy_ms.push_back(msCopy);
            st.wall.push_back(total);
            (void)tMap;
        }
        return total;
    };

    printf("Warmup %d frames ...\n", warmup);
    for (int i = 0; i < warmup; ++i) oneFrame(false);
    // Make sure warm perf numbers are not polluted by first-run allocations
    CK(cudaStreamSynchronize(stream));

    printf("Timing %d frames (%dx%d -> %dx%d) ...\n", frames, texW, texH, inW, inH);
    for (int i = 0; i < frames; ++i) oneFrame(true);

    printf("\n=== Full chain latency, tex %dx%d -> model %dx%d ===\n", texW, texH, inW, inH);
    report("wall total", st.wall);
    report("gpu event total", st.gpu);
    report("map+preprocess", st.prep);
    report("tensorrt enqueue", st.trt);
    report("d2h + sync", st.copy_ms);

    printf("\nlast output first detections (x1,y1,x2,y2,conf,cls):\n");
    for (int d = 0; d < (int)(outElems / 6) && d < 5; ++d) {
        const float* o = hOutput + d * 6;
        printf("  [%d] %.3f %.3f %.3f %.3f  conf=%.4f cls=%d\n", d, o[0], o[1], o[2], o[3], o[4], (int)o[5]);
    }

    CK(cudaGraphicsUnregisterResource(res));
    if (graphExec) cudaGraphExecDestroy(graphExec);
    if (graph) cudaGraphDestroy(graph);
    if (capSurface) cudaDestroySurfaceObject(capSurface);
    CK(cudaEventDestroy(evStart));
    CK(cudaEventDestroy(evKernel));
    CK(cudaEventDestroy(evTrt));
    CK(cudaEventDestroy(evEnd));
    delete context;
    delete engine;
    delete runtime;
    CK(cudaFree(dInput));
    CK(cudaFree(dOutput));
    CK(cudaFreeHost(hOutput));
    CK(cudaStreamDestroy(stream));
    return 0;
}
