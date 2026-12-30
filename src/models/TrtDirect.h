#ifndef TRT_DIRECT_H
#define TRT_DIRECT_H

#include <cstddef>
#include <string>

// Zero-copy GPU texture inference chain:
//   ID3D11Texture2D (BGRA8) -> CUDA/D3D11 interop -> CUDA letterbox kernel
//   -> TensorRT (captured in one CUDA Graph) -> small D2H output copy.
//
// init()/shutdown()/infer() touch the CUDA/D3D11 interop state and must be
// called on the render thread while the OBS graphics context is held.
// init() only loads the serialized engine and allocates device buffers;
// texture registration and graph capture happen lazily in infer().
class TrtDirect {
public:
    struct Impl;

    TrtDirect();
    ~TrtDirect();

    TrtDirect(const TrtDirect&) = delete;
    TrtDirect& operator=(const TrtDirect&) = delete;

    bool init(const std::string& enginePath);
    void shutdown();

    bool ready() const;
    int inputWidth() const;
    int inputHeight() const;
    int outputRows() const;
    int outputCols() const;
    const std::string& lastError() const;

    // Render-thread call. Registers the texture on first use / on change,
    // captures the CUDA graph for the given crop, runs it synchronously and
    // returns the pinned host output ([outputRows][outputCols], layout
    // x1,y1,x2,y2,conf,cls). Returns nullptr on failure.
    const float* infer(void* d3d11Texture, int texW, int texH,
                       int cropX, int cropY, int cropW, int cropH,
                       double* outGpuMs = nullptr);

private:
    Impl* impl_;
};

#endif
