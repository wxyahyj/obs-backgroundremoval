#pragma once

#include "IYoloModel.h"

#include <memory>

// Optional experimental forward backend: fydnn runs converted .fymf graphs
// on its own Vulkan device. The OBS filter and the shared YOLO decoder stay
// unchanged. Bridge DLL is loaded lazily so the default ORT path has no new
// runtime dependency.
class FydnnModel final : public IYoloModel {
public:
    explicit FydnnModel(Version version);
    ~FydnnModel() override;

    FydnnModel(const FydnnModel&) = delete;
    FydnnModel& operator=(const FydnnModel&) = delete;

    void loadModel(const std::string& modelPath, const std::string& useGPU = "cpu",
                   int numThreads = 1, int inputResolution = 640) override;
    std::vector<Detection> inference(const cv::Mat& input) override;
    std::future<std::vector<Detection>> asyncInference(const cv::Mat& input) override;

    void setConfidenceThreshold(float threshold) override;
    void setNMSThreshold(float threshold) override;
    void setTargetClass(int classId) override;
    void setTargetClasses(const std::vector<int>& classIds) override;
    void loadClassNames(const std::string& namesFile) override;
    void setInputResolution(int resolution) override;

    Version getVersion() const override;
    int getInputWidth() const override;
    int getInputHeight() const override;
    int getNumClasses() const override;
    const std::vector<std::string>& getClassNames() const override;

    bool isDmlTextureSupported() const override { return false; }
    std::vector<Detection> inferenceFromTextureDml(
        const DmlPreprocessedFrame& preprocessedFrame,
        int originalWidth, int originalHeight,
        InferenceLatency* outLatency = nullptr) override;

    bool isGpuTextureSupported() const override { return false; }
    std::vector<Detection> inferenceFromTexture(
        void* d3d11Texture,
        int cropX, int cropY, int cropW, int cropH,
        int originalWidth, int originalHeight,
        InferenceLatency* outLatency = nullptr) override;

    DmlPreprocessor* getDmlPreprocessor() const override { return nullptr; }
    std::string getLatencySummary() const override;
    void resetLatencyStats() override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
