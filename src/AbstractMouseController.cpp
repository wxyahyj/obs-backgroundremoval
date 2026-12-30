#ifdef _WIN32

#include "AbstractMouseController.hpp"
#include <obs-module.h>
#include <plugin-support.h>
#include <cmath>
#include <algorithm>
#include <thread>
#include <cstdint>
#include <mutex>
#include <atomic>
#include "SpeedGainSchedule.hpp"

AbstractMouseController::AbstractMouseController()
    : cachedScreenWidth(0)
    , cachedScreenHeight(0)
    , isMoving(false)
    , pidPreviousErrorX(0.0f)
    , pidPreviousErrorY(0.0f)
    , filteredDeltaErrorX(0.0f)
    , filteredDeltaErrorY(0.0f)
    , previousErrorX(0.0f)
    , previousErrorY(0.0f)
    , previousTargetX(0.0f)
    , previousTargetY(0.0f)
    , targetVelocityX(0.0f)
    , targetVelocityY(0.0f)
    , currentVelocityX(0.0f)
    , currentVelocityY(0.0f)
    , currentAccelerationX(0.0f)
    , currentAccelerationY(0.0f)
    , previousMoveX(0.0f)
    , previousMoveY(0.0f)
    , integralX(0.0f)
    , integralY(0.0f)
    , integralGainX(0.0f)
    , integralGainY(0.0f)
    , adaptivePGainX(1.0f)
    , adaptivePGainY(1.0f)
    , adaptiveIGainX(1.0f)
    , adaptiveIGainY(1.0f)
    , kf2X(0.0f, 1.0f, 0.0f, 1.0f)
    , kf2Y(0.0f, 1.0f, 0.0f, 1.0f)
    , kalmanOutputX(0.1f, 1.0f, 0.0f, 1.0f)
    , kalmanOutputY(0.1f, 1.0f, 0.0f, 1.0f)
    , kf3X_x(0.0f)
    , kf3X_P(1.0f)
    , kf3Y_x(0.0f)
    , kf3Y_P(1.0f)
    , lastOutputX(0.0f)
    , lastOutputY(0.0f)
    , lockedTrackId(-1)
    , lastRecoilTime(std::chrono::steady_clock::now())
    , isFiring(false)
    , lastTickTime(std::chrono::steady_clock::now())
    , deltaTime(0.016f)
    , hotkeyPressStartTime(std::chrono::steady_clock::now())
    , yUnlockActive(false)
    , lastAutoTriggerTime(std::chrono::steady_clock::now())
    , autoTriggerFireStartTime(std::chrono::steady_clock::now())
    , autoTriggerDelayStartTime(std::chrono::steady_clock::now())
    , autoTriggerHolding(false)
    , autoTriggerWaitingForDelay(false)
    , currentFireDuration(50)
    , randomGenerator(std::random_device{}())
    , currentTargetTrackId(-1)
    , targetLockStartTime(std::chrono::steady_clock::now())
    , currentTargetDistance(0.0f)
    , pendingTargetTrackId(-1)
    , pendingTargetStartTime(std::chrono::steady_clock::now())
    , pendingTargetScore(0.0f)
    , currentTargetScore(0.0f)
    , bezierPhase(0.0f)
    , pidDataCallback_(nullptr)
    , enableNeuralPath_(false)
    , neuralPathInitialized_(false)
    , enableNeuralPathDebug_(false)
    , neuralPathIndex_(0)
    , lastNeuralTargetX_(0.0f)
    , lastNeuralTargetY_(0.0f)
    , externalPidInitialized_(false)
    , avgInferenceTimeMs_(0.0f)
{
    startPos = { 0, 0 };
    targetPos = { 0, 0 };
    cachedScreenWidth = GetSystemMetrics(SM_CXSCREEN);
    cachedScreenHeight = GetSystemMetrics(SM_CYSCREEN);
}

void AbstractMouseController::updateConfig(const MouseControllerConfig& newConfig)
{
    std::lock_guard<std::mutex> lock(mutex);
    bool configChanged = (config.enableMouseControl != newConfig.enableMouseControl ||
                          config.autoTriggerEnabled != newConfig.autoTriggerEnabled ||
                          config.autoTriggerFireDuration != newConfig.autoTriggerFireDuration ||
                          config.autoTriggerInterval != newConfig.autoTriggerInterval);
    
    // 检测外部PID参数变化
    bool externalPidParamsChanged = (
        config.externalKpX != newConfig.externalKpX ||
        config.externalKiX != newConfig.externalKiX ||
        config.externalKdX != newConfig.externalKdX ||
        config.externalKpY != newConfig.externalKpY ||
        config.externalKiY != newConfig.externalKiY ||
        config.externalKdY != newConfig.externalKdY ||
        config.externalPredictX != newConfig.externalPredictX ||
        config.externalPredictY != newConfig.externalPredictY ||
        config.externalRateX != newConfig.externalRateX ||
        config.externalRateY != newConfig.externalRateY ||
        config.externalKiMode != newConfig.externalKiMode ||
        config.externalKpLimit != newConfig.externalKpLimit ||
        config.externalKiLimit != newConfig.externalKiLimit ||
        config.externalKdLimit != newConfig.externalKdLimit ||
        config.externalOutputLimit != newConfig.externalOutputLimit ||
        config.externalKiRate != newConfig.externalKiRate ||
        config.externalKiDeadband != newConfig.externalKiDeadband
    );
    
    config = newConfig;

    // 外部PID参数变化时重置初始化状态
    if (externalPidParamsChanged) {
        externalPidInitialized_ = false;
        externalPidX.reset();
        externalPidY.reset();
        // AiMod PID 复用同一批 external_* 参数, 变化时标记待重建。
        aimodInitialized_ = false;
    }
    // 记录到成员(供 tick 的 AiMod 分支检测参数变化) —— 对齐独立版
    externalPidParamsChanged_ = externalPidParamsChanged;

    // AiMod 参数变化 → 立即重建。
    // 必须在此处重建而不是只依赖 tick: tick() 在 shouldAim==false 时会提前 return,
    // 若只在 tick 里判 aimodInitialized_, 参数改动要等到下次真正瞄准时才生效。
    // (对齐独立版 YoloAim vendor/src/AbstractMouseController.cpp:139-142)
    if (config.algorithmType == AlgorithmType::AiModPID &&
        (externalPidParamsChanged_ || !aimodInitialized_)) {
        rebuildAiModPid();
    }

    // 人形轨迹: 模型路径变化时重新加载(开环输出整形层)。
    // 模型缺失/解析失败时保留默认单峰速度包络(生成器内部已处理)。
    if (config.enableHumanTrajectory && !config.trajectoryModelPath.empty()) {
        static std::string lastModelPath;
        if (!humanTrajModelLoaded_ || lastModelPath != config.trajectoryModelPath) {
            ya::TrajectoryModel m;
            if (ya::load_model(config.trajectoryModelPath, m)) {
                m.points = config.trajectoryPoints > 0 ? config.trajectoryPoints : m.points;
                humanTraj_.set_model(m);
                humanTrajModelLoaded_ = true;
                lastModelPath = config.trajectoryModelPath;
                obs_log(LOG_INFO, "[HumanTraj] 模型已加载: %s (%d 样本, %d 点)",
                        config.trajectoryModelPath.c_str(), m.samples_used, m.points);
            } else {
                humanTrajModelLoaded_ = false;
                obs_log(LOG_WARNING,
                        "[HumanTraj] 模型加载失败: %s (将使用默认单峰速度包络)",
                        config.trajectoryModelPath.c_str());
            }
        }
    }

    config.bezierCurvature = std::clamp(config.bezierCurvature, 0.0f, 1.0f);
    config.bezierRandomness = std::clamp(config.bezierRandomness, 0.0f, 0.5f);
    
    // 更新DerivativePredictor参数
    predictor.setMaxPredictionTime(config.maxPredictionTime);
    
    // 更新神经网络轨迹生成器配置
    enableNeuralPath_ = config.enableNeuralPath;

    // 更新GhostTracker配置（只在config变更时设置一次）
    {
        GhostTracker::Config ghostConfig;
        ghostConfig.enabled = config.enableGhostTracker;
        ghostConfig.curvature = config.ghostCurvature;
        ghostConfig.noiseIntensity = config.ghostNoiseIntensity;
        ghostConfig.verticalSnapRatio = config.ghostVerticalSnapRatio;
        ghostConfig.noiseFreq = config.ghostNoiseFreq;
        ghostTracker.setConfig(ghostConfig);
    }

    // IMM交互多模型滤波器配置同步
    {
        IMMFilter::Config immCfg;
        immCfg.enabled = config.immFilterEnabled;
        immCfg.processNoisePos = config.immProcessNoisePos;
        immCfg.processNoiseVel = config.immProcessNoiseVel;
        immCfg.processNoiseAcc = config.immProcessNoiseAcc;
        immCfg.processNoiseTurn = config.immProcessNoiseTurn;
        immCfg.measurementNoiseX = config.immMeasurementNoiseX;
        immCfg.measurementNoiseY = config.immMeasurementNoiseY;
        immCfg.activeModels = config.immActiveModels;
        immFilter.setConfig(immCfg);
    }

    // 变分贝叶斯鲁棒滤波器配置同步
    {
        VariationalBayesFilter::Config vbCfg;
        vbCfg.enabled = config.useVbFilter;
        vbCfg.processNoisePos = config.vbProcessNoisePos;
        vbCfg.processNoiseVel = config.vbProcessNoiseVel;
        vbCfg.measurementNoiseX = config.vbMeasurementNoiseX;
        vbCfg.measurementNoiseY = config.vbMeasurementNoiseY;
        vbCfg.nu0 = config.vbNu0;
        vbCfg.rho = config.vbRho;
        vbCfg.iterations = config.vbIterations;
        vbCfg.outlierGate = config.vbOutlierGate;
        vbFilter.setConfig(vbCfg);
    }
    enableNeuralPathDebug_ = config.enableNeuralPathDebug;
    initializeNeuralPathIfNeeded();
    
    // Smith预估器配置同步
    {
        SmithPredictor::Config smithCfg;
        smithCfg.enabled = config.smithPredictorEnabled;
        smithCfg.modelGainK = config.smithModelGain;
        smithCfg.modelTimeConstT = config.smithModelTau > 0.0f ? config.smithModelTau : 0.05f;
        // 自动tau：实测推理延迟×2（覆盖渲染+显示+鼠标延迟）+ 最小30ms地板值
        if (config.smithAutoTau) {
            float baseTau = avgInferenceTimeMs_ > 0.0f
                ? avgInferenceTimeMs_ / 1000.0f * 2.0f   // 2倍安全系数
                : 0.060f;                                 // 未推理时默认60ms
            // 执行延迟（鼠标→游戏→画面反馈）加到输出端模型延迟上
            baseTau += config.mouseLatencyMs * 0.001f;
            smithCfg.delayTau = std::max(baseTau, 0.030f); // 最小30ms地板
        } else {
            smithCfg.delayTau = config.smithModelTau;
        }
        // 仅在enabled状态或关键参数变化时记录日志，避免刷屏
        static SmithPredictor::Config lastLoggedCfg = {};
        bool cfgChanged = (smithCfg.enabled != lastLoggedCfg.enabled)
                       || (smithCfg.modelGainK != lastLoggedCfg.modelGainK)
                       || (smithCfg.modelTimeConstT != lastLoggedCfg.modelTimeConstT)
                       || (std::abs(smithCfg.delayTau - lastLoggedCfg.delayTau) > 0.001f);
        if (smithCfg.enabled && cfgChanged) {
            obs_log(LOG_INFO, "[%s] Smith诊断: enabled=%d K=%.2f T=%.4fs tau=%.4fs autoTau=%d avgInferMs=%.2f",
                    getLogPrefix(), smithCfg.enabled, smithCfg.modelGainK, smithCfg.modelTimeConstT,
                    smithCfg.delayTau, config.smithAutoTau, avgInferenceTimeMs_);
            lastLoggedCfg = smithCfg;
        }
        smithPredictor.setConfig(smithCfg);
    }

    // 自适应PID控制器配置同步
    {
        AdaptivePIDController::Config adaptiveCfg;
        adaptiveCfg.kp = config.adaptivePidKp;
        adaptiveCfg.ki = config.adaptivePidKi;
        adaptiveCfg.kd = config.adaptivePidKd;
        adaptiveCfg.deadZone = config.adaptivePidDeadZone;
        adaptiveCfg.integralLimit = config.adaptivePidIntegralLimit;
        adaptiveCfg.integralDeadzone = config.adaptivePidIntegralDeadzone;
        adaptiveCfg.integralGainThreshold = config.adaptivePidIntegralGainThreshold;
        adaptiveCfg.integralGainRate = config.adaptivePidIntegralGainRate;
        adaptiveCfg.outputLimit = config.adaptivePidOutputLimit;
        adaptivePidX_.configure(adaptiveCfg);
        adaptivePidY_.configure(adaptiveCfg);
    }
    
    if (configChanged) {
        obs_log(LOG_INFO, "[%s] Config updated: enableMouseControl=%d, autoTriggerEnabled=%d, fireDuration=%dms, interval=%dms",
                getLogPrefix(), config.enableMouseControl, config.autoTriggerEnabled, 
                config.autoTriggerFireDuration, config.autoTriggerInterval);
    }
}

void AbstractMouseController::initializeNeuralPathIfNeeded()
{
    if (enableNeuralPath_ && !neuralPathInitialized_) {
        obs_log(LOG_INFO, "[%s] Neural path PREDICTOR INITIALIZING: width=%d, height=%d, radius=%d, step=%.1f, points=%d",
                getLogPrefix(),
                config.inferenceFrameWidth > 0 ? config.inferenceFrameWidth : 1920,
                config.inferenceFrameHeight > 0 ? config.inferenceFrameHeight : 1080,
                config.neuralTargetRadius,
                config.neuralMouseStepSize,
                config.neuralPathPoints);
                
        neuralPathPredictor_.init(
            config.inferenceFrameWidth > 0 ? config.inferenceFrameWidth : 1920,
            config.inferenceFrameHeight > 0 ? config.inferenceFrameHeight : 1080,
            config.neuralTargetRadius,
            config.neuralMouseStepSize,
            config.neuralPathPoints
        );
        neuralPathInitialized_ = true;
        obs_log(LOG_INFO, "[%s] Neural path predictor INITIALIZED SUCCESSFULLY", getLogPrefix());
    } else if (enableNeuralPath_ && neuralPathInitialized_) {
        if (enableNeuralPathDebug_) obs_log(LOG_DEBUG, "[%s] Neural path predictor already initialized (skipping)", getLogPrefix());
    } else {
        if (enableNeuralPathDebug_) obs_log(LOG_DEBUG, "[%s] Neural path DISABLED (enableNeuralPath=%d)", getLogPrefix(), enableNeuralPath_ ? 1 : 0);
    }
}

MouseControllerConfig AbstractMouseController::getConfig() const
{
    std::lock_guard<std::mutex> lock(mutex);
    return config;
}

void AbstractMouseController::setDetections(const std::vector<Detection>& detections)
{
    std::lock_guard<std::mutex> lock(mutex);
    currentDetections = detections;
    lastDetectionsUpdate_ = std::chrono::steady_clock::now();
}

void AbstractMouseController::rebuildAiModPid()
{
    // 诊断: 打印实际下发的 AiMod 参数(验证设置界面修改是否真到达控制器)
    // 限幅三项一并打印: 一旦为 0, atan2 压缩会整条失效, 输出量级完全失控。
    obs_log(LOG_INFO,
            "[AiMod] 参数重建 kpX=%.1f kpY=%.1f kiY=%.1f rateY=%.2f predY=%.1f | LIMITS kiMode=%d kpL=%.1f kiL=%.1f kdL=%.1f outL=%.1f kiRate=%.4f deadband=%.2f",
            config.externalKpX, config.externalKpY, config.externalKiY,
            config.externalRateY, config.externalPredictY,
            static_cast<int>(config.externalKiMode), config.externalKpLimit,
            config.externalKiLimit, config.externalKdLimit, config.externalOutputLimit,
            config.externalKiRate, config.externalKiDeadband);

    // AiMod 原版 setName("1458679219") = fixedId, init 守卫才通过
    aimodPidX_.InitializeName("1458679219");
    aimodPidY_.InitializeName("1458679219");

    aimodPidX_.init(config.externalKpX, config.externalKiX, config.externalKdX,
                    config.externalPredictX, config.externalRateX);
    aimodPidY_.init(config.externalKpY, config.externalKiY, config.externalKdY,
                    config.externalPredictY, config.externalRateY);

    aimodPidX_.setBase(static_cast<int>(config.externalKiMode),
                       config.externalKpLimit, config.externalKiLimit,
                       config.externalKdLimit, config.externalOutputLimit,
                       config.externalKiRate, config.externalKiDeadband);
    aimodPidY_.setBase(static_cast<int>(config.externalKiMode),
                       config.externalKpLimit, config.externalKiLimit,
                       config.externalKdLimit, config.externalOutputLimit,
                       config.externalKiRate, config.externalKiDeadband);

    aimodInitialized_ = true;
    externalPidParamsChanged_ = false;  // 已应用, 清标记(对齐独立版)
}

void AbstractMouseController::setDetectionsWithFrameSize(const std::vector<Detection>& detections, int frameWidth, int frameHeight, int cropX, int cropY)
{
    std::lock_guard<std::mutex> lock(mutex);
    currentDetections = detections;
    config.inferenceFrameWidth = frameWidth;
    config.inferenceFrameHeight = frameHeight;
    config.cropOffsetX = cropX;
    config.cropOffsetY = cropY;
    lastDetectionsUpdate_ = std::chrono::steady_clock::now();
}

void AbstractMouseController::setDetectionsWithFrameSize(std::vector<Detection>&& detections, int frameWidth, int frameHeight, int cropX, int cropY)
{
    std::lock_guard<std::mutex> lock(mutex);
    currentDetections = std::move(detections);
    config.inferenceFrameWidth = frameWidth;
    config.inferenceFrameHeight = frameHeight;
    config.cropOffsetX = cropX;
    config.cropOffsetY = cropY;
    lastDetectionsUpdate_ = std::chrono::steady_clock::now();
}

void AbstractMouseController::setInferenceTimeMs(float ms)
{
    std::lock_guard<std::mutex> lock(mutex);
    // 仅在变化超过1ms时记录日志，避免刷屏
    if (std::abs(ms - avgInferenceTimeMs_) > 1.0f) {
        obs_log(LOG_DEBUG, "[%s] Smith诊断: avgInferenceTimeMs 更新 %.2f -> %.2f ms",
                getLogPrefix(), avgInferenceTimeMs_, ms);
    }
    avgInferenceTimeMs_ = ms;
}

void AbstractMouseController::setDetectionCaptureTime(std::chrono::steady_clock::time_point captureTime)
{
    std::lock_guard<std::mutex> lock(mutex);
    lastDetectionCaptureTime_ = captureTime;
    hasDetectionCaptureTime_ = true;
}

void AbstractMouseController::requestDelayCalibrationToggle()
{
    delayCalibToggleRequested_.store(true, std::memory_order_release);
}

bool AbstractMouseController::isDelayCalibrationActive() const
{
    return delayCalibActiveMirror_.load(std::memory_order_acquire);
}

bool AbstractMouseController::takeDelayCalibrationWriteback(double& latencyMs, double& gainX, double& gainY)
{
    std::lock_guard<std::mutex> lock(mutex);
    if (!delayCalibWritebackPending_) {
        return false;
    }
    latencyMs = delayCalibWritebackLatencyMs_;
    gainX = delayCalibWritebackGainX_;
    gainY = delayCalibWritebackGainY_;
    delayCalibWritebackPending_ = false;
    return true;
}

void AbstractMouseController::setDelayCalibrationFrame(const uint8_t* bgr, int width, int height,
                                                       std::chrono::steady_clock::time_point captureTime)
{
    if (!bgr || width <= 0 || height <= 0) {
        return;
    }
    const size_t bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3u;
    std::lock_guard<std::mutex> lock(mutex);
    if (!gimbalServo_.CalibrationEngaged() || captureTime.time_since_epoch().count() == 0) {
        return;
    }
    GimbalServoController::Frame frame;
    frame.captureTime = captureTime;
    frame.width = width;
    frame.height = height;
    frame.bgr.assign(bgr, bgr + bytes);
    if (gimbalFrames_.size() >= kMaxGimbalCalibFrames) {
        gimbalFrames_.pop_front();
        obs_log(LOG_WARNING, "[%s] GmcProbe calibration frame queue full, dropped oldest frame",
                getLogPrefix());
    }
    gimbalFrames_.push_back(std::move(frame));
}

GimbalServoController::Receipt AbstractMouseController::executeServoCounts(int dx, int dy)
{
    (void)dx;
    (void)dy;
    return GimbalServoController::Receipt{};
}

// 默认: 查本机虚拟键状态。MAKCU 等硬件控制器覆写 (双机场景经设备上报).
bool AbstractMouseController::isPhysicalButtonPressed(int vk)
{
    if (vk <= 0) {
        return false;
    }
    return (GetAsyncKeyState(vk) & 0x8000) != 0;
}

void AbstractMouseController::tick()
{
    std::lock_guard<std::mutex> lock(mutex);

    // ==== 云台伺服专项适配：标定与两轴闭环都在本 tick 线程、本互斥锁内完成 ====
    const bool delayAlgo = (config.algorithmType == AlgorithmType::DelayCompensator);
    if (!delayAlgo && gimbalServo_.CalibrationEngaged()) {
        gimbalServo_.AbortCalibration();
        gimbalFrames_.clear();
        delayCalibActiveMirror_.store(false, std::memory_order_release);
    }
    if (delayAlgo) {
        const auto now = std::chrono::steady_clock::now();
        if (delayCalibToggleRequested_.exchange(false, std::memory_order_acq_rel)) {
            const auto outcome = gimbalServo_.ToggleCalibration(now, isDeviceConnected());
            switch (outcome) {
            case GimbalServoController::ToggleOutcome::Scheduled:
                gimbalLoggedNotCalibrated_ = false;
                obs_log(LOG_INFO, "[%s] GmcProbe calibration scheduled in 5s; switch to game now (pulse=40.0 counts, rounds=6)",
                        getLogPrefix());
                break;
            case GimbalServoController::ToggleOutcome::CancelledCountdown:
                gimbalFrames_.clear();
                obs_log(LOG_INFO, "[%s] GmcProbe calibration countdown cancelled", getLogPrefix());
                break;
            case GimbalServoController::ToggleOutcome::Stopped:
                gimbalFrames_.clear();
                obs_log(LOG_INFO, "[%s] GmcProbe calibration stopped by user", getLogPrefix());
                break;
            case GimbalServoController::ToggleOutcome::AbortedNotConnected:
                obs_log(LOG_ERROR, "[%s] GmcProbe calibration aborted: input device not connected",
                        getLogPrefix());
                break;
            }
            delayCalibActiveMirror_.store(gimbalServo_.CalibrationEngaged(), std::memory_order_release);
        }
        if (gimbalServo_.CalibrationEngaged()) {
            const GimbalServoController::Executor exec = [this](int dx, int dy) {
                return executeServoCounts(dx, dy);
            };
            auto step = gimbalServo_.StepCalibration(now, isDeviceConnected(), gimbalFrames_, exec);
            delayCalibActiveMirror_.store(gimbalServo_.CalibrationEngaged(), std::memory_order_release);
            if (step.started) {
                obs_log(LOG_INFO, "[%s] GmcProbe calibration started (pulse=40.0 counts, rounds=6)",
                        getLogPrefix());
            }
            if (step.abortedNotConnected) {
                obs_log(LOG_ERROR, "[%s] GmcProbe calibration aborted: input device not connected",
                        getLogPrefix());
            }
            if (step.pulseRejected) {
                obs_log(LOG_ERROR, "[%s] GmcProbe calibration aborted: pulse not executed by controller (requested %d,%d; executed %d,%d)",
                        getLogPrefix(), step.requestedX, step.requestedY,
                        step.receipt.executedX, step.receipt.executedY);
            }
            if (step.finished) {
                if (step.success) {
                    delayCalibWritebackPending_ = true;
                    delayCalibWritebackLatencyMs_ = step.latencyMs;
                    delayCalibWritebackGainX_ = step.gainX;
                    delayCalibWritebackGainY_ = step.gainY;
                    config.delayLatencyMs = static_cast<float>(step.latencyMs);
                    config.delayPixelsPerCountX = static_cast<float>(step.gainX);
                    config.delayPixelsPerCountY = static_cast<float>(step.gainY);
                    obs_log(LOG_INFO, "[%s] GmcProbe calibration done: latency=%.3fms gainX=%.4f gainY=%.4f (Configure applied)",
                            getLogPrefix(), step.latencyMs, step.gainX, step.gainY);
                } else {
                    obs_log(LOG_WARNING, "[%s] GmcProbe calibration failed, Fail=%d (%s)",
                            getLogPrefix(), static_cast<int>(step.fail),
                            GimbalServoFailText(step.fail));
                }
                gimbalServo_.MarkTargetLost();
                gimbalFrames_.clear();
                gimbalLoggedNotCalibrated_ = false;
                delayCalibActiveMirror_.store(false, std::memory_order_release);
            }
            if (step.engaged) {
                return;
            }
        } else {
            delayCalibActiveMirror_.store(false, std::memory_order_release);
            gimbalFrames_.clear();
        }
    }

    if (!config.enableMouseControl) {
        // 指南：目标丢失/退出闭环时 SetEvidenceGate(false) + ResetFeedforward()
        gimbalServo_.MarkTargetLost();
        if (autoTriggerHolding) {
            performClickUp();
            autoTriggerHolding = false;
        }
        autoTriggerWaitingForDelay = false;
        isMoving = false;
        return;
    }

    bool hotkeyPressed = isPhysicalButtonPressed(config.hotkeyVirtualKey);
    bool shouldAim = config.continuousAimEnabled || hotkeyPressed;

    // ========================================
    // DEBUG_LOG: 热键/AIM入口状态 (每30帧一次避免刷屏)
    // ========================================
    static auto s_lastHotkeyLogTime = std::chrono::steady_clock::time_point{};
    const auto nowHotkey = std::chrono::steady_clock::now();
    if (nowHotkey - s_lastHotkeyLogTime >= std::chrono::milliseconds(1000)) {
        s_lastHotkeyLogTime = nowHotkey;
        obs_log(LOG_INFO, "[%s] AIM_ENTRY: hotkey=%d(0x%02X) pressed=%d continuous=%d shouldAim=%d isMoving=%d locked=%d dets=%zu infW=%d infH=%d fov=%d",
                getLogPrefix(),
                config.hotkeyVirtualKey, config.hotkeyVirtualKey & 0xFF,
                hotkeyPressed ? 1 : 0,
                config.continuousAimEnabled ? 1 : 0,
                shouldAim ? 1 : 0,
                isMoving ? 1 : 0,
                lockedTrackId,
                currentDetections.size(),
                config.inferenceFrameWidth, config.inferenceFrameHeight,
                config.fovRadiusPixels);
    }

    if (!shouldAim) {
        if (isMoving) {
            obs_log(LOG_INFO, "[%s] AIM_EXIT: shouldAim=false isMoving=true → resetPid+Motion", getLogPrefix());
            isMoving = false;
            resetPidState();
            resetMotionState();
        } else {
            // 即使isMoving为false（目标丢失导致），热键松开时也要重置所有状态
            integralX = 0.0f;
            integralY = 0.0f;
            // 保持与 resetPidState 一致：integralGain 给 0.5 避免下一次按热键冷启动归零
            integralGainX = 0.5f;
            integralGainY = 0.5f;
            lockedTrackId = -1;  // 重置目标锁定
            lockMissCount_ = 0;
        }
        yUnlockActive = false;
        releaseAutoTrigger();
        if (config.algorithmType == AlgorithmType::DelayCompensator) {
            gimbalServo_.MarkTargetLost();
        }
        return;
    }

    if (!config.continuousAimEnabled) {
        if (!wasHotkeyPressed_ && hotkeyPressed) {
            hotkeyPressStartTime = std::chrono::steady_clock::now();
            yUnlockActive = false;
        }
        wasHotkeyPressed_ = hotkeyPressed;

        if (config.yUnlockEnabled) {
            auto now = std::chrono::steady_clock::now();
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - hotkeyPressStartTime).count();
            if (elapsed >= config.yUnlockDelayMs) {
                yUnlockActive = true;
            }
        } else {
            yUnlockActive = false;
        }
    } else {
        yUnlockActive = false;
    }

    auto now = std::chrono::steady_clock::now();
    // High-resolution dt in seconds (do NOT truncate to whole milliseconds)
    deltaTime = std::chrono::duration<float>(now - lastTickTime).count();
    deltaTime = std::max(0.001f, std::min(deltaTime, 0.05f));
    lastTickTime = now;

    Detection* target = selectTarget();
    if (!target) {
        // DEBUG_LOG: target=nullptr 情况
        static auto s_lastNullTargetLogTime = std::chrono::steady_clock::time_point{};
        if (now - s_lastNullTargetLogTime >= std::chrono::milliseconds(1000)) {
            s_lastNullTargetLogTime = now;
            obs_log(LOG_INFO, "[%s] TARGET_NULL: locked=%d missCnt=%d/%d dets=%zu isMoving=%d → %s",
                    getLogPrefix(),
                    lockedTrackId, lockMissCount_, kMaxLockMissFrames,
                    currentDetections.size(), isMoving ? 1 : 0,
                    (isMoving && lockMissCount_ >= kMaxLockMissFrames) ? "RESET(真丢)" : "冻结(宽限内)");
        }
        if (isMoving) {
            if (lockMissCount_ >= kMaxLockMissFrames) {
                // 真丢（超宽限）：清空预测/滤波/Smith，避免旧目标状态污染新目标
                // 积分仍由 resetPidState 在热键松开时彻底清零
                isMoving = false;
                predictor.reset();
                immFilter.reset();
                vbFilter.reset();
                oneEuroX_.reset();
                oneEuroY_.reset();
                oneEuroLockedTrackId_ = -1;
                smithPredictor.reset();
                adaptivePidX_.reset();
                adaptivePidY_.reset();
                resetMotionState();
            }
            // 宽限内（missCnt<8）：不 reset，滤波器状态自然冻结（本帧不 predict/update），
            // 目标回来(同ID)从旧速度/位置续跟。但冻结期速度估计仍指向旧方向，
            // 恢复后前几帧压低预测权重，防止旧速度持续注入推偏
            freezeRecoverFrames_ = kMaxLockMissFrames;
        }
        // 目标丢失时重置自动扳机
        if (autoTriggerHolding) {
            auto fireElapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - autoTriggerFireStartTime).count();
            if (fireElapsed >= currentFireDuration) {
                releaseAutoTrigger();
                lastAutoTriggerTime = now;
            }
        }
        if (config.algorithmType == AlgorithmType::DelayCompensator) {
            gimbalServo_.MarkTargetLost();
        }
        return;
    }
    
    // 日志：目标选择
    targetFrameCount_++;
    if (targetFrameCount_ % 60 == 1 && enableNeuralPathDebug_) {
        obs_log(LOG_INFO, "[%s] TARGET SELECTED: classId=%d, conf=%.2f, center=(%.3f,%.3f), wh=(%.3f,%.3f)",
                getLogPrefix(), target->classId, target->confidence,
                target->centerX, target->centerY, target->width, target->height);
    }
    
    // 诊断：检测框稳定性追踪
    float centerDeltaX = std::abs(target->centerX - lastCenterX_);
    float centerDeltaY = std::abs(target->centerY - lastCenterY_);
    float maxDeltaThisFrame = std::max(centerDeltaX, centerDeltaY);
    if (maxDeltaThisFrame > maxCenterDelta_) maxCenterDelta_ = maxDeltaThisFrame;
    lastCenterX_ = target->centerX;
    lastCenterY_ = target->centerY;

    if (targetFrameCount_ % 120 == 1 && enableNeuralPathDebug_) {
        obs_log(LOG_INFO, "[%s] DETECTION STABILITY: centerDelta=(%.4f,%.4f) maxDelta=%.4f (120帧内)",
                getLogPrefix(), centerDeltaX, centerDeltaY, maxCenterDelta_);
        maxCenterDelta_ = 0;
    }

    float fovCenterX = config.inferenceFrameWidth / 2.0f;
    float fovCenterY = config.inferenceFrameHeight / 2.0f;
    
    // 准星位置优先：如果有准星检测结果，用准星位置作为瞄准起点
    if (aimOriginX_ >= 0.0f && aimOriginY_ >= 0.0f) {
        fovCenterX = aimOriginX_;
        fovCenterY = aimOriginY_;
    }
    
    if (targetFrameCount_ % 60 == 1 && enableNeuralPathDebug_) {
        obs_log(LOG_INFO, "[%s] NEURAL PATH STATUS: enabled=%d, initialized=%d, hasDetections=%zu",
                getLogPrefix(), enableNeuralPath_ ? 1 : 0, neuralPathInitialized_ ? 1 : 0,
                currentDetections.size());
    }

    float targetPixelX = target->centerX * config.inferenceFrameWidth;
    float yOffsetPixels = config.targetYOffset * 0.01f * target->height * config.inferenceFrameHeight;
    float targetPixelY = target->centerY * config.inferenceFrameHeight - yOffsetPixels;
    float targetPixelW = target->width * config.inferenceFrameWidth;
    float targetPixelH = target->height * config.inferenceFrameHeight;
    
    // 神经网络轨迹生成
    if (enableNeuralPath_) {
        neuralLogCount_++;
        if (neuralLogCount_ % 60 == 1 && enableNeuralPathDebug_) {
            obs_log(LOG_INFO, "[%s] NEURAL PATH ACTIVE: using neural trajectory (enabled=%d, initialized=%d)",
                    getLogPrefix(), enableNeuralPath_ ? 1 : 0, neuralPathInitialized_ ? 1 : 0);
        }
        
        // 计算目标相对位置
        double relativeTargetX = targetPixelX - fovCenterX;
        double relativeTargetY = targetPixelY - fovCenterY;
        
        frameCount_++;
        if (frameCount_ % 30 == 1 && enableNeuralPathDebug_) {
            obs_log(LOG_INFO, "[%s] NeuralPath FRAME=%d: target=(%.1f,%.1f) fovCenter=(%.1f,%.1f) relative=(%.1f,%.1f) initialized=%d",
                    getLogPrefix(), frameCount_, targetPixelX, targetPixelY, fovCenterX, fovCenterY,
                    relativeTargetX, relativeTargetY, neuralPathInitialized_ ? 1 : 0);
        }
        
        // 检查目标是否变化（阈值判断）
        float targetChangeThreshold = 15.0f; // 目标变化阈值（像素）
        bool targetChanged = std::abs(targetPixelX - lastNeuralTargetX_) > targetChangeThreshold ||
                            std::abs(targetPixelY - lastNeuralTargetY_) > targetChangeThreshold;
        
        // 检查是否已到达目标（相对位置接近0）
        float reachThreshold = static_cast<float>(config.neuralTargetRadius); // 使用配置的目标半径
        bool targetReached = std::abs(relativeTargetX) < reachThreshold &&
                            std::abs(relativeTargetY) < reachThreshold;
        
        // 只有目标变化或轨迹执行完毕且未到达目标时，才重新生成轨迹
        if (targetChanged || (neuralPathIndex_ >= neuralPathPoints_.size() && !targetReached)) {
            if (enableNeuralPathDebug_) obs_log(LOG_INFO, "[%s] NeuralPath REGENERATING: targetChanged=%d, targetReached=%d, index=%zu, size=%zu, lastTarget=(%.1f,%.1f)",
                    getLogPrefix(), targetChanged ? 1 : 0, targetReached ? 1 : 0, neuralPathIndex_, neuralPathPoints_.size(),
                    lastNeuralTargetX_, lastNeuralTargetY_);
                    
            neuralPathPoints_ = neuralPathPredictor_.moveTo(relativeTargetX, relativeTargetY);
            neuralPathIndex_ = 0;
            lastNeuralTargetX_ = targetPixelX;
            lastNeuralTargetY_ = targetPixelY;
            
            if (enableNeuralPathDebug_) obs_log(LOG_INFO, "[%s] NeuralPath GENERATED %zu points", getLogPrefix(), neuralPathPoints_.size());
            if (enableNeuralPathDebug_ && !neuralPathPoints_.empty()) {
                obs_log(LOG_INFO, "[%s] NeuralPath FIRST POINT: (%.1f,%.1f)", getLogPrefix(),
                        neuralPathPoints_[0].first, neuralPathPoints_[0].second);
            }
        }
        
        // 执行轨迹移动 - 每帧可消费多个路径点加速到达
        if (!neuralPathPoints_.empty() && neuralPathIndex_ < neuralPathPoints_.size()) {
            int dx = 0, dy = 0;
            int consumeCount = std::min(config.neuralConsumePerFrame,
                static_cast<int>(neuralPathPoints_.size() - neuralPathIndex_));
            for (int i = 0; i < consumeCount; i++) {
                dx += static_cast<int>(std::round(neuralPathPoints_[neuralPathIndex_].first));
                dy += static_cast<int>(std::round(neuralPathPoints_[neuralPathIndex_].second));
                neuralPathIndex_++;
            }

            moveFrameCount_++;
            if (moveFrameCount_ % 10 == 1 && enableNeuralPathDebug_) {
                obs_log(LOG_INFO, "[%s] NeuralPath MOVE: consumed=%d, dx=%d, dy=%d, remaining=%zu",
                        getLogPrefix(), consumeCount, dx, dy,
                        neuralPathPoints_.size() - neuralPathIndex_);
            }
            
            if (pidDataCallback_) {
                PidDebugData data;
                data.errorX = static_cast<float>(relativeTargetX);
                data.errorY = static_cast<float>(relativeTargetY);
                data.outputX = static_cast<float>(dx);
                data.outputY = static_cast<float>(dy);
                data.targetX = targetPixelX;
                data.targetY = targetPixelY;
                data.algorithmType = 5; // NeuralPath
                pidDataCallback_(data);
            }
            
            moveMouse(dx, dy);
            return;
        }
    }

    if (deltaTime > 0.001f) {
        targetVelocityX = (targetPixelX - previousTargetX) / deltaTime;
        targetVelocityY = (targetPixelY - previousTargetY) / deltaTime;
    }
    previousTargetX = targetPixelX;
    previousTargetY = targetPixelY;


    float errorX = targetPixelX - fovCenterX + config.screenOffsetX;
    float errorY = targetPixelY - fovCenterY + config.screenOffsetY;

    // ============ 云台视觉伺服 (DelayCompensator) —— 专项严格适配层 ============
    // 两轴闭环全部委托给 GimbalServoController；本处只准备误差/偏置/时间戳并记录日志。
    if (config.algorithmType == AlgorithmType::DelayCompensator) {
        if (lastAppliedAlgorithm_ != AlgorithmType::DelayCompensator) {
            gimbalServo_.MarkTargetLost();
            gimbalLoggedNotCalibrated_ = false;
            lastAppliedAlgorithm_ = AlgorithmType::DelayCompensator;
        }

        isMoving = true;
        if (!gimbalServo_.IsCalibrated()) {
            if (!gimbalLoggedNotCalibrated_) {
                gimbalLoggedNotCalibrated_ = true;
                obs_log(LOG_WARNING, "[%s] DelayServo: not calibrated; closed loop disabled (run GmcProbe calibration first)",
                        getLogPrefix());
            }
            return;
        }

        GimbalServoController::TrackingInput in;
        in.validCaptureTime = hasDetectionCaptureTime_ &&
                              lastDetectionCaptureTime_.time_since_epoch().count() != 0;
        in.captureTime = lastDetectionCaptureTime_;
        in.now = now;
        in.trackId = lockedTrackId;
        // 误差 = 目标像素 − 视场中心（不含期望偏置）；Y 目标像素已含 targetYOffset 调整
        in.errorX = static_cast<double>(targetPixelX - fovCenterX);
        in.errorY = static_cast<double>(targetPixelY - fovCenterY);
        // 期望偏置为常量，只有用户改配置才阶跃；不再把随框高变化的 yOffsetPixels 塞进 aimOffset
        in.aimOffsetX = static_cast<double>(config.screenOffsetX);
        in.aimOffsetY = static_cast<double>(config.screenOffsetY);
        in.maxPixelMove = static_cast<double>(config.maxPixelMove);
        in.frameWidth = config.inferenceFrameWidth;
        in.frameHeight = config.inferenceFrameHeight;
        in.tuning.responseAlpha = static_cast<double>(std::clamp(config.delayResponseAlpha, 0.01f, 10.0f));
        in.tuning.compensationStrength = static_cast<double>(std::max(0.0f, config.delayCompensationStrength));
        in.tuning.softStartRate = static_cast<double>(std::clamp(config.delaySoftStartRate, 0.01f, 10.0f));

        const GimbalServoController::Executor exec = [this](int dx, int dy) {
            return executeServoCounts(dx, dy);
        };
        const auto result = gimbalServo_.Tick(in, exec);

        if (result.status == GimbalServoController::Status::InvalidCaptureTime) {
            static auto s_lastNoCaptureLogTime = std::chrono::steady_clock::time_point{};
            if (now - s_lastNoCaptureLogTime >= std::chrono::milliseconds(1000)) {
                s_lastNoCaptureLogTime = now;
                obs_log(LOG_WARNING, "[%s] DelayServo: frame without capture/exposure timestamp rejected (no Update, no drive)",
                        getLogPrefix());
            }
            return;
        }
        if (result.status == GimbalServoController::Status::NonFinite) {
            static auto s_lastNonFiniteLogTime = std::chrono::steady_clock::time_point{};
            if (now - s_lastNonFiniteLogTime >= std::chrono::milliseconds(1000)) {
                s_lastNonFiniteLogTime = now;
                obs_log(LOG_WARNING, "[%s] DelayServo: non-finite controller output, no drive",
                        getLogPrefix());
            }
            return;
        }
        if (result.status != GimbalServoController::Status::Ok) {
            return; // DuplicateCapture：同一采集帧只 Update 一次
        }

        const int execX = result.receipt.executedX;
        const int execY = result.receipt.executedY;
        const double latMs = gimbalServo_.CalibrationLatencyMs();
        const double ppcX = gimbalServo_.CalibrationPpcX();
        const double ppcY = gimbalServo_.CalibrationPpcY();

        static auto s_lastDelayServoLogTime = std::chrono::steady_clock::time_point{};
        if (now - s_lastDelayServoLogTime >= std::chrono::milliseconds(1000)) {
            s_lastDelayServoLogTime = now;
            obs_log(LOG_INFO,
                    "[%s] DelayServo: err=(%.1f,%.1f) off=(%.1f,%.1f) cmd=(%.2f,%.2f) req=(%d,%d) exec=(%d,%d) gate=%d stable=%d disturbed=%d ppc=(%.4f,%.4f) lat=%.3fms "
                    "filtErr=(%.2f,%.2f) axisLat=(%.2f,%.2f) lead=(%.2f,%.2f) delagLead=(%.2f,%.2f) latLag=(%.2f,%.2f)",
                    getLogPrefix(), in.errorX, in.errorY, in.aimOffsetX, in.aimOffsetY, result.cmdX, result.cmdY,
                    result.requestedX, result.requestedY, execX, execY,
                    result.evidenceGate ? 1 : 0, result.stableFrames, result.externallyDisturbed ? 1 : 0,
                    ppcX, ppcY, latMs,
                    result.filteredErrorX, result.filteredErrorY,
                    result.axisLatencyXMs, result.axisLatencyYMs,
                    result.predictionLeadX, result.predictionLeadY,
                    result.deLaggedLeadX, result.deLaggedLeadY,
                    result.latencyLagX, result.latencyLagY);
        }

        if (pidDataCallback_) {
            PidDebugData data;
            data.errorX = errorX;
            data.errorY = errorY;
            data.outputX = static_cast<float>(execX);
            data.outputY = static_cast<float>(execY);
            data.targetX = targetPixelX;
            data.targetY = targetPixelY;
            data.algorithmType = 2; // DelayCompensator
            data.timestamp = std::chrono::steady_clock::now();
            pidDataCallback_(data);
        }
        return;
    }

    // OneEuro：自适应截止，静止压抖、快移少滞后（Casiez 2012）
    if (config.useOneEuroFilter) {
        if (lockedTrackId != oneEuroLockedTrackId_) {
            oneEuroX_.reset();
            oneEuroY_.reset();
            oneEuroLockedTrackId_ = lockedTrackId;
        }
        oneEuroX_.setMinCutoff(config.oneEuroMinCutoff);
        oneEuroX_.setBeta(config.oneEuroBeta);
        oneEuroX_.setDCutoff(config.oneEuroDCutoff);
        oneEuroY_.setMinCutoff(config.oneEuroMinCutoff);
        oneEuroY_.setBeta(config.oneEuroBeta);
        oneEuroY_.setDCutoff(config.oneEuroDCutoff);
        float dtEuro = (deltaTime > 1e-4f) ? deltaTime : (1.0f / 60.0f);
        errorX = oneEuroX_.filter(errorX, dtEuro);
        errorY = oneEuroY_.filter(errorY, dtEuro);
    }

    float distanceSquared = errorX * errorX + errorY * errorY;
    float deadZoneSquared = config.deadZonePixels * config.deadZonePixels;
    
    deadZoneFrameCount_++;
    if (deadZoneFrameCount_ % 60 == 1 && enableNeuralPathDebug_) {
        float distance = std::sqrt(distanceSquared);
        obs_log(LOG_INFO, "[%s] DEADZONE CHECK: error=(%.1f,%.1f) distance=%.1f deadZone=%.1f inDeadZone=%d",
                getLogPrefix(), errorX, errorY, distance, config.deadZonePixels,
                distanceSquared < deadZoneSquared ? 1 : 0);
    }
    
    if (distanceSquared < deadZoneSquared) {
        // DEBUG_LOG: 进入死区（目标在死区内）- 这可能是你"动一次就不移动"的根因
        static int s_deadzoneLog = 0;
        if (s_deadzoneLog++ % 30 == 0) {
            obs_log(LOG_INFO, "[%s] DEADZONE_ENTER: dist=%.3f dz=%.3f err=(%.3f,%.3f) isMoving=%d → resetPid/Motion + RETURN",
                    getLogPrefix(),
                    std::sqrt(distanceSquared), config.deadZonePixels,
                    errorX, errorY, isMoving ? 1 : 0);
        }
        if (isMoving) {
            isMoving = false;
            resetPidState();
            resetMotionState();
        }
        if (autoTriggerHolding) {
            auto fireElapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - autoTriggerFireStartTime).count();
            if (fireElapsed >= currentFireDuration) {
                releaseAutoTrigger();
                lastAutoTriggerTime = now;
            }
        }
        // 死区内仍执行压枪补偿(后座独立于瞄准误差;目标居中时同样需要压枪)
        if (config.autoRecoilControlEnabled && checkFiring()) {
            float recoilPerSecond = config.recoilStrength /
                                    (static_cast<float>(config.recoilSpeed) / 1000.0f);
            float dy = recoilPerSecond * deltaTime;
            moveMouse(0, static_cast<int>(dy));
        }
        // 死区内也执行扳机(目标对准准心时开枪,不应被死区跳过)
        if (config.autoTriggerEnabled) {
            const float dist = std::sqrt(distanceSquared);
            if (autoTriggerHolding) {
                auto fireElapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - autoTriggerFireStartTime).count();
                if (fireElapsed >= currentFireDuration) {
                    releaseAutoTrigger();
                    lastAutoTriggerTime = now;
                }
                if (dist > config.autoTriggerRadius * 2.0f) {
                    releaseAutoTrigger();
                    lastAutoTriggerTime = now;
                }
            } else if (dist < config.autoTriggerRadius) {
                auto cooldownElapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - lastAutoTriggerTime).count();
                if (cooldownElapsed >= config.autoTriggerInterval) {
                    if (!autoTriggerWaitingForDelay) {
                        autoTriggerWaitingForDelay = true;
                        autoTriggerDelayStartTime = now;
                    }
                    auto delayElapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - autoTriggerDelayStartTime).count();
                    int totalDelay = config.autoTriggerFireDelay + getRandomDelay();
                    if (delayElapsed >= totalDelay) {
                        performAutoClick();
                    }
                }
            } else {
                autoTriggerWaitingForDelay = false;
            }
        }
        return;
    }

    float distance = std::sqrt(distanceSquared);

    if (config.autoTriggerEnabled) {
        if (autoTriggerHolding) {
            auto fireElapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - autoTriggerFireStartTime).count();
            if (fireElapsed >= currentFireDuration) {
                releaseAutoTrigger();
                lastAutoTriggerTime = now;
            }
            // 目标丢失时释放按键（目标离开触发半径的2倍范围）
            if (distance > config.autoTriggerRadius * 2.0f) {
                releaseAutoTrigger();
                lastAutoTriggerTime = now;
            }
        } else {
            if (distance < config.autoTriggerRadius) {
                // 先检查冷却时间，避免无效等待
                auto cooldownElapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - lastAutoTriggerTime).count();
                if (cooldownElapsed >= config.autoTriggerInterval) {
                    if (!autoTriggerWaitingForDelay) {
                        autoTriggerWaitingForDelay = true;
                        autoTriggerDelayStartTime = now;
                    }
                    
                    auto delayElapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - autoTriggerDelayStartTime).count();
                    int totalDelay = config.autoTriggerFireDelay + getRandomDelay();
                    
                    if (delayElapsed >= totalDelay) {
                        performAutoClick();
                    }
                }
            } else {
                autoTriggerWaitingForDelay = false;
            }
        }
    }

    isMoving = true;

    float moveX = 0.0f, moveY = 0.0f;

    // DEBUG_LOG: 算法分发起点
    static auto s_lastAlgoDispatchLogTime = std::chrono::steady_clock::time_point{};
    if (now - s_lastAlgoDispatchLogTime >= std::chrono::milliseconds(1000)) {
        s_lastAlgoDispatchLogTime = now;
        const char* algoName = "UNKNOWN";
        switch (config.algorithmType) {
            case AlgorithmType::AdvancedPID:  algoName = "AdvancedPID"; break;
            case AlgorithmType::AiModPID:     algoName = "AiModPID"; break;
        }
        obs_log(LOG_INFO, "[%s] ALGO_DISPATCH: algo=%d(%s) err=(%.2f,%.2f) dist=%.2f fov=%d maxMove=%.2f deadZone=%.2f dt=%.4fs lastApplied=%d",
                getLogPrefix(),
                (int)config.algorithmType, algoName,
                errorX, errorY, distance, config.fovRadiusPixels,
                config.maxPixelMove, config.deadZonePixels, deltaTime,
                (int)lastAppliedAlgorithm_);
    }

    switch (config.algorithmType) {

        case AlgorithmType::AdvancedPID: {
            // 高级PID（动态P增益+自适应D+卡尔曼滤波输出级联
            if (lastAppliedAlgorithm_ != AlgorithmType::AdvancedPID) {
                obs_log(LOG_INFO, "[%s] ALGO_SWITCH: → AdvancedPID resetPidState", getLogPrefix());
                resetPidState();
                lastAppliedAlgorithm_ = AlgorithmType::AdvancedPID;
            }

            // 共用前置滤波链: Smith 延迟补偿 + IMM/VB/导数 预测补偿
            // (与自适应PID 共用; 预测后的误差参与P/I/D 全链)
            float advErrorX = errorX, advErrorY = errorY;
            float aSmithDx = 0.0f, aSmithDy = 0.0f;
            float aPredAddX = 0.0f, aPredAddY = 0.0f;
            float aPredVelX = 0.0f, aPredVelY = 0.0f;
            float aPredGated = 0.0f;
            bool aSmithOn = false;
            applyPredictorChain(errorX, errorY, advErrorX, advErrorY,
                                aSmithDx, aSmithDy, aPredAddX, aPredAddY,
                                aPredVelX, aPredVelY, aPredGated, aSmithOn);


            float pX = calculateDynamicP(distance) * getCurrentPGain();
            float pY = pX;
            float adaptiveFactorX = 0.0f, adaptiveFactorY = 0.0f;

            float deltaErrorX = advErrorX - pidPreviousErrorX;
            float deltaErrorY = advErrorY - pidPreviousErrorY;
            float dX = calculateAdaptiveD(distance, deltaErrorX, advErrorX, adaptiveFactorX);
            float dY = calculateAdaptiveD(distance, deltaErrorY, advErrorY, adaptiveFactorY);
            filteredDeltaErrorX = 0.7f * filteredDeltaErrorX + 0.3f * deltaErrorX;
            filteredDeltaErrorY = 0.7f * filteredDeltaErrorY + 0.3f * deltaErrorY;

            // 积分项带自适应死区
            const float iDeadZone = 1.0f;
            if (std::abs(advErrorX) > iDeadZone) {
                integralGainX = std::clamp(integralGainX + 0.01f, 0.0f, 1.0f);
            } else {
                integralGainX = std::clamp(integralGainX - 0.02f, 0.0f, 1.0f);
            }
            if (std::abs(advErrorY) > iDeadZone) {
                integralGainY = std::clamp(integralGainY + 0.01f, 0.0f, 1.0f);
            } else {
                integralGainY = std::clamp(integralGainY - 0.02f, 0.0f, 1.0f);
            }
            integralX = std::clamp(integralX + advErrorX * deltaTime, -config.integralLimit, config.integralLimit);
            integralY = std::clamp(integralY + advErrorY * deltaTime, -config.integralLimit, config.integralLimit);
            float iX = config.pidI * integralGainX * integralX;
            float iY = config.pidI * integralGainY * integralY;

            float rawOutX = pX * advErrorX + iX + dX;
            float rawOutY = pY * advErrorY + iY + dY;

            // 两级卡尔曼输出滤波
            float filteredX = kalmanOutputX.update(rawOutX);
            float filteredY = kalmanOutputY.update(rawOutY);

            moveX = filteredX;
            moveY = filteredY;

            // DEBUG_LOG: AdvancedPID 内部输出值（每20帧）
            static auto s_lastAdvLogTime = std::chrono::steady_clock::time_point{};
            if (now - s_lastAdvLogTime >= std::chrono::milliseconds(1000)) {
                s_lastAdvLogTime = now;
                obs_log(LOG_INFO, "[%s] AdvancedPID: GAIN pMin=%.3f pMax=%.3f pSlope=%.2f kd=%.3f ki=%.3f | OUT err=(%.3f,%.3f) P=(%.3f,%.3f) I=(%.3f,%.3f)(gain=%.3f/%.3f) D=(%.3f,%.3f) raw=(%.3f,%.3f) kf=(%.3f,%.3f) move=(%.1f,%.1f)",
                        getLogPrefix(),
                        config.pidPMin, config.pidPMax, config.pidPSlope, config.pidD, config.pidI,
                        advErrorX, advErrorY,
                        pX * advErrorX, pY * advErrorY,
                        iX, iY, integralGainX, integralGainY,
                        dX, dY, rawOutX, rawOutY, filteredX, filteredY, moveX, moveY);
            }

            pidPreviousErrorX = advErrorX;
            pidPreviousErrorY = advErrorY;
            lastOutputX = moveX;
            lastOutputY = moveY;

            if (pidDataCallback_) {
                PidDebugData data;
                data.errorX = advErrorX;
                data.errorY = advErrorY;
                data.outputX = moveX;
                data.outputY = moveY;
                data.targetX = targetPixelX;
                data.targetY = targetPixelY;
                data.targetVelocityX = targetVelocityX;
                data.targetVelocityY = targetVelocityY;
                data.currentKp = pX;
                data.currentKi = config.pidI * integralGainX;
                data.currentKd = dX / (std::abs(advErrorX) > 0.001f ? advErrorX : 1.0f);
                data.algorithmType = 0;
                data.isFiring = isFiring;
                pidDataCallback_(data);
            }
            break;
        }

        case AlgorithmType::AiModPID: {
            // AiMod PID（双卡尔曼 + atan2 限幅 + kp/ki 积分自适应）
            // 参数复用 external_* 字段, 与 AiMod 原版 KpX/KiX/KdX/PredictX/RateX 一一对应
            if (lastAppliedAlgorithm_ != AlgorithmType::AiModPID) {
                obs_log(LOG_INFO, "[%s] ALGO_SWITCH: → AiModPID resetPidState", getLogPrefix());
                resetPidState();
                aimodPidX_.reset();
                aimodPidY_.reset();
                lastAppliedAlgorithm_ = AlgorithmType::AiModPID;
            }
            // 参数变化时重建(对齐独立版: externalPidParamsChanged_ || !aimodInitialized_)
            if (externalPidParamsChanged_ || !aimodInitialized_) {
                rebuildAiModPid();
            }

            // Smith 预估器: 补偿控制回路延迟(推理+执行), 先补偿误差再进 AiMod PID
            // ⚠ 用户明确要求: AiMod 只接 Smith, 不接 IMM/变分贝叶斯/导数预测器("保持其余原味")。
            //   与独立版 YoloAim vendor/src/AbstractMouseController.cpp:839 的注释一致。
            //   曾经误接 applyPredictorChain 导致手感与独立版偏离, 已回退。
            float aimodErrorX = errorX;
            float aimodErrorY = errorY;
            if (config.smithPredictorEnabled) {
                auto [smithCX, smithCY] = smithPredictor.correct(
                    lastOutputX, lastOutputY, aimodErrorX, aimodErrorY, deltaTime);
                aimodErrorX = smithCX;
                aimodErrorY = smithCY;
            }

            moveX = static_cast<float>(aimodPidX_.update(aimodErrorX));
            moveY = static_cast<float>(aimodPidY_.update(aimodErrorY));

            // DEBUG_LOG: AiMod 输出链路诊断 (每20帧)
            // 关键: AiMod 的 P 项经 atan2 压缩后有天花板, 且最终输出还乘以
            // kpIntegral(0~1 的自适应调制系数)。kpIntegral 增长极慢是
            // "参数拉满但速度上不去" 的最可能原因, 故显式打印。
            static auto s_lastAimodLogTime = std::chrono::steady_clock::time_point{};
            if (now - s_lastAimodLogTime >= std::chrono::milliseconds(1000)) {
                s_lastAimodLogTime = now;
                obs_log(LOG_INFO,
                    "[%s] AiMod: GAIN kpX=%.2f kdX=%.3f predictX=%.2f rateX=%.3f kiRate=%.4f "
                    "kpLimit=%.0f kiLimit=%.0f outLimit=%.0f | STATE kpInt=%.4f kiInt=%.4f "
                    "P=%.2f I=%.2f D=%.2f total=%.2f dErr=%.2f | OUT err=%.2f move=%.2f",
                    getLogPrefix(),
                    config.externalKpX, config.externalKdX, config.externalPredictX, config.externalRateX,
                    config.externalKiRate, config.externalKpLimit, config.externalKiLimit,
                    config.externalOutputLimit,
                    aimodPidX_.kpIntegral, aimodPidX_.kiIntegral,
                    aimodPidX_.dbgPterm, aimodPidX_.dbgIterm, aimodPidX_.dbgDterm,
                    aimodPidX_.dbgTotal, aimodPidX_.dbgDError,
                    aimodErrorX, moveX);
            }

            if (pidDataCallback_) {
                PidDebugData data;
                data.errorX = errorX;
                data.errorY = errorY;
                data.outputX = moveX;
                data.outputY = moveY;
                data.targetX = targetPixelX;
                data.targetY = targetPixelY;
                data.targetVelocityX = targetVelocityX;
                data.targetVelocityY = targetVelocityY;
                data.currentKp = config.externalKpX;
                data.currentKi = config.externalKiX;
                data.currentKd = config.externalKdX;
                data.algorithmType = 3;  // 3=AiModPID
                data.isFiring = isFiring;
                pidDataCallback_(data);
            }

            previousErrorX = errorX;
            previousErrorY = errorY;
            lastOutputX = moveX;
            lastOutputY = moveY;            break;
        }
    }

    bool firing = checkFiring();
    
    if (firing && config.autoRecoilControlEnabled) {
        moveY *= config.recoilPidGainScale;
    }
    
    float moveDistSquared = moveX * moveX + moveY * moveY;
    float maxMoveSquared = config.maxPixelMove * config.maxPixelMove;
    if (moveDistSquared > maxMoveSquared && moveDistSquared > 0.0f) {
        float scale = config.maxPixelMove / std::sqrt(moveDistSquared);
        moveX *= scale;
        moveY *= scale;
    }

    // 检测结果新鲜度衰减: 自上次 setDetections 超过一个检测周期后, 移动输出指数衰减。
    // 双机/UDP 场景检测帧率低 (30fps 或更低), 两帧检测之间 error 不变, PID 持续推同一方向
    // 造成来回过冲振荡; 衰减让陈旧位置信息不再持续驱动。单机高检测帧率下每 tick 有新结果, 不触发。
    {
        auto nowD = std::chrono::steady_clock::now();
        double sinceDetMs = std::chrono::duration<double, std::milli>(nowD - lastDetectionsUpdate_).count();
        if (sinceDetMs > 12.0) {
            double decay = std::pow(0.5, sinceDetMs / 12.0);
            moveX = static_cast<float>(moveX * decay);
            moveY = static_cast<float>(moveY * decay);
        }
        // 诊断采样: 每 120 tick 打一次 (双机移动抖动排查)
        static auto s_lastTickDiagLogTime = std::chrono::steady_clock::time_point{};
        if (now - s_lastTickDiagLogTime >= std::chrono::milliseconds(1000)) {
            s_lastTickDiagLogTime = now;
            obs_log(LOG_INFO, "[%s] tick诊断 err=(%.1f,%.1f) move=(%.1f,%.1f) sinceDet=%.1fms det=%zu locked=%d",
                    getLogPrefix(), errorX, errorY, moveX, moveY, sinceDetMs,
                    currentDetections.size(), lockedTrackId);
        }
    }
    
    if (yUnlockActive) {
        moveY = 0.0f;
    }
    
    if (config.enableBezierMovement) {
        float moveDistance = std::sqrt(moveX * moveX + moveY * moveY);
        if (moveDistance > 1.0f) {
            float perpX = -moveY / moveDistance;
            float perpY = moveX / moveDistance;
            
            bezierPhase += deltaTime * 3.0f;
            
            float curvatureOffset = std::sin(bezierPhase) * config.bezierCurvature * moveDistance * 0.3f;
            
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            float randomFactor = dist(randomGenerator) * config.bezierRandomness;
            curvatureOffset *= (1.0f + randomFactor);
            
            moveX += perpX * curvatureOffset;
            moveY += perpY * curvatureOffset;
        }
    }
    
    // GhostTracker曲线轨迹
    // 注意：GhostTracker的偏移是修改目标位置，不是叠加到移动量
    // 这里我们用它来生成垂直于移动方向的曲线偏移
    if (config.enableGhostTracker) {
        float moveDist = std::sqrt(moveX * moveX + moveY * moveY);
        if (moveDist > 1.0f) {
            // 计算移动方向的垂直向量
            float dirX = moveX / moveDist;
            float dirY = moveY / moveDist;
            float perpX = -dirY;  // 垂直于移动方向
            float perpY = dirX;

            // 复用上方已选中的target，不再重复调用selectTarget()
            // （原代码重复调用会导致目标锁定状态不一致）
            float ghostOffsetX = 0.0f, ghostOffsetY = 0.0f;
            if (target) {
                int fw = (config.inferenceFrameWidth > 0) ? config.inferenceFrameWidth :
                         ((config.sourceWidth > 0) ? config.sourceWidth : 1920);
                int fh = (config.inferenceFrameHeight > 0) ? config.inferenceFrameHeight :
                         ((config.sourceHeight > 0) ? config.sourceHeight : 1080);
                float targetW = target->width * fw;
                float targetH = target->height * fh;

                // GhostTracker配置已在updateConfig()中设置，不再每帧重建
                // 传入误差（相对于准心的偏移）
                if (ghostTracker.apply(errorX, errorY,
                                       targetW, targetH,
                                       static_cast<float>(fw), static_cast<float>(fh),
                                       ghostOffsetX, ghostOffsetY)) {
                    // 将GhostTracker的偏移投影到移动方向的垂直方向
                    // ghostOffset是目标位置的偏移，我们需要转换为移动量的偏移
                    float curveOffset = (ghostOffsetX * perpX + ghostOffsetY * perpY);
                    // 限制曲线偏移量，不超过移动量的50%
                    curveOffset = std::clamp(curveOffset, -moveDist * 0.5f, moveDist * 0.5f);
                    
                    moveX += perpX * curveOffset;
                    moveY += perpY * curveOffset;
                }
            }
        }
    }

    // 时间相关移动：只缩放 PID/控制输出（位移/参考帧）
    // 注意：AdaptivePID 内部已用 dt 做 I/D，此处 timeFactor 仍按「60Hz 参考位移」兼容，
    // 不要在 PID 内再乘 dt 输出。
    float finalMoveX = moveX;
    float finalMoveY = moveY;

    if (config.enableTimeBasedMovement && deltaTime > 0.0f) {
        // 时间缩放 = dt×目标帧率。限幅 [0.1, 2.0]：首帧/卡顿帧 dt 被 clamp 到 50ms 时
        // 无上限会 ×3 突跳输出（日志实证 final=3×movePre），限幅后单帧最多补 2 参考帧，
        // 余量由后续帧自然补（PID 误差仍在）
        float timeFactor = std::clamp(deltaTime * config.targetFrameRate, 0.1f, 2.0f);
        finalMoveX *= timeFactor;
        finalMoveY *= timeFactor;
    }

    // 人形轨迹整形(开环): 启用时 "PID 主轴全速 + 轨迹横向微弯"
    // 设计: finalMove 保留 PID 原值(主轴速度与原版一致), 只叠加轨迹"垂直于目标方向"
    // 的分量 → 有人形弯曲痕迹但不降速。早期实现用轨迹位移整体替换 finalMove,
    // 结果被轨迹帧数限速(慢约 8 倍), 不可用。
    if (config.enableHumanTrajectory) {
        if (!humanTraj_.active()) {
            // 生成新轨迹: 从0 走到当前误差终点(相对准星的开环人形路径)
            humanTraj_.generate(0.0f, 0.0f, errorX, errorY);
        }
        float trajDx = 0.0f, trajDy = 0.0f;
        // 每帧消费多步加速: 误差大走快点, 误差小走慢点(保持人形节奏)
        int perFrame = 3;
        const float errMag = std::hypot(errorX, errorY);
        if (errMag > 200.0f) perFrame = 5;
        else if (errMag < 40.0f) perFrame = 2;

        if (humanTraj_.consumeN(perFrame, trajDx, trajDy) && errMag > 0.001f) {
            // 误差方向单位向量(主轴)
            const float invEMag = 1.0f / errMag;
            const float ex = errorX * invEMag;
            const float ey = errorY * invEMag;
            // 轨迹位移在主轴上的投影
            const float trajPar = trajDx * ex + trajDy * ey;
            // 垂直分量 = 轨迹位移 - 主轴投影 (人形弯曲来源)
            const float perpX = trajDx - trajPar * ex;
            const float perpY = trajDy - trajPar * ey;
            // 权重 0.3: 人形痕迹可见但不抖; 接近终点(errMag<20)线性衰减到0 避免末端晃
            float lateralW = 0.3f;
            if (errMag < 20.0f) lateralW *= errMag / 20.0f;
            finalMoveX += perpX * lateralW;
            finalMoveY += perpY * lateralW;
        }
    }

    // 压枪补偿：连续速率 (strength/speed 视为像素/秒)，只乘一次 dt
    // 必须在 timeFactor 之后加入，避免低 FPS 时 recoil 被双重放大
    if (config.autoRecoilControlEnabled && firing) {
        // recoilSpeed is ms per full strength unit → rate = strength / (speed/1000) px/s
        float recoilPerSecond = config.recoilStrength / (static_cast<float>(config.recoilSpeed) / 1000.0f);
        finalMoveY += recoilPerSecond * deltaTime;
    }

    previousMoveX = finalMoveX;
    previousMoveY = finalMoveY;

    // 子像素累积：把 float 余数累计起来，凑够 1 mickey 再发送。
    // 游戏 Raw Input 下 SendInput 是整数 mickey；原 static_cast<int> 会把 0.7px × 10 帧
    // 全部截断成 0 → 视觉"不动"。用 std::floor(std::abs + sign) 保证方向正确。
    // 最后防线：非有限值(NaN/Inf)直接置 0——任何上游除零/发散不再飞鼠标(INT_MIN)
    if (!std::isfinite(finalMoveX)) finalMoveX = 0.0f;
    if (!std::isfinite(finalMoveY)) finalMoveY = 0.0f;
    float accumX = subpixelAccumX_ + finalMoveX;
    float accumY = subpixelAccumY_ + finalMoveY;
    int sendDx = 0, sendDy = 0;
    if (accumX >= 0.0f) {
        sendDx = static_cast<int>(std::floor(accumX));
    } else {
        sendDx = -static_cast<int>(std::floor(-accumX));
    }
    if (accumY >= 0.0f) {
        sendDy = static_cast<int>(std::floor(accumY));
    } else {
        sendDy = -static_cast<int>(std::floor(-accumY));
    }
    subpixelAccumX_ = accumX - static_cast<float>(sendDx);
    subpixelAccumY_ = accumY - static_cast<float>(sendDy);
    // 钳制余数避免无限漂移（正常范围 (-1, 1)，这里留一点冗余）
    subpixelAccumX_ = std::clamp(subpixelAccumX_, -2.0f, 2.0f);
    subpixelAccumY_ = std::clamp(subpixelAccumY_, -2.0f, 2.0f);

    // DEBUG_LOG: 最终输出+发送 - 时间节流（最多每 250ms 一条），避免热路径同步日志拖慢渲染线程
    static auto s_lastSendLogTime = std::chrono::steady_clock::time_point{};
    const auto nowSendLog = std::chrono::steady_clock::now();
    if (nowSendLog - s_lastSendLogTime >= std::chrono::milliseconds(250)) {
        s_lastSendLogTime = nowSendLog;
        obs_log(LOG_INFO, "[%s] SEND: algo=%d movePre=(%.4f,%.4f) final=(%.4f,%.4f) "
                         "accum=(%.4f,%.4f) accRem=(%.4f,%.4f) → SendInput(%+d,%+d) "
                         "yUnlock=%d timeBased=%d targetFPS=%.0f firing=%d recoil=%d",
                getLogPrefix(),
                (int)config.algorithmType,
                moveX, moveY, finalMoveX, finalMoveY,
                accumX, accumY, subpixelAccumX_, subpixelAccumY_,
                sendDx, sendDy,
                yUnlockActive ? 1 : 0,
                config.enableTimeBasedMovement ? 1 : 0,
                config.targetFrameRate,
                firing ? 1 : 0,
                (config.autoRecoilControlEnabled && firing) ? 1 : 0);
    }

    // 只在整数位移非零时下发，避免每 tick 发送 (0,0) 的无效 SendInput 淹没系统输入队列
    if (sendDx != 0 || sendDy != 0) {
        moveMouse(sendDx, sendDy);
    }
}

// ============ 共用前置滤波链 (Smith / IMM / 变分贝叶斯 / 导数预测) ============
// 独立于 PID 算法: 高级PID 与 AiModPID 都用它给误差做预测补偿。
// 顺序: Smith(延迟补偿) -> IMM | VB | 导数(取其一, 补提前量) -> 机动/切目标门控
void AbstractMouseController::applyPredictorChain(
    float inErrorX, float inErrorY,
    float& outErrorX, float& outErrorY,
    float& smithDx, float& smithDy,
    float& predAddX, float& predAddY,
    float& predVelX, float& predVelY,
    float& predGated, bool& smithOn)
{
    outErrorX = inErrorX;
    outErrorY = inErrorY;

    // 诊断：预测/Smith 各级贡献量（定位"预测开着但没输出"问题）
    smithDx = 0.0f; smithDy = 0.0f;   // Smith 补偿量
    predAddX = 0.0f; predAddY = 0.0f; // 实际加入的预测增量
    predVelX = 0.0f; predVelY = 0.0f; // 滤波器速度估计
    predGated = 0.0f;                 // 1=门控关预测 0=预测生效
    smithOn = false;
        if (config.smithPredictorEnabled) {
            auto [smithCX, smithCY] = smithPredictor.correct(
                lastOutputX, lastOutputY, outErrorX, outErrorY, deltaTime);
            smithDx = smithCX - outErrorX;
            smithDy = smithCY - outErrorY;
            outErrorX = smithCX;
            outErrorY = smithCY;
            smithOn = true;
        }

        float predWX = config.predictionWeightX;
        float predWY = config.predictionWeightY;
        if (smithOn && (config.immFilterEnabled || config.useVbFilter)) {
            predWX *= 0.5f;
            predWY *= 0.5f;
        }
        // 目标丢失恢复期预测衰减：冻结期速度估计不可信（旧方向），渐进恢复
        if (freezeRecoverFrames_ > 0) {
            predWX *= 0.25f;
            predWY *= 0.25f;
            freezeRecoverFrames_--;
        }

        // 预测外推时间尺度：一帧控制周期。
        // 注：曾用"检测年龄+执行延迟"外推(仿真验证)，速度估计噪声×h放大，
        // 直线段 RMS 恶化(IMM 6.7→12.1)，且测量延迟被PID闭环天然吸收 → 回滚。
        // 执行延迟(输出端)由 Smith 预估器补偿(delayTau含mouseLatencyMs)。
        const float predHorizonSec = deltaTime;
        const float maxPredPx = std::max(0.0f, config.maxPredictionPixels);

        if (config.immFilterEnabled) {
            immFilter.predict(deltaTime, previousMoveX, previousMoveY);
            immFilter.update(inErrorX, inErrorY);
            float immDeltaX = 0.0f, immDeltaY = 0.0f;
            immFilter.getPrediction(predHorizonSec, immDeltaX, immDeltaY);
            float estX = 0.0f, estY = 0.0f;
            immFilter.getState(estX, estY, predVelX, predVelY);
            if (maxPredPx > 0.0f) {
                immDeltaX = std::clamp(immDeltaX, -maxPredPx, maxPredPx);
                immDeltaY = std::clamp(immDeltaY, -maxPredPx, maxPredPx);
            }
            // 机动门控：真机动（位移+σ双阈值，排除检测框噪声跳）时速度估计不可信，关提前量
            // 目标切换帧：预测状态属于旧目标，强制关
            bool trackSwitched = (lockedTrackId != lastPredictionTrackId_);
            lastPredictionTrackId_ = lockedTrackId;
            if (!immFilter.maneuverDetected() && !trackSwitched) {
                predAddX = predWX * immDeltaX;
                predAddY = predWY * immDeltaY;
                outErrorX += predAddX;
                outErrorY += predAddY;
            } else {
                predGated = 1.0f;
            }
        }
        else if (config.useVbFilter) {
            // 变分贝叶斯鲁棒滤波：R在线估计+野值抑制，语义同 IMM（只补提前量）
            vbFilter.predict(deltaTime, previousMoveX, previousMoveY);
            vbFilter.update(inErrorX, inErrorY);
            float vbDeltaX = 0.0f, vbDeltaY = 0.0f;
            vbFilter.getPrediction(predHorizonSec, vbDeltaX, vbDeltaY);
            float estX = 0.0f, estY = 0.0f;
            vbFilter.getState(estX, estY, predVelX, predVelY);
            if (maxPredPx > 0.0f) {
                vbDeltaX = std::clamp(vbDeltaX, -maxPredPx, maxPredPx);
                vbDeltaY = std::clamp(vbDeltaY, -maxPredPx, maxPredPx);
            }
            // 机动门控同上
            bool trackSwitched = (lockedTrackId != lastPredictionTrackId_);
            lastPredictionTrackId_ = lockedTrackId;
            if (!vbFilter.maneuverDetected() && !trackSwitched) {
                predAddX = predWX * vbDeltaX;
                predAddY = predWY * vbDeltaY;
                outErrorX += predAddX;
                outErrorY += predAddY;
            } else {
                predGated = 1.0f;
            }
        }
        else if (config.useDerivativePredictor) {
            predictor.update(inErrorX, inErrorY, previousMoveX, previousMoveY, deltaTime);
            float derivPredictedX = 0.0f, derivPredictedY = 0.0f;
            predictor.predict(predHorizonSec, derivPredictedX, derivPredictedY);
            if (maxPredPx > 0.0f) {
                derivPredictedX = std::clamp(derivPredictedX, -maxPredPx, maxPredPx);
                derivPredictedY = std::clamp(derivPredictedY, -maxPredPx, maxPredPx);
            }
            predAddX = predWX * derivPredictedX;
            predAddY = predWY * derivPredictedY;
            outErrorX += predAddX;
            outErrorY += predAddY;
    }
    // 兜底: 三个预测器都关闭时, outError保持传入值(开头已赋值),
    // 此处显式重申避免编译器认为可能未初始化。
    if (!std::isfinite(outErrorX)) outErrorX = inErrorX;
    if (!std::isfinite(outErrorY)) outErrorY = inErrorY;
}

Detection* AbstractMouseController::selectTarget()
{
    if (currentDetections.empty()) {
        // 空检测：宽限期内保留锁，避免一帧漏检就乱转火
        if (lockedTrackId >= 0 && lockMissCount_ < kMaxLockMissFrames) {
            lockMissCount_++;
            return nullptr;
        }
        lockedTrackId = -1;
        lockMissCount_ = 0;
        pendingTargetTrackId = -1;
        currentTargetScore = 0.0f;
        pendingTargetScore = 0.0f;
        return nullptr;
    }

    int frameWidth = (config.inferenceFrameWidth > 0) ? config.inferenceFrameWidth :
                     ((config.sourceWidth > 0) ? config.sourceWidth : 1920);
    int frameHeight = (config.inferenceFrameHeight > 0) ? config.inferenceFrameHeight :
                      ((config.sourceHeight > 0) ? config.sourceHeight : 1080);

    int fovCenterX = frameWidth / 2;
    int fovCenterY = frameHeight / 2;
    float fovRadius = static_cast<float>(config.fovRadiusPixels);

    // 准星位置优先：如果有准星检测结果，用准星位置作为目标选择中心
    if (aimOriginX_ >= 0.0f && aimOriginY_ >= 0.0f) {
        fovCenterX = static_cast<int>(aimOriginX_);
        fovCenterY = static_cast<int>(aimOriginY_);
    }

    // 计算所有在FOV内的目标分数
    Detection* bestTarget = nullptr;
    float bestScore = -1.0f;
    Detection* currentTarget = nullptr;
    float currentScore = 0.0f;

    for (auto& det : currentDetections) {
        float pixelX = det.centerX * frameWidth;
        float pixelY = det.centerY * frameHeight;
        float dx = pixelX - fovCenterX;
        float dy = pixelY - fovCenterY;
        float distSq = dx * dx + dy * dy;

        if (distSq > fovRadius * fovRadius) continue;

        float distance = std::sqrt(distSq);
        float distanceScore = 1.0f / (1.0f + distance * 0.01f);
        float confidenceScore = det.confidence;
        // 类别优先级: targetClassPriority[classId] = 倍数(缺省 1.0)
        float classScore = 1.0f;
        if (config.targetScoreWeightClass > 0.0f &&
            !config.targetClassPriority.empty() &&
            det.classId >= 0 &&
            det.classId < static_cast<int>(config.targetClassPriority.size())) {
            classScore = config.targetClassPriority[det.classId];
        }
        // 三权重可配置(默认沿用原 0.6/0.4 硬编码, 类别权重 0.3 与 YoloAim 对齐)
        float score = config.targetScoreWeightDist * distanceScore +
                      config.targetScoreWeightConf * confidenceScore +
                      config.targetScoreWeightClass * classScore;
        // 锁粘性：当前锁 ID 加分，减少边界抖动切目标（Bar-Shalom 跟踪连续性思想）
        if (det.trackId == lockedTrackId && lockedTrackId >= 0) {
            score += 0.15f;
        }

        if (score > bestScore) {
            bestScore = score;
            bestTarget = &det;
        }

        if (det.trackId == lockedTrackId) {
            currentTarget = &det;
            currentScore = score;
        }
    }

    // 没有任何目标
    if (!bestTarget) {
        if (lockedTrackId >= 0 && lockMissCount_ < kMaxLockMissFrames) {
            lockMissCount_++;
            return nullptr;
        }
        lockedTrackId = -1;
        lockMissCount_ = 0;
        pendingTargetTrackId = -1;
        currentTargetScore = 0.0f;
        pendingTargetScore = 0.0f;
        currentTargetDistance = 0.0f;
        return nullptr;
    }

    // 锁 ID 本帧不在列表：宽限期内不立刻转 best，防 ID 闪断乱锁邻居
    if (lockedTrackId >= 0 && !currentTarget) {
        lockMissCount_++;
        if (lockMissCount_ < kMaxLockMissFrames) {
            return nullptr;
        }
        // 宽限耗尽，允许落锁到 best
        lockedTrackId = bestTarget->trackId;
        lockMissCount_ = 0;
        pendingTargetTrackId = -1;
        currentTargetScore = bestScore;
        pendingTargetScore = 0.0f;
        float pixelX = bestTarget->centerX * frameWidth;
        float pixelY = bestTarget->centerY * frameHeight;
        float dx = pixelX - fovCenterX;
        float dy = pixelY - fovCenterY;
        currentTargetDistance = std::sqrt(dx * dx + dy * dy);
        return bestTarget;
    }

    // 如果当前没有锁定目标，直接选择最佳目标
    if (lockedTrackId < 0) {
        lockedTrackId = bestTarget->trackId;
        lockMissCount_ = 0;
        pendingTargetTrackId = -1;
        currentTargetScore = bestScore;
        pendingTargetScore = 0.0f;
        // 新目标：重启 P-gain ramp，并清 Smith/IMM 等旧状态
        targetLockStartTime = std::chrono::steady_clock::now();
        smithPredictor.reset();
        immFilter.reset();
        vbFilter.reset();
        oneEuroX_.reset();
        oneEuroY_.reset();
        oneEuroLockedTrackId_ = lockedTrackId;
        adaptivePidX_.reset();
        adaptivePidY_.reset();
        float pixelX = bestTarget->centerX * frameWidth;
        float pixelY = bestTarget->centerY * frameHeight;
        float dx = pixelX - fovCenterX;
        float dy = pixelY - fovCenterY;
        currentTargetDistance = std::sqrt(dx * dx + dy * dy);
        return bestTarget;
    }

    lockMissCount_ = 0;

    // 当前有锁定目标，检查是否需要切换
    // 新目标必须比当前目标好一定容差才考虑切换
    float scoreImprovement = bestScore - currentScore;
    float toleranceThreshold = config.targetSwitchTolerance;

    if (scoreImprovement <= toleranceThreshold) {
        // 新目标不够好，继续锁定当前目标，清除待切换状态
        pendingTargetTrackId = -1;
        pendingTargetScore = 0.0f;
        float pixelX = currentTarget->centerX * frameWidth;
        float pixelY = currentTarget->centerY * frameHeight;
        float dx = pixelX - fovCenterX;
        float dy = pixelY - fovCenterY;
        currentTargetDistance = std::sqrt(dx * dx + dy * dy);
        return currentTarget;
    }

    // 新目标比当前目标好超过容差，检查是否需要延迟
    int switchDelayMs = config.targetSwitchDelayMs;

    if (switchDelayMs <= 0) {
        // 无延迟，直接切换
        lockedTrackId = bestTarget->trackId;
        pendingTargetTrackId = -1;
        currentTargetScore = bestScore;
        pendingTargetScore = 0.0f;
        float pixelX = bestTarget->centerX * frameWidth;
        float pixelY = bestTarget->centerY * frameHeight;
        float dx = pixelX - fovCenterX;
        float dy = pixelY - fovCenterY;
        currentTargetDistance = std::sqrt(dx * dx + dy * dy);
        return bestTarget;
    }

    // 有延迟，检查是否已经在等待切换
    if (pendingTargetTrackId == bestTarget->trackId) {
        // 已经在等待这个目标，检查延迟时间
        auto now = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - pendingTargetStartTime).count();

        if (elapsed >= switchDelayMs) {
            // 延迟时间已到，切换目标
            lockedTrackId = bestTarget->trackId;
            pendingTargetTrackId = -1;
            currentTargetScore = bestScore;
            pendingTargetScore = 0.0f;
            float pixelX = bestTarget->centerX * frameWidth;
            float pixelY = bestTarget->centerY * frameHeight;
            float dx = pixelX - fovCenterX;
            float dy = pixelY - fovCenterY;
            currentTargetDistance = std::sqrt(dx * dx + dy * dy);
            return bestTarget;
        } else {
            // 延迟时间未到，继续锁定当前目标
            float pixelX = currentTarget->centerX * frameWidth;
            float pixelY = currentTarget->centerY * frameHeight;
            float dx = pixelX - fovCenterX;
            float dy = pixelY - fovCenterY;
            currentTargetDistance = std::sqrt(dx * dx + dy * dy);
            return currentTarget;
        }
    } else {
        // 新的候选目标，开始计时
        pendingTargetTrackId = bestTarget->trackId;
        pendingTargetStartTime = std::chrono::steady_clock::now();
        pendingTargetScore = bestScore;
        // 继续锁定当前目标
        float pixelX = currentTarget->centerX * frameWidth;
        float pixelY = currentTarget->centerY * frameHeight;
        float dx = pixelX - fovCenterX;
        float dy = pixelY - fovCenterY;
        currentTargetDistance = std::sqrt(dx * dx + dy * dy);
        return currentTarget;
    }
}

float AbstractMouseController::calculateDynamicP(float distance)
{
    // 动态P增益: 近距离误差小 → 需要高增益(快速收敛, 精度优先)
    //            远距离误差大 → 用低增益(避免过冲振荡, 稳定优先)
    //
    // 语义(按 UI 标签):
    //   pMax = 近距离使用的 P (distance→0 时的值)
    //   pMin = 远距离使用的 P (distance→fovRadius 时的值)
    // 注意: 旧实现用 pow(n, slope) 且 pMin/pMax 语义相反(远距离反而用大增益),
    //       与直觉不符; 现改为 far = 1-n 并交换两端语义。
    float normalizedDistance = distance / static_cast<float>(config.fovRadiusPixels);
    normalizedDistance = std::max(0.0f, std::min(1.0f, normalizedDistance));
    // 注: 变量名不能叫 far —— MSVC 视其为旧内存模型关键字, 会报 C2513/C2059。
    const float farFactor = 1.0f - normalizedDistance;   // 近=0, 远=1
    const float distancePower = std::pow(farFactor, std::max(0.01f, config.pidPSlope));
    const float p = config.pidPMax + (config.pidPMin - config.pidPMax) * distancePower;
    // 容差: pMax 可能被用户设得比 pMin 小, 此时钳到 [min, max] 区间
    const float lo = std::min(config.pidPMin, config.pidPMax);
    const float hi = std::max(config.pidPMin, config.pidPMax);
    return std::max(lo, std::min(hi, p));
}

float AbstractMouseController::calculateAdaptiveD(float distance, float deltaError, float error, float& adaptiveFactor)
{
    // 归一化距离（0~1）：FOV内近距离小D，远距离大D
    float normalizedDistance = distance / static_cast<float>(config.fovRadiusPixels);
    normalizedDistance = std::clamp(normalizedDistance, 0.0f, 1.0f);

    // 误差变化率阈值判断：抖动时抑制D，平稳时恢复D
    float absDelta = std::abs(deltaError);
    float absError = std::abs(error);

    // 抖动因子：deltaError 相对误差较大时认为在振荡，压低D增益
    float jitterFactor = 1.0f;
    if (absError > 0.1f && absDelta > absError * 0.5f) {
        jitterFactor = std::max(0.2f, 1.0f - (absDelta / absError - 0.5f));
    }

    // 距离因子：远距离稍大D，便于快速拉近；近距离小D避免超调
    float distanceFactor = 0.5f + normalizedDistance * 0.5f;

    // 合成自适应系数
    adaptiveFactor = jitterFactor * distanceFactor;
    adaptiveFactor = std::clamp(adaptiveFactor, 0.1f, 1.5f);

    // D项输出 = Kd * deltaError * adaptiveFactor * dTermScale
    // 注：derivativeFilterAlpha 已在调用侧通过 filteredDeltaError[X/Y] 做平滑
    return config.pidD * deltaError * adaptiveFactor * config.dTermScale;
}

float AbstractMouseController::getCurrentPGain()
{
    auto now = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - targetLockStartTime).count() / 1000.0f;
    
    // 防除零：rampDuration=0 或刚锁定(elapsed≈0)时 0/0=NaN → pX NaN → 输出 NaN
    // → SendInput(INT_MIN) 鼠标飞屏角。下限 1ms 保持合理行为
    float duration = std::max(config.pGainRampDuration, 0.001f);
    float rampFactor = std::min(elapsed / duration, 1.0f);
    float currentScale = config.pGainRampInitialScale + (1.0f - config.pGainRampInitialScale) * rampFactor;
    
    return currentScale;
}


void AbstractMouseController::resetPidState()
{
    pidPreviousErrorX = 0.0f;
    pidPreviousErrorY = 0.0f;
    filteredDeltaErrorX = 0.0f;
    filteredDeltaErrorY = 0.0f;
    integralX = 0.0f;
    integralY = 0.0f;
    // integralGain 初始 0 会导致 I 项冷启动几十帧才爬升；给 0.5 初值保留"慢积分"特性但不至于无输出
    integralGainX = 0.5f;
    integralGainY = 0.5f;
    adaptivePGainX = 1.0f;
    adaptivePGainY = 1.0f;
    adaptiveIGainX = 1.0f;
    adaptiveIGainY = 1.0f;
    kf2X.reset();
    kf2Y.reset();
    kalmanOutputX.reset();
    kalmanOutputY.reset();
    kf3X_x = 0.0f;
    kf3X_P = 1.0f;
    kf3Y_x = 0.0f;
    kf3Y_P = 1.0f;
    lastOutputX = 0.0f;
    lastOutputY = 0.0f;
    predictor.reset();
    immFilter.reset();
    vbFilter.reset();
    oneEuroX_.reset();
    oneEuroY_.reset();
    oneEuroLockedTrackId_ = -1;
    smithPredictor.reset();
    adaptivePidX_.reset();
    adaptivePidY_.reset();
    // 子像素累积器清零（跨目标/跨热键周期不保留余数，避免上一次的小余数污染新瞄准）
    subpixelAccumX_ = 0.0f;
    subpixelAccumY_ = 0.0f;
}

void AbstractMouseController::resetMotionState()
{
    currentVelocityX = 0.0f;
    currentVelocityY = 0.0f;
    currentAccelerationX = 0.0f;
    currentAccelerationY = 0.0f;
    previousMoveX = 0.0f;
    previousMoveY = 0.0f;
}

int AbstractMouseController::getRandomDelay()
{
    if (!config.autoTriggerDelayRandomEnabled) {
        return 0;
    }
    if (config.autoTriggerDelayRandomMin >= config.autoTriggerDelayRandomMax) {
        return config.autoTriggerDelayRandomMin;
    }
    std::uniform_int_distribution<int> dist(config.autoTriggerDelayRandomMin, config.autoTriggerDelayRandomMax);
    return dist(randomGenerator);
}

int AbstractMouseController::getRandomDuration()
{
    if (!config.autoTriggerDurationRandomEnabled) {
        return 0;
    }
    if (config.autoTriggerDurationRandomMin >= config.autoTriggerDurationRandomMax) {
        return config.autoTriggerDurationRandomMin;
    }
    std::uniform_int_distribution<int> dist(config.autoTriggerDurationRandomMin, config.autoTriggerDurationRandomMax);
    return dist(randomGenerator);
}

void AbstractMouseController::performAutoClick()
{
    performClickDown();
    autoTriggerHolding = true;
    isFiring = true;
    autoTriggerFireStartTime = std::chrono::steady_clock::now();
    currentFireDuration = config.autoTriggerFireDuration + getRandomDuration();
}

void AbstractMouseController::releaseAutoTrigger()
{
    if (autoTriggerHolding) {
        performClickUp();
        autoTriggerHolding = false;
    }
    isFiring = false;
    autoTriggerWaitingForDelay = false;
}

void AbstractMouseController::setCurrentWeapon(const std::string& weaponName)
{
    std::lock_guard<std::mutex> lock(mutex);
    currentWeapon = weaponName;
}

std::string AbstractMouseController::getCurrentWeapon() const
{
    std::lock_guard<std::mutex> lock(mutex);
    return currentWeapon;
}

void AbstractMouseController::setPidDataCallback(PidDataCallback callback)
{
    pidDataCallback_ = callback;
}

void AbstractMouseController::setAimOrigin(float x, float y)
{
    aimOriginX_ = x;
    aimOriginY_ = y;
}

const char* AbstractMouseController::getLogPrefix() const
{
    return "";
}

#endif
