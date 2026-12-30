#pragma once

// 云台视觉伺服专项适配层（DelayCompensator / GmcProbe 严格对接）
//
// 该适配器是唯一持有 DelayCompensator 两轴、GmcProbe 与标定状态的对象，
// 全部方法都在控制器的 tick 线程调用（同一线程、同一把控制器锁内）。
// 设计约束：
//   * 标定成功写回前，两轴控制器不 Configure、不 Update、不驱动 —— 不使用默认猜测参数。
//   * Configure 只在标定回填成功时调用一次；之后 UI 数值变化不会重新 Configure。
//   * RecordCommand 只记录执行器回执中真实执行的 counts，时间戳取回执的驱动层写入时刻。
//   * captureTime 必须是外部传入的帧采集/曝光时间；缺失或为零直接拒绝本帧。
//   * 顺序固定：SetEvidenceGate -> 两轴 Update -> 双侧 FuseLatency -> 驱动执行器 -> RecordCommand。

#include "DelayCompensator.h"
#include "GlobalMotionProbe.h"

#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <vector>

class GimbalServoController {
public:
    using Clock = std::chrono::steady_clock;

    // 执行器回执：executedX/Y 是驱动层实际消耗的有效 counts（不是请求值），
    // writeTime 是指令交给驱动层写入的 steady_clock 时刻；未执行则保持 0 值回执。
    struct Receipt {
        int executedX = 0;
        int executedY = 0;
        Clock::time_point writeTime{};

        bool AnyExecuted() const noexcept
        {
            return (executedX != 0 || executedY != 0) && writeTime.time_since_epoch().count() != 0;
        }
    };
    using Executor = std::function<Receipt(int, int)>;

    struct Frame {
        Clock::time_point captureTime{};
        int width = 0;
        int height = 0;
        std::vector<std::uint8_t> bgr;
    };

    enum class ToggleOutcome {
        Scheduled,             // 已排定 5s 后开始（进度可在 StepCalibration 里看到）
        CancelledCountdown,    // 取消倒计时
        Stopped,               // 停止正在运行的标定
        AbortedNotConnected,   // 未连接，拒绝排定
    };

    ToggleOutcome ToggleCalibration(Clock::time_point now, bool deviceConnected);
    void AbortCalibration();

    struct CalibrationStep {
        bool engaged = false;              // 本 tick 处于标定模式（含倒计时），正常闭环应跳过
        bool started = false;              // 本 tick 刚启动 GmcProbe
        bool finished = false;             // 本 tick 标定结束（成功或失败）
        bool success = false;              // finished && 标定写回成功
        bool abortedNotConnected = false;  // 倒计时结束时设备断开
        bool pulseRejected = false;        // 脉冲未被执行器真实执行（标定被中止）
        bool hasPulse = false;
        int requestedX = 0;
        int requestedY = 0;
        Receipt receipt{};
        GmcProbe::Fail fail = GmcProbe::Fail::kNone;
        double latencyMs = 0.0;
        double gainX = 0.0;
        double gainY = 0.0;
        double waitSeconds = 0.0;          // 倒计时剩余秒数（engaged 且未 started/finished 时有效）
    };

    // 与两轴控制器同一线程调用。frames 中所有帧按序送入 GmcProbe::OnFrame；
    // 脉冲到点时用高精度等待到目标时刻，然后通过 executor 真实驱动，
    // 只有回执与请求 counts 完全一致才 NotifyPulseSent(receipt.writeTime)。
    CalibrationStep StepCalibration(Clock::time_point now, bool deviceConnected,
                                    std::deque<Frame>& frames, const Executor& executor);

    // 倒计时中或 GmcProbe 正在运行（此时渲染线程应向适配器送标定帧）
    bool CalibrationEngaged() const noexcept
    {
        return countingDown_ || probe_.CalibrationActive();
    }
    bool CalibrationRunning() const noexcept { return probe_.CalibrationActive(); }
    bool IsCalibrated() const noexcept { return calibrated_; }
    double CalibrationLatencyMs() const noexcept { return calibratedLatencyMs_; }
    double CalibrationPpcX() const noexcept { return calibratedPpcX_; }
    double CalibrationPpcY() const noexcept { return calibratedPpcY_; }

    struct TrackingInput {
        bool validCaptureTime = false;   // 是否带来自采集/曝光时刻的 captureTime
        Clock::time_point captureTime{};
        Clock::time_point now{};
        int trackId = -1;
        // 无偏置的像素误差：目标像素 − 视场中心（Y 已按 targetYOffset 调整目标像素）
        double errorX = 0.0;
        double errorY = 0.0;
        // 期望偏置（常量，仅用户改配置时阶跃）
        double aimOffsetX = 0.0;
        double aimOffsetY = 0.0;
        double maxPixelMove = 128.0;
        int frameWidth = 1920;
        int frameHeight = 1080;
        DelayCompensator::Tuning tuning{};
    };

    enum class Status {
        Ok,
        NotCalibrated,   // 尚未完成标定，未向执行器下发任何指令
        InvalidCaptureTime,
        DuplicateCapture,
        NonFinite,
    };

    struct TrackingOutput {
        Status status = Status::Ok;
        bool feedforwardReset = false;
        bool externallyDisturbed = false;
        bool evidenceGate = false;
        int stableFrames = 0;
        double cmdX = 0.0;
        double cmdY = 0.0;
        int requestedX = 0;      // 限幅后请求执行器下发的整数 counts
        int requestedY = 0;
        Receipt receipt{};       // 执行器回执（实际执行）
        double filteredErrorX = 0.0;
        double filteredErrorY = 0.0;
        double axisLatencyXMs = 0.0;
        double axisLatencyYMs = 0.0;
        double predictionLeadX = 0.0;
        double predictionLeadY = 0.0;
        double deLaggedLeadX = 0.0;
        double deLaggedLeadY = 0.0;
        double latencyLagX = 0.0;
        double latencyLagY = 0.0;
    };

    // 正常闭环。执行器未真实执行时不会 RecordCommand。
    TrackingOutput Tick(const TrackingInput& in, const Executor& executor);

    // 目标丢失/退出闭环（热键松开、无目标、关闭控制）：SetEvidenceGate(false)+ResetFeedforward，
    // 清闭环跟踪状态；下次进入会因 trackId 不同执行轻量 Reset()。
    void MarkTargetLost();

    bool ResetFeedforwardPending() const noexcept { return false; }

private:
    void FinishCalibration(CalibrationStep& out);

    DelayCompensator axisX_;
    DelayCompensator axisY_;
    GmcProbe probe_;

    bool calibrated_ = false;
    double calibratedLatencyMs_ = 0.0;
    double calibratedPpcX_ = 0.0;
    double calibratedPpcY_ = 0.0;

    bool countingDown_ = false;
    Clock::time_point startAt_{};
    bool pulseRejected_ = false;

    int lastTrackId_ = -1;
    Clock::time_point lastCapture_{};
    bool hasPrevSample_ = false;
    double prevErrorX_ = 0.0;
    double prevErrorY_ = 0.0;
    Clock::time_point prevCapture_{};
    bool hasPrevAimOffset_ = false;
    double prevAimOffsetX_ = 0.0;
    double prevAimOffsetY_ = 0.0;
    int stableFrames_ = 0;

    bool loggedNotCalibrated_ = false;
};

const char* GimbalServoFailText(GmcProbe::Fail fail);
