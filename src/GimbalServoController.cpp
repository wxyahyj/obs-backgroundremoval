#include "GimbalServoController.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <thread>

const char* GimbalServoFailText(GmcProbe::Fail fail)
{
    switch (fail) {
    case GmcProbe::Fail::kNone: return "none";
    case GmcProbe::Fail::kFrameTooSmall: return "frame smaller than 192x192";
    case GmcProbe::Fail::kNotStill: return "scene not still";
    case GmcProbe::Fail::kPulseNotSent: return "pulse not sent";
    case GmcProbe::Fail::kTooFewRounds:
        return "too few valid rounds (no visible motion or pulse not effective)";
    case GmcProbe::Fail::kGainInconsistent: return "gain inconsistent";
    case GmcProbe::Fail::kLatencyInconsistent: return "latency inconsistent";
    case GmcProbe::Fail::kLatencyOutOfRange: return "latency out of range";
    }
    return "unknown";
}

GimbalServoController::ToggleOutcome GimbalServoController::ToggleCalibration(
    Clock::time_point now, bool deviceConnected)
{
    if (countingDown_) {
        countingDown_ = false;
        return ToggleOutcome::CancelledCountdown;
    }
    if (probe_.CalibrationActive()) {
        probe_.StopCalibration();
        pulseRejected_ = false;
        return ToggleOutcome::Stopped;
    }
    if (!deviceConnected) {
        return ToggleOutcome::AbortedNotConnected;
    }
    countingDown_ = true;
    startAt_ = now + std::chrono::seconds(5);
    pulseRejected_ = false;
    return ToggleOutcome::Scheduled;
}

void GimbalServoController::AbortCalibration()
{
    countingDown_ = false;
    pulseRejected_ = false;
    if (probe_.CalibrationActive()) {
        probe_.StopCalibration();
    }
}

void GimbalServoController::FinishCalibration(CalibrationStep& out)
{
    out.finished = true;
    out.engaged = true;

    if (pulseRejected_) {
        // GmcProbe 已被 StopCalibration 中止；不允许把"请求过但没执行"的脉冲算作已发送。
        out.success = false;
        out.pulseRejected = true;
        out.fail = GmcProbe::Fail::kPulseNotSent;
        pulseRejected_ = false;
        return;
    }

    double d = 0.0, gx = 0.0, gy = 0.0;
    if (!probe_.TakeCalibrationWriteback(d, gx, gy)) {
        out.success = false;
        out.fail = probe_.LastFail();
        return;
    }
    const bool valid = std::isfinite(d) && std::isfinite(gx) && std::isfinite(gy) &&
                       d > 0.0 && d <= 1000.0 && gx > 0.0 && gy > 0.0;
    if (!valid) {
        out.success = false;
        out.fail = GmcProbe::Fail::kGainInconsistent;
        return;
    }

    // 仅此一处（标定回填）调用 Configure。写回值原样使用，不做默认值兜底。
    axisX_.Configure({d, gx});
    axisY_.Configure({d, gy});
    calibrated_ = true;
    calibratedLatencyMs_ = d;
    calibratedPpcX_ = gx;
    calibratedPpcY_ = gy;
    loggedNotCalibrated_ = false;

    out.success = true;
    out.latencyMs = d;
    out.gainX = gx;
    out.gainY = gy;
}

GimbalServoController::CalibrationStep GimbalServoController::StepCalibration(
    Clock::time_point now, bool deviceConnected, std::deque<Frame>& frames, const Executor& executor)
{
    CalibrationStep out;
    if (countingDown_) {
        if (now < startAt_) {
            out.engaged = true;
            out.waitSeconds = std::chrono::duration<double>(startAt_ - now).count();
            return out;
        }
        countingDown_ = false;
        if (!deviceConnected) {
            out.engaged = true;
            out.finished = true;
            out.abortedNotConnected = true;
            out.fail = GmcProbe::Fail::kPulseNotSent;
            frames.clear();
            return out;
        }
        pulseRejected_ = false;
        probe_.StartCalibration(40.0, 6);
        out.started = true;
    }

    if (!probe_.CalibrationActive()) {
        // 不应到达（调用方仅在 CalibrationEngaged() 时调用）；清掉残留帧。
        frames.clear();
        return out;
    }
    out.engaged = true;

    // 按序送入所有已到达的标定帧；一帧都不丢（<192x192 由 OnFrame 自己判 kFrameTooSmall）。
    while (!frames.empty() && probe_.CalibrationActive()) {
        Frame f = std::move(frames.front());
        frames.pop_front();
        probe_.OnFrame(f.bgr.data(), f.width, f.height, f.captureTime);
    }
    if (!probe_.CalibrationActive()) {
        frames.clear();
        FinishCalibration(out);
        return out;
    }

    double px = 0.0, py = 0.0, delayUs = 0.0;
    if (probe_.PollPulse(px, py, delayUs)) {
        if (delayUs > 0.0) {
            const auto deadline = Clock::now() +
                std::chrono::microseconds(static_cast<std::int64_t>(std::llround(delayUs)));
            const auto coarse = deadline - std::chrono::milliseconds(1);
            if (coarse > Clock::now()) {
                std::this_thread::sleep_until(coarse);
            }
            while (Clock::now() < deadline) {
            }
        }
        out.hasPulse = true;
        out.requestedX = static_cast<int>(std::lround(px));
        out.requestedY = static_cast<int>(std::lround(py));
        if (out.requestedX != 0 || out.requestedY != 0) {
            if (executor) {
                out.receipt = executor(out.requestedX, out.requestedY);
            }
            // 只有执行器明确回报"请求的 counts 已真实执行"且带驱动层写入时刻，才算脉冲已发出。
            const bool accepted = out.receipt.writeTime.time_since_epoch().count() != 0 &&
                                  out.receipt.executedX == out.requestedX &&
                                  out.receipt.executedY == out.requestedY;
            if (accepted) {
                probe_.NotifyPulseSent(out.receipt.writeTime);
            } else {
                pulseRejected_ = true;
                probe_.StopCalibration();
            }
        } else {
            pulseRejected_ = true;
            probe_.StopCalibration();
        }
    }

    if (!probe_.CalibrationActive()) {
        frames.clear();
        FinishCalibration(out);
    }
    return out;
}

GimbalServoController::TrackingOutput GimbalServoController::Tick(const TrackingInput& in,
                                                                  const Executor& executor)
{
    TrackingOutput out;
    if (!calibrated_) {
        out.status = Status::NotCalibrated;
        return out;
    }

    axisX_.SetTuning(in.tuning);
    axisY_.SetTuning(in.tuning);

    // 目标切换/重捕获：只做轻量 Reset()，不 Configure（保留延迟辨识证据与历史指令记录）。
    if (in.trackId != lastTrackId_) {
        axisX_.Reset();
        axisY_.Reset();
        lastTrackId_ = in.trackId;
        lastCapture_ = {};
        hasPrevSample_ = false;
        hasPrevAimOffset_ = false;
        stableFrames_ = 0;
    }

    if (!in.validCaptureTime || in.captureTime.time_since_epoch().count() == 0) {
        out.status = Status::InvalidCaptureTime;
        return out;
    }
    if (in.captureTime == lastCapture_) {
        out.status = Status::DuplicateCapture;
        return out;
    }
    lastCapture_ = in.captureTime;

    // 基准偏置阶跃变化 → 仅清前馈。aimOffset 为常量配置值，正常不会每帧变化。
    if (hasPrevAimOffset_) {
        if (std::abs(in.aimOffsetX - prevAimOffsetX_) > 0.5 || std::abs(in.aimOffsetY - prevAimOffsetY_) > 0.5) {
            axisX_.ResetFeedforward();
            axisY_.ResetFeedforward();
            out.feedforwardReset = true;
        }
    }
    prevAimOffsetX_ = in.aimOffsetX;
    prevAimOffsetY_ = in.aimOffsetY;
    hasPrevAimOffset_ = true;

    // 证据门控：稳定跟踪且无外部剧烈扰动时才允许在线累积延迟证据。
    bool disturbed = false;
    const double frameDim = static_cast<double>(std::max(in.frameWidth, in.frameHeight));
    if (hasPrevSample_) {
        const double dtMs = std::chrono::duration<double, std::milli>(in.captureTime - prevCapture_).count();
        const double jumpPx = std::hypot(in.errorX - prevErrorX_, in.errorY - prevErrorY_);
        if (dtMs <= 0.0 || dtMs > 200.0 || jumpPx > std::max(30.0, frameDim * 0.25)) {
            disturbed = true;
            axisX_.ResetFeedforward();
            axisY_.ResetFeedforward();
            out.feedforwardReset = true;
        }
    }
    stableFrames_ = disturbed ? 0 : (stableFrames_ + 1);
    const bool fresh = in.captureTime <= in.now && (in.now - in.captureTime) < std::chrono::milliseconds(250);
    const bool trackingStable = stableFrames_ >= 2 && fresh;
    const bool gate = trackingStable && !disturbed;

    // 严格顺序：证据门限 -> 两轴 Update -> FuseLatency -> 执行器 -> RecordCommand(实际值)
    axisX_.SetEvidenceGate(gate);
    axisY_.SetEvidenceGate(gate);
    prevErrorX_ = in.errorX;
    prevErrorY_ = in.errorY;
    prevCapture_ = in.captureTime;
    hasPrevSample_ = true;

    const double cmdX = axisX_.Update(in.errorX, in.aimOffsetX, in.captureTime);
    const double cmdY = axisY_.Update(in.errorY, in.aimOffsetY, in.captureTime);
    DelayCompensator::FuseLatency(axisX_, axisY_);

    out.externallyDisturbed = disturbed;
    out.evidenceGate = gate;
    out.stableFrames = stableFrames_;
    out.cmdX = cmdX;
    out.cmdY = cmdY;

    if (!std::isfinite(cmdX) || !std::isfinite(cmdY)) {
        out.status = Status::NonFinite;
        return out;
    }

    int requestX = static_cast<int>(std::lround(cmdX));
    int requestY = static_cast<int>(std::lround(cmdY));
    // 单步饱和（counts）：按标定得到的各轴像素当量换算 maxPixelMove。
    const double maxPixelMove = std::max(1.0, in.maxPixelMove);
    const int maxStepX = std::max(1, static_cast<int>(std::lround(maxPixelMove / calibratedPpcX_)));
    const int maxStepY = std::max(1, static_cast<int>(std::lround(maxPixelMove / calibratedPpcY_)));
    requestX = std::clamp(requestX, -maxStepX, maxStepX);
    requestY = std::clamp(requestY, -maxStepY, maxStepY);
    out.requestedX = requestX;
    out.requestedY = requestY;

    if (requestX != 0 || requestY != 0) {
        if (executor) {
            out.receipt = executor(requestX, requestY);
        }
        const bool timeValid = out.receipt.writeTime.time_since_epoch().count() != 0;
        // 只回报执行器实际消耗的 counts；部分执行/饱和只记录真实值，绝不把请求值当实际值。
        if (timeValid && out.receipt.executedX != 0) {
            axisX_.RecordCommand(static_cast<double>(out.receipt.executedX), out.receipt.writeTime);
        }
        if (timeValid && out.receipt.executedY != 0) {
            axisY_.RecordCommand(static_cast<double>(out.receipt.executedY), out.receipt.writeTime);
        }
    }

    out.filteredErrorX = axisX_.FilteredErrorPx();
    out.filteredErrorY = axisY_.FilteredErrorPx();
    out.axisLatencyXMs = axisX_.LatencyMs();
    out.axisLatencyYMs = axisY_.LatencyMs();
    out.predictionLeadX = axisX_.PredictionLeadPx();
    out.predictionLeadY = axisY_.PredictionLeadPx();
    out.deLaggedLeadX = axisX_.DeLaggedLeadPx();
    out.deLaggedLeadY = axisY_.DeLaggedLeadPx();
    out.latencyLagX = axisX_.LatencyLagPx();
    out.latencyLagY = axisY_.LatencyLagPx();
    out.status = Status::Ok;
    return out;
}

void GimbalServoController::MarkTargetLost()
{
    axisX_.SetEvidenceGate(false);
    axisY_.SetEvidenceGate(false);
    axisX_.ResetFeedforward();
    axisY_.ResetFeedforward();
    lastTrackId_ = -1;
    lastCapture_ = {};
    hasPrevSample_ = false;
    hasPrevAimOffset_ = false;
    stableFrames_ = 0;
}
