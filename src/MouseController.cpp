#ifdef _WIN32

#include "MouseController.hpp"
#include <obs-module.h>
#include <plugin-support.h>

#define NOMINMAX
#include <windowsx.h>
#include <chrono>
#include <vector>

MouseController::MouseController()
    : AbstractMouseController()
{
    sendThread_ = std::thread(&MouseController::senderLoop, this);
}

MouseController::~MouseController()
{
    {
        std::lock_guard<std::mutex> lock(sendMutex_);
        sendStop_ = true;
    }
    sendCv_.notify_all();
    if (sendThread_.joinable()) {
        sendThread_.join();
    }
}

void MouseController::updateConfig(const MouseControllerConfig& config)
{
    AbstractMouseController::updateConfig(config);
    screenWidth_ = config.screenWidth > 0 ? config.screenWidth : GetSystemMetrics(SM_CXSCREEN);
    screenHeight_ = config.screenHeight > 0 ? config.screenHeight : GetSystemMetrics(SM_CYSCREEN);
}

void MouseController::moveMouse(int dx, int dy)
{
    if (dx == 0 && dy == 0) {
        return;
    }
    // 延迟补偿伺服/GmcProbe 标定要求 RecordCommand 的 sendTime 就是实际下发时刻，
    // 这条路径保持同步直发；其余算法走下面的合并节流通道。
    if (config.algorithmType == AlgorithmType::DelayCompensator) {
        INPUT input = {};
        input.type = INPUT_MOUSE;
        input.mi.dx = dx;
        input.mi.dy = dy;
        input.mi.dwFlags = MOUSEEVENTF_MOVE;
        input.mi.time = 0;
        input.mi.dwExtraInfo = 0;
        SendInput(1, &input, sizeof(INPUT));
        return;
    }
    std::lock_guard<std::mutex> lock(sendMutex_);
    if (!pending_.empty() && pending_.back().isMove) {
        pending_.back().dx += dx;
        pending_.back().dy += dy;
        if (pending_.back().dx == 0 && pending_.back().dy == 0) {
            pending_.pop_back();
        }
    } else {
        pending_.push_back(PendingEvent{MOUSEEVENTF_MOVE, dx, dy, true});
    }
    sendCv_.notify_all();
}

GimbalServoController::Receipt MouseController::executeServoCounts(int dx, int dy)
{
    GimbalServoController::Receipt receipt;
    if (dx == 0 && dy == 0) {
        return receipt;
    }
    INPUT input = {};
    input.type = INPUT_MOUSE;
    input.mi.dx = dx;
    input.mi.dy = dy;
    input.mi.dwFlags = MOUSEEVENTF_MOVE;
    input.mi.time = 0;
    input.mi.dwExtraInfo = 0;
    // 同步真实下发：只有 SendInput 确认接收了这一条事件才回报实际 counts；
    // 时间戳取驱动层接收返回的时刻（该路径没有更底层的硬件写入回执）。
    const UINT sent = SendInput(1, &input, sizeof(INPUT));
    if (sent == 1) {
        receipt.executedX = dx;
        receipt.executedY = dy;
        receipt.writeTime = GimbalServoController::Clock::now();
    } else {
        static std::chrono::steady_clock::time_point lastFailLog{};
        const auto now = std::chrono::steady_clock::now();
        if (now - lastFailLog >= std::chrono::seconds(1)) {
            lastFailLog = now;
            obs_log(LOG_ERROR, "[DelayServo] WindowsAPI SendInput failed (err=%lu); no counts recorded",
                    GetLastError());
        }
    }
    return receipt;
}

void MouseController::performClickDown()
{
    enqueueClick(MOUSEEVENTF_LEFTDOWN);
}

void MouseController::performClickUp()
{
    enqueueClick(MOUSEEVENTF_LEFTUP);
}

void MouseController::enqueueClick(unsigned long flags)
{
    std::lock_guard<std::mutex> lock(sendMutex_);
    pending_.push_back(PendingEvent{flags, 0, 0, false});
    sendCv_.notify_all();
}

void MouseController::sendBatch(const std::deque<PendingEvent>& events)
{
    if (events.empty()) {
        return;
    }
    std::vector<INPUT> inputs;
    inputs.reserve(events.size());
    for (const auto& ev : events) {
        INPUT input = {};
        input.type = INPUT_MOUSE;
        input.mi.dx = ev.dx;
        input.mi.dy = ev.dy;
        input.mi.dwFlags = ev.flags;
        input.mi.time = 0;
        input.mi.dwExtraInfo = 0;
        inputs.push_back(input);
    }
    SendInput(static_cast<UINT>(inputs.size()), inputs.data(), sizeof(INPUT));
}

void MouseController::senderLoop()
{
    using Clock = std::chrono::steady_clock;
    auto nextDue = Clock::now();
    std::unique_lock<std::mutex> lock(sendMutex_);
    for (;;) {
        if (pending_.empty() && !sendStop_) {
            sendCv_.wait(lock, [this] { return sendStop_ || !pending_.empty(); });
        }
        if (sendStop_) {
            break;
        }
        if (Clock::now() < nextDue) {
            sendCv_.wait_until(lock, nextDue, [this] { return sendStop_; });
            if (sendStop_) {
                break;
            }
            if (pending_.empty()) {
                continue;
            }
        }
        std::deque<PendingEvent> batch;
        batch.swap(pending_);
        lock.unlock();
        sendBatch(batch);
        nextDue = Clock::now() + std::chrono::milliseconds(kSendIntervalMs);
        lock.lock();
    }
    // 退出前把残留事件（尤其是可能挂起的左键抬起）发完
    std::deque<PendingEvent> rest;
    rest.swap(pending_);
    lock.unlock();
    sendBatch(rest);
}

bool MouseController::checkFiring()
{
    return (GetAsyncKeyState(VK_LBUTTON) & 0x8000) != 0;
}

#endif
