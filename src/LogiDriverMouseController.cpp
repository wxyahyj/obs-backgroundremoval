#ifdef _WIN32

#include "LogiDriverMouseController.hpp"
#include "logi_driver.h"
#include <obs-module.h>
#include <plugin-support.h>

#define NOMINMAX
#include <windows.h>

LogiDriverMouseController::LogiDriverMouseController(int type)
    : AbstractMouseController()
    , driverType(type)
    , deviceConnected(false)
{
    logi_driver_acquire();
    if (device_open2(type)) {
        deviceConnected = true;
        obs_log(LOG_INFO, "[LogiDriver] 连接成功，驱动类型: %d", get_driver_type());
    } else {
        obs_log(LOG_WARNING, "[LogiDriver] 连接失败，驱动子类型: %d", type);
    }
}

LogiDriverMouseController::~LogiDriverMouseController()
{
    device_close();
    logi_driver_release();
}

bool LogiDriverMouseController::ensureConnected()
{
    if (deviceConnected) return true;
    if (device_open2(driverType)) {
        deviceConnected = true;
        obs_log(LOG_INFO, "[LogiDriver] 重连成功，驱动类型: %d", get_driver_type());
        return true;
    }
    obs_log(LOG_WARNING, "[LogiDriver] 重连失败，驱动子类型: %d", driverType);
    return false;
}

void LogiDriverMouseController::moveMouse(int dx, int dy)
{
    if (!ensureConnected()) return;
    if (!moveR(dx, dy)) {
        obs_log(LOG_WARNING, "[LogiDriver] moveR 调用失败，标记设备断开");
        deviceConnected = false;
    }
}

GimbalServoController::Receipt LogiDriverMouseController::executeServoCounts(int dx, int dy)
{
    GimbalServoController::Receipt receipt;
    if (dx == 0 && dy == 0) {
        return receipt;
    }
    if (!ensureConnected()) {
        return receipt;
    }
    // 单条 HID 报告的实际可执行范围：LGS 为 ±127，其余驱动为 ±32767。
    // 超出部分不拆分，按本帧真实写入的饱和值回报，余量留给后续 tick 重新计算。
    // logi_driver.cpp 内部 DRIVER_TYPE_LGS == 1，与 clamp_max() 保持一致。
    const int maxv = (get_driver_type() == 1) ? 127 : 32767;
    const int ex = dx > maxv ? maxv : (dx < -maxv ? -maxv : dx);
    const int ey = dy > maxv ? maxv : (dy < -maxv ? -maxv : dy);
    if (ex == 0 && ey == 0) {
        return receipt;
    }
    const bool ok = moveR(ex, ey) != 0;
    const auto writeTime = GimbalServoController::Clock::now();
    if (ok) {
        receipt.executedX = ex;
        receipt.executedY = ey;
        receipt.writeTime = writeTime;
    } else {
        deviceConnected = false;
        obs_log(LOG_WARNING, "[LogiDriver] servo moveR failed (req %d,%d; sat %d,%d)", dx, dy, ex, ey);
    }
    return receipt;
}

void LogiDriverMouseController::performClickDown()
{
    if (!ensureConnected()) return;
    if (!mouse_down(1)) {
        obs_log(LOG_WARNING, "[LogiDriver] mouse_down 调用失败，标记设备断开");
        deviceConnected = false;
    }
}

void LogiDriverMouseController::performClickUp()
{
    if (!ensureConnected()) return;
    if (!mouse_up(1)) {
        obs_log(LOG_WARNING, "[LogiDriver] mouse_up 调用失败，标记设备断开");
        deviceConnected = false;
    }
}

bool LogiDriverMouseController::checkFiring()
{
    return (GetAsyncKeyState(VK_LBUTTON) & 0x8000) != 0;
}

#endif
