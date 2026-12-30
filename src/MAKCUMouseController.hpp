#ifndef MAKCU_MOUSE_CONTROLLER_HPP
#define MAKCU_MOUSE_CONTROLLER_HPP

#ifdef _WIN32

#include "AbstractMouseController.hpp"
#include <atomic>
#include <string>

#include "makcu/include/makcu.h"

/**
 * MAKCU 硬件鼠标控制器 (SDK 版).
 *
 * 双机拓扑: MAKCU 鼠标直通孔插主机 (玩家操作), 电脑口插辅机 (OBS+插件).
 * 固件旁路监控主机鼠标按键并经串口上报, 辅机 SDK 收到按键回调
 * (enableButtonMonitoring + setMouseButtonCallback), 热键不再依赖本机 GetAsyncKeyState.
 */
class MAKCUMouseController : public AbstractMouseController {
private:
    makcu::Device device_;
    std::atomic<bool> connected_{false};
    std::string portName;
    int baudRate;

    // 主机鼠标按键状态: LEFT RIGHT MIDDLE SIDE1 SIDE2 (SDK 回调更新)
    std::atomic<bool> buttonStates_[5];
    int moveCount_ = 0;     // 成功发送计数 (诊断日志采样)
    int moveFailCount_ = 0; // 发送失败/未连接计数

    void onButtonCallback(makcu::MouseButton button, bool pressed);

public:
    MAKCUMouseController();
    MAKCUMouseController(const std::string& port, int baud = 115200);
    ~MAKCUMouseController();

    ControllerType getControllerType() const override { return ControllerType::MAKCU; }

    bool isConnected() const { return connected_.load(std::memory_order_acquire); }
    bool isDeviceConnected() const override { return isConnected(); }
    bool testCommunication();

    // 真实移动测试: 发送一串"画Z字"位移并统计成功/失败帧数。
    // 比单纯查版本更有说服力 —— 能确认固件真的在执行指令, 而不只是串口通。
    struct MoveTestResult {
        bool        connected   = false;   // 串口是否连上
        bool        versionOk   = false;   // 固件是否有响应(版本号非空)
        std::string port;
        int         baudRate    = 0;
        std::string version;                // 固件版本
        int         sentFrames  = 0;        // 发出的移动帧数
        int         okFrames    = 0;        // 设备确认成功的帧数
        int         failFrames  = 0;        // 发送失败或无回执
        uint16_t    vid         = 0;
        uint16_t    pid         = 0;
        std::string description;
    };

    // 采集设备信息 + 跑一次真实移动测试。
    // 复用已建立的连接; 未连接时返回 connected=false 而不新建连接。
    MoveTestResult runMoveTest();

    // 列出系统当前可见的 MAKCU 设备(供 UI 下拉选择, 避免用户手填 COM 口)
    static std::vector<std::string> listAvailablePorts();

protected:
    void moveMouse(int dx, int dy) override;
    GimbalServoController::Receipt executeServoCounts(int dx, int dy) override;
    void performClickDown() override;
    void performClickUp() override;
    bool checkFiring() override;
    bool isPhysicalButtonPressed(int vk) override;

    const char* getLogPrefix() const override { return "MAKCU"; }
};

#endif

#endif
