#ifndef MOUSE_CONTROLLER_HPP
#define MOUSE_CONTROLLER_HPP

#ifdef _WIN32

#include "AbstractMouseController.hpp"
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

class MouseController : public AbstractMouseController {
public:
    MouseController();
    ~MouseController();

    ControllerType getControllerType() const override { return ControllerType::WindowsAPI; }
    void updateConfig(const MouseControllerConfig& config) override;

protected:
    void moveMouse(int dx, int dy) override;
    GimbalServoController::Receipt executeServoCounts(int dx, int dy) override;
    void performClickDown() override;
    void performClickUp() override;
    bool checkFiring() override;
    
    const char* getLogPrefix() const override { return ""; }

private:
    // WindowsAPI 后端专用：SendInput 合并节流发送器。
    // 165Hz 视频线程逐帧注入相对位移会被系统输入队列/前台低级钩子串行处理，
    // 注入事件一多就把用户自己的键鼠事件挤到后面（表现为按键被推迟、鼠标松开滞后）。
    // 这里把位移在队列尾部合并成一次事件，并由独立线程以固定节流间隔批量下发，
    // 既压低注入事件频率，也避免 SendInput 阻塞 OBS 视频线程。
    struct PendingEvent {
        unsigned long flags;
        int dx;
        int dy;
        bool isMove;
    };

    void senderLoop();
    void enqueueClick(unsigned long flags);
    static void sendBatch(const std::deque<PendingEvent>& events);

    int screenWidth_ = 1920;
    int screenHeight_ = 1080;
    static constexpr int kSendIntervalMs = 16; // ≈60Hz，上限一次批量 SendInput
    std::mutex sendMutex_;
    std::condition_variable sendCv_;
    std::thread sendThread_;
    bool sendStop_ = false;
    std::deque<PendingEvent> pending_;
};

#endif

#endif
