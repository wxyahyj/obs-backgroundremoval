#ifdef _WIN32

#include "MouseControllerFactory.hpp"
#include <obs-module.h>
#include <plugin-support.h>

std::unique_ptr<MouseControllerInterface> MouseControllerFactory::createController(ControllerType type, const std::string& makcuPort, int makcuBaudRate, int logiDriverType)
{
    obs_log(LOG_INFO, "[ControllerFactory] create type=%d port=%s baud=%d logiType=%d",
            (int)type, makcuPort.c_str(), makcuBaudRate, logiDriverType);

    switch (type) {
        case ControllerType::MAKCU:
            return std::make_unique<MAKCUMouseController>(makcuPort, makcuBaudRate);
        case ControllerType::GvInput:
            return std::make_unique<GvInputMouseController>();
        case ControllerType::TencInput:
            return std::make_unique<TencInputMouseController>();
        case ControllerType::NtUserSendInput:
            return std::make_unique<NtUserSendInputMouseController>();
        case ControllerType::NtUserInjectMouse:
            return std::make_unique<NtUserInjectMouseController>();
        case ControllerType::NtUserInjectPointer:
            return std::make_unique<NtUserInjectPointerController>();
        case ControllerType::LogiDriver:
            return std::make_unique<LogiDriverMouseController>(logiDriverType);
        case ControllerType::WindowsAPI:
        default:
            return std::make_unique<MouseController>();
    }
}

#endif
