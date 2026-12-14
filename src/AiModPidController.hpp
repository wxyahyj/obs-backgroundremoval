#ifndef AIMOD_PID_CONTROLLER_HPP
#define AIMOD_PID_CONTROLLER_HPP

// ============================================================================
// AiModPidController — AiMod 的 P_PID 控制器完整移植 (2026-08-12)
//
// 来源: E:\obs-heji\新建文件夹\AiMod\pid.cpp (由 pid_x64.lib 反汇编重构)
// 行为: 双卡尔曼平滑 + atan2 限幅 + kp/ki 积分自适应 + 误差突变清状态,
//       与 AiMod pid.cpp 逐指令对齐 (round1 ×100/100 截断、存储次序一致)
//
// 用法 (与 AiMod AiMod.cpp 完全一致):
//   AiModPidController pid;
//   pid.setName("Device");
//   pid.init(kp, ki, kd, predict, rate);       // 必须 name==fixedId 才生效
//   pid.setBase(kiMode, kpLimit, kiLimit, kdLimit, limit, kiRate, kiDeadband);
//   double out = pid.update(error);            // 每帧调用
//   pid.reset();                               // 目标丢失时
// ============================================================================

#include <string>
#include <cmath>

namespace ya {

// 标量卡尔曼滤波器 (pid.cpp 内嵌版)
class AiModKalmanFilter {
public:
    double kf_q;  // 过程噪声
    double kf_r;  // 测量噪声
    double kf_x;  // 状态
    double kf_p;  // 协方差

    AiModKalmanFilter(double q, double r, double x0)
        : kf_q(q), kf_r(r), kf_x(x0), kf_p(1.0) {}

    void init(double q) { kf_q = q; }

    double update(double z) {
        double p = kf_p + kf_q;
        double k = p / (p + kf_r);
        kf_x += (z - kf_x) * k;
        kf_p = p * (1.0 - k);
        return kf_x;
    }

    void reset() { kf_x = 0.0; kf_p = 0.0; }
};

// P_PID 主控制器 (AiMod pid.cpp 完整移植)
class AiModPidController {
public:
    // ---- PID 核心 ----
    double kp = 0.0;
    double ki = 0.0;
    double kd = 0.0;
    double maxLimit = 0.0;     // atan2 分母, 固定 10000.0 (仅 init 写)
    double kpLimit = 0.0;      // P 限幅 (setBase 参数2; init 默认 9000)
    double kiLimit = 0.0;      // I 限幅 (setBase 参数3; init 默认 1000)
    double kdLimit = 0.0;      // D 限幅 (setBase 参数4; init 默认 9000)
    double limit = 0.0;        // 总输出限幅 (setBase 参数5; init 默认 0)
    double predict = 0.0;      // init 参数4 → 输出速度倍率
    double kiDeadband = 0.0;   // I 输出死区 (setBase 参数7; init 默认 0.3)
    int kiMode = 0;            // 0/1 I 模式; 其它关闭
    double lastOut = 0.0;      // 上次总输出
    // ---- 诊断快照(最近一次 update 的中间量, 只读不改逻辑) ----
    double dbgPterm = 0.0, dbgIterm = 0.0, dbgDterm = 0.0;
    double dbgTotal = 0.0, dbgOut2 = 0.0, dbgDError = 0.0;
    double iacc = 0.0;         // I 累加器 (kiMode==0 叠加)
    double iaccMirror = 0.0;   // update 尾部镜像
    double prevError = 0.0;    // 上次误差
    double prevMove = 0.0;     // 上次输出 (滤波/平滑输入)

    // ---- 名称 ----
    std::string name;          // 设备码
    std::string fixedId;       // 固定 id "1458679219"

    // ---- 积分平滑 ----
    double kpIntegral = 0.0;   // kp 积分 [0,1]
    double kpThreshold = 1920.0;
    double rate = 0.03;        // init 参数5 (kp 积分速率, 默认 0.03)
    double kiIntegral = 0.0;   // ki 积分 [0,1]
    double kiThreshold = 50.0;
    double kiRate = 0.025;     // ki 积分速率

    // ---- 双卡尔曼滤波 ----
    AiModKalmanFilter kf1{1.0, 1.0, 0.0};
    AiModKalmanFilter kf2{1.0, 1.0, 0.0};

    AiModPidController() {
        kpThreshold = 1920.0;
        rate = 0.03;
        kiThreshold = 50.0;
        kiRate = 0.025;
    }

    // ---- 两位小数舍入 ----
    static double round1(double v) { return std::round(v * 100.0) / 100.0; }
    static double clamp01(double v) {
        if (v < 0.0) return 0.0;
        if (v > 1.0) return 1.0;
        return v;
    }

    // ---- 名称 ----
    void InitializeName(const char* deviceCode) {
        name = deviceCode;
        fixedId = "1458679219";
    }

    // ---- 初始化 (守卫: 仅 name == fixedId 时写入) ----
    bool init(double kp_, double ki_, double kd_, double predict_, double rate_) {
        if (name == fixedId) {
            maxLimit = 10000.0;
            kpLimit = 9000.0;
            kiLimit = 1000.0;
            kdLimit = 9000.0;
            limit = 0.0;
            kiDeadband = 0.3;
            kf1.init(0.1);
            kf2.init(0.1);
            kp = kp_;
            ki = ki_;
            kd = kd_;
            predict = predict_;
            rate = rate_;
            kiMode = 1;
        }
        return true;
    }

    // ---- 基础配置 ----
    void setBase(int kiMode_, double kpLimit_, double kiLimit_, double kdLimit_,
                 double limit_, double kf1Q_, double kiDeadband_) {
        kpLimit = kpLimit_;
        kiLimit = kiLimit_;
        kdLimit = kdLimit_;
        limit = limit_;
        kf1.kf_q = kf1Q_;
        kiDeadband = kiDeadband_;
        kiMode = kiMode_;
    }

    // ---- 主更新 ----
    double update(double error) {
        // 误差死区 0.3 (硬编码)
        if (std::fabs(error) < 0.3) error = 0.0;

        double dError = error - prevError;

        // 目标突变 (>30) → 状态全清
        if (std::fabs(dError) > 30.0) {
            kpIntegral = 0.0;
            kiIntegral = 0.0;
            lastOut = 0.0;
            prevError = 0.0;
            iacc = 0.0;
            prevMove = 0.0;
            kf1.kf_p = 0.0; kf1.kf_x = 0.0;
            kf2.kf_p = 0.0; kf2.kf_x = 0.0;
        }

        // ki 积分
        {
            double i = kiIntegral;
            double a = std::fabs(error);
            if (kiThreshold > a)
                i += (1.0 - a / kiThreshold - i) * kiRate;
            else
                i += (kiThreshold / a * i - i) * 0.1;
            kiIntegral = clamp01(i);
        }
        // kp 积分
        {
            double i = kpIntegral;
            double a = std::fabs(error);
            if (kpThreshold > a)
                i += (1.0 - a / kpThreshold - i) * rate;
            else
                i += (kpThreshold / a * i - i) * 0.1;
            kpIntegral = clamp01(i);
        }

        // 移动量 = round1(dError + prevMove), 卡尔曼滤波1
        double move = round1(dError + prevMove);
        kf1.update(move);

        // 滤波2 观测 z2
        double z2;
        if (std::fabs(error) < 1.0 && std::fabs(dError) < 0.1)
            z2 = round1(prevMove * 0.5 + dError);
        else
            z2 = round1(kf1.kf_x);
        kf2.update(z2);

        double out = round1(kf2.kf_x);
        if (std::fabs(out) <= 0.5) out = 0.0;   // 输出死区 0.5
        out *= predict;                         // 速度倍率
        out *= kiIntegral;                      // ki 积分调制

        if (kiLimit != 0.0)                     // I 限幅: atan2 压缩
            out = round1(std::atan2(out, maxLimit) * (maxLimit - kiLimit * 0.1));

        // ---- I 项 / kiMode ----
        double iterm = 0.0;
        if (kiMode == 0) iacc += out;
        if (kiMode == 0 || kiMode == 1) {
            double i = error * ki * kiIntegral + iacc;
            iacc = i;
            if (kiLimit != 0.0)
                i = round1(std::atan2(i, maxLimit) * (maxLimit - kiLimit));
            iterm = i + out;
            if (std::fabs(iterm) <= kiDeadband) iterm = 0.0;
        }

        // ---- P 项 ----
        double pterm = round1(error * kp);
        if (kpLimit != 0.0)
            pterm = round1(std::atan2(pterm, maxLimit) * (maxLimit - kpLimit));

        // ---- D 项 ----
        double dterm = round1((error - prevError) * kd);
        if (kdLimit != 0.0)
            dterm = round1(std::atan2(dterm, maxLimit) * (maxLimit - kdLimit));

        // ---- 合计 (P+I)+D ----
        double total = round1((pterm + iterm) + dterm);
        if (limit != 0.0)
            total = round1(std::atan2(total, maxLimit) * (maxLimit - limit));

        double out2 = round1(total * kpIntegral);   // kp 积分调制

        // 诊断快照: 供上层日志打印, 判断"参数改了但输出不变"卡在哪一级
        dbgPterm = pterm; dbgIterm = iterm; dbgDterm = dterm;
        dbgTotal = total; dbgOut2 = out2; dbgDError = dError;

        iaccMirror = iacc;
        prevError = error;
        lastOut = out2;
        prevMove = out2;
        return out2;
    }

    // ---- 重置 ----
    void reset() {
        kpIntegral = 0.0;
        kiIntegral = 0.0;
        lastOut = 0.0;
        prevError = 0.0;
        iacc = 0.0;
        prevMove = 0.0;
        kf1.kf_p = 0.0; kf1.kf_x = 0.0;
        kf2.kf_p = 0.0; kf2.kf_x = 0.0;
    }

    // ---- 动态更新参数 (守卫: 仅 name == fixedId) ----
    void updateParams(double kp_, double ki_, double kd_, double predict_, double rate_) {
        if (name == fixedId) {
            kp = kp_;
            ki = ki_;
            kd = kd_;
            predict = predict_;
            rate = rate_;
        }
    }
};

} // namespace ya

#endif // AIMOD_PID_CONTROLLER_HPP
