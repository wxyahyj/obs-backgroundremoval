#ifndef MOUSE_CONTROLLER_INTERFACE_HPP
#define MOUSE_CONTROLLER_INTERFACE_HPP

#include <vector>
#include <string>
#include <functional>
#include <chrono>
#include <cstdint>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif
#include "models/Detection.h"

enum class ControllerType {
    WindowsAPI,
    MAKCU,
    LogiDriver,
    GvInput,
    TencInput,
    NtUserSendInput,
    NtUserInjectMouse,
    NtUserInjectPointer
};


// 算法类型。与独立版(YoloAim)对齐 —— 只保留两个控制器：
//  - AdvancedPID: 动态P增益 + 自适应D + 卡尔曼输出级联
//  - AiModPID:    双卡尔曼 + atan2 限幅 + kp/ki 积分自适应(参数复用 external_* 组)
// 旧的 ExternalPID(mpid) 已随独立版精简一并移除(2026-10-06)。
// 注意: 读配置时旧值 0/1 会被归一到 AdaptivePID, 见 yolo-detector-filter.cpp。
enum class AlgorithmType {
    AdvancedPID = 0,  // 0: 高级PID（动态P增益+自适应D+卡尔曼输出级联）
    AiModPID    = 1,  // 1: AiMod PID（双卡尔曼+atan2限幅+kp/ki积分自适应）
    DelayCompensator = 2 // 2: 云台视觉伺服（两轴独立 DelayCompensator 闭环）
};

// PID闁轰胶澧楀畵渚€宕堕悙鍓佹闁告垼濮ら弳鐔虹尵鐠囪尙鈧?
struct PidDebugData {
    // === 闁糕晞娅ｉ、鍛村极閻楀牆绁?===
    float errorX = 0;
    float errorY = 0;
    float outputX = 0;
    float outputY = 0;
    float targetX = 0;
    float targetY = 0;
    float targetVelocityX = 0;
    float targetVelocityY = 0;
    float currentKp = 0;
    float currentKi = 0;
    float currentKd = 0;

    // === P/I/D 闁告帒妫濋妴宥嗘綇閹惧啿姣?===
    float pTermX = 0;
    float pTermY = 0;
    float iTermX = 0;
    float iTermY = 0;
    float dTermX = 0;
    float dTermY = 0;

    // === 缂佸鍨伴崹搴ㄥ磻閵夈儲鍊ｉ柣妯垮煐閳?===
    float integralAbsX = 0;
    float integralAbsY = 0;
    float integralLimitX = 1.0f;
    float integralLimitY = 1.0f;
    float integralRatioX = 0;
    float integralRatioY = 0;

    // === 闁硅矇鍐ㄧ厬婵☆垪鈧磭纭€闁煎浜滄慨鈺冩嫚婵犲啯鐒?===
    int controlMode = 0;   // 0=IDLE 1=TRACKING 2=LOCKED 3=I_SATURATION 4=OSCILLATING 5=PREDICTING
    int algorithmType = 0; // 0=AdvancedPID 1=AiModPID

// === 濡増绻傞ˇ鑽ゆ嫚婵犲啯鐒藉ǎ鍥ｅ墲娴?===
    bool isFiring = false;
    float smoothingFactorX = 0;
    float smoothingFactorY = 0;

    // === 闁哄啫鐖煎Λ鍧楀箣缁涘湱绀勯柣顫妺缁妺缁剟宕㈤崱妤€钑夐悹浣规緲缂嶅秹鏁?===
    std::chrono::steady_clock::time_point timestamp;
};
using PidDataCallback = std::function<void(const PidDebugData&)>;

struct MouseControllerConfig {
    bool enableMouseControl = false;
    int hotkeyVirtualKey = 0;
    int fovRadiusPixels = 100;
    float sourceCanvasPosX = 0.0f;
    float sourceCanvasPosY = 0.0f;
    float sourceCanvasScaleX = 1.0f;
    float sourceCanvasScaleY = 1.0f;
    int sourceWidth = 1920;
    int sourceHeight = 1080;
    int inferenceFrameWidth = 0;
    int inferenceFrameHeight = 0;
    int cropOffsetX = 0;
    int cropOffsetY = 0;
    int screenOffsetX = 0;
    int screenOffsetY = 0;
    int screenWidth = 0;
    int screenHeight = 0;
    
    // 缂佺姵顨嗙涵鍫曟焻婢跺顏?
    AlgorithmType algorithmType = AlgorithmType::AdvancedPID;
    
    // 濡ゅ倹顭囨鍢滻D闁告瑥鍊归弳鐔兼晬閸垻缈辩紒鐘亾闁绘鐗炵槐?
    float maxPixelMove = 128.0f;
    // === 高级PID(AdvancedPID)专属参数 ===
    float pidPMin = 0.15f;               // P增益下限(远距离)
    float pidPMax = 0.6f;                // P增益上限(近距离)
    float pidPSlope = 1.0f;              // 距离-P增益曲线斜率
    float pidD = 0.007f;                 // 微分系数
    float pidI = 0.01f;                  // 积分系数
    float derivativeFilterAlpha = 0.2f;  // D项滤波系数
    float adaptivePGainRate = 0.03f;     // 动态P增益变化率
    float dTermScale = 0.3f;             // D项缩放因子
    float integralLimit = 100.0f;        // 积分限幅
    float integralRate = 1.0f;           // 积分速率
    float pGainRampInitialScale = 0.6f;  // 锁定瞬间P增益初始缩放
    float pGainRampDuration = 0.5f;      // P增益渐入时长(秒)

    float deadZonePixels = 5.0f;
    float targetYOffset = 0.0f;
    // 濡ゅ倹顭囨鍢滻D闁告瑯鍨甸惃鐔煎矗閸屾稒娈堕柨娑樼墕椤曨喗鎯旈弬鍓х懇濞戞挻鐡岻D闁汇劌鍩edict闁告粌顔慳te闁?
    // 婵炲鐓夌槐浼存嚊椤忓牃鍋撻崒姘卞畨濠⒀呭仧濞夘參濡存担绋垮耿閻忓繑姊瑰ù鏍ь煥閵堝棗鐨鹃柕鍡曟祰閻戯箓宕ｅΟ娲绘⒕婵?30闁稿秴绻掔粈?闁靛棔娴囬拏瀣⒔閹邦剛鐣?atan2)濠殿喖顑囩划鎾诲触椤栨粍鏆忛柨娑樿嫰閸庢碍绋夐幘鑼懝PID濞戞挴鍋撻柡宥囨焿閸ゆ粓宕濋妸銊х閻?
    
    ControllerType controllerType = ControllerType::WindowsAPI;
    std::string makcuPort;
    int makcuBaudRate = 115200;
    int logiDriverType = 0;  // LogiDriver閻庢稒鍔楃悮顐﹀垂鐎ｅ墎绐?=闁煎浜滄慨? 1=GHUB, 2=LGS, 3=Razer
    int yUnlockDelayMs = 300;
    bool yUnlockEnabled = false;
    bool autoTriggerEnabled = false;
    int autoTriggerRadius = 5;
    int autoTriggerCooldownMs = 200;
    int autoTriggerFireDelay = 0;
    int autoTriggerFireDuration = 50;
    int autoTriggerInterval = 50;
    bool autoTriggerDelayRandomEnabled = false;
    int autoTriggerDelayRandomMin = 0;
    int autoTriggerDelayRandomMax = 0;
    bool autoTriggerDurationRandomEnabled = false;
    int autoTriggerDurationRandomMin = 0;
    int autoTriggerDurationRandomMax = 0;
    int autoTriggerMoveCompensation = 0;
    int targetSwitchDelayMs = 500;
    float targetSwitchTolerance = 0.15f;
    // DerivativePredictor配置
    bool useDerivativePredictor = false; // 默认关，避免与 Smith/AdaptivePID 叠加
    float predictionWeightX = 0.5f;
    float predictionWeightY = 0.1f;
    float maxPredictionTime = 0.1f;
    float mouseLatencyMs = 15.0f;      // 执行延迟估计：鼠标输出→游戏响应→画面反馈
    float maxPredictionPixels = 30.0f; // 预测提前量像素限幅（防误检/速度爆炸）

    // Smith预估器（纯滞后补偿控制）
    bool smithPredictorEnabled = false;
    float smithModelGain = 1.0f;
    float smithModelTau = 0.02f;
    bool smithAutoTau = true;

    // IMM交互多模型滤波器（陈金广《目标跟踪系统中的滤波方法》）
    bool immFilterEnabled = false;
    float immProcessNoisePos = 0.1f;
    float immProcessNoiseVel = 0.5f;
    float immProcessNoiseAcc = 1.0f;
    float immProcessNoiseTurn = 0.1f;
    float immMeasurementNoiseX = 1.0f;
    float immMeasurementNoiseY = 1.0f;
    int immActiveModels = 3;

    // 变分贝叶斯鲁棒滤波器（VB-AKF，Särkkä & Nummenmaa 2009）
    // 测量噪声 R 在线估计（逆Gamma先验+定点迭代），含野值抑制。替代 DerivativePredictor/IMM
    bool useVbFilter = false;
    float vbProcessNoisePos = 0.1f;
    float vbProcessNoiseVel = 0.5f;
    float vbMeasurementNoiseX = 1.0f;
    float vbMeasurementNoiseY = 1.0f;
    float vbNu0 = 5.0f;             // 逆Gamma先验自由度
    float vbRho = 0.97f;            // 遗忘因子
    int vbIterations = 5;           // 变分迭代次数
    float vbOutlierGate = 4.0f;     // 野值门限(σ倍数)，0=关

    // OneEuro 误差滤波（压检测/关联抖动，快移时自动提高截止频率）
    bool useOneEuroFilter = false;
    float oneEuroMinCutoff = 1.0f;
    float oneEuroBeta = 0.007f;
    float oneEuroDCutoff = 1.0f;

    // 自适应PID控制器（位置式+自适应积分增益+积分死区+双重抗饱和）
    float adaptivePidKp = 1.0f;                    // 比例增益
    float adaptivePidKi = 0.1f;                    // 积分增益
    float adaptivePidKd = 0.05f;                   // 微分增益
    float adaptivePidDeadZone = 0.3f;              // 输入死区阈值
    float adaptivePidIntegralLimit = 100.0f;       // 积分限幅
    float adaptivePidIntegralDeadzone = 1.0f;      // 积分死区阈值
    float adaptivePidIntegralGainThreshold = 50.0f; // 积分自适应阈值
    float adaptivePidIntegralGainRate = 0.015f;    // 积分自适应速率
    float adaptivePidOutputLimit = 10.0f;          // 输出限幅

    // 目标选择评分权重（score = wDist·distScore + wConf·conf + wClass·classPriority）
    // 默认值与原硬编码 0.6/0.4 行为一致；置 wClass=0 可退回纯距离+置信度
    float targetScoreWeightDist = 0.6f;
    float targetScoreWeightConf = 0.4f;
    float targetScoreWeightClass = 0.3f;
    std::vector<float> targetClassPriority;        // 下标=classId, 值=优先级倍数(缺省 1.0)

    // 速度前馈增益（标准 feedforward）：move += velocityFeedforward * targetVelocity * dt
    // 消除匀速移动目标的跟踪滞后；0=关闭
    float velocityFeedforward = 0.0f;

    // 实时目标速度增益调度（gain scheduling）：
    // 目标移动越快 → Kp/Kd 放大, 移动越慢/静止 → 缩小(防抖)。仅作用于 AdaptivePID 分支。
    bool adaptiveSpeedScheduleEnabled = false;
    float adaptiveSpeedLoSpeed = 60.0f;    // px/s: 低于此档按低速缩放
    float adaptiveSpeedHiSpeed = 180.0f;   // px/s: 高于此档按高速缩放
    float adaptiveSpeedScaleLoKp = 0.7f;   // 低速 Kp 缩放
    float adaptiveSpeedScaleLoKd = 0.7f;   // 低速 Kd 缩放
    float adaptiveSpeedScaleHiKp = 1.6f;   // 高速 Kp 缩放
    float adaptiveSpeedScaleHiKd = 1.4f;   // 高速 Kd 缩放

    // 连续瞄准与弹道控制
    bool continuousAimEnabled = false;
    bool autoRecoilControlEnabled = false;
    float recoilStrength = 5.0f;
    int recoilSpeed = 16;
    float recoilPidGainScale = 0.3f;
    
    // 閻犳劖绻傞、锝囦焊閺冣偓濞插摜鐥捄銊愨晠宕濋妸銉ユ闁?
    bool enableBezierMovement = false;
    float bezierCurvature = 0.3f;
    float bezierRandomness = 0.2f;
    
    // GhostTracker闁哄洩灏欓崵搴㈡姜閵娿劍濮夐柛娆忓€归弳?
    bool enableGhostTracker = false;        // 闁哄嫷鍨伴幆渚€宕ラ婊勬殢闁哄洩灏欓崵搴㈡姜閵娿劍濮?
    float ghostCurvature = 0.5f;            // 闁哄洩灏欓崵搴☆嚕閸濆嫬顔?(0.0 - 1.0)
    float ghostNoiseIntensity = 12.0f;      // 闁哄牃鍋撳鍫嗗啯鐝ㄥ瑙勬緲閸庢氨妲?
    float ghostVerticalSnapRatio = 3.0f;    // 闁搞劌鍊诲ú鍧楀触閹间焦顎嶆慨锝嗘煣缁躲儵姊奸崼婵冨亾?
    float ghostNoiseFreq = 0.8f;            // Perlin闁革綆浜滈敍鎰紣閹寸姴鑺?
    
    // 濠㈣埖鐗犻崕纰D闁告瑥鍊归弳鐔兼晬閸ь湳d_x64.lib闁?
    float externalKpX = 25.0f;                  // X閺夌偛鐡ㄩ惁顔界瑹鐎ｎ剟鍏囬柡?
    float externalKiX = 0.0f;                  // X閺夌偛顕ⅶ闁告帒妫涢柈鎾极?
    float externalKdX = 25.0f;                  // X閺夌偞娼欐禍鏇㈠礆閸℃瑩鍏囬柡?
    float externalKpY = 30.0f;                  // Y閺夌偛鐡ㄩ惁顔界瑹鐎ｎ剟鍏囬柡?
    float externalKiY = 0.0f;                  // Y閺夌偛顕ⅶ闁告帒妫涢柈鎾极?
    float externalKdY = 30.0f;                  // Y閺夌偞娼欐禍鏇㈠礆閸℃瑩鍏囬柡?
    float externalPredictX = 2.0f;             // X閺夌偞鎸抽。鈺伱圭€ｎ亜妫橀柡?
    float externalPredictY = 0.0f;             // Y閺夌偞鎸抽。鈺伱圭€ｎ亜妫橀柡?
    float externalRateX = 0.15f;                // X閺夌偞鎸抽崳浼村冀妞嬪骸鑺?
    float externalRateY = 0.1f;                // Y閺夌偞鎸抽崳浼村冀妞嬪骸鑺?
    float externalKiMode = 1.0f;               // 缂佸鍨伴崹搴∥熼垾宕囩
    float externalKpLimit = 9900.0f;           // P濡炪倕缍婂娲嵁?
    float externalKiLimit = 9900.0f;           // I濡炪倕缍婂娲嵁?
    float externalKdLimit = 9900.0f;           // D濡炪倕缍婂娲嵁?
    float externalOutputLimit = 0.0f;          // 閺夊牊鎸搁崵顓㈡⒔閹邦剛鐣介柨?=濞戞挸绉瑰娲嵁閸滃啰绀?
    float externalKiRate = 0.005f;              // 缂佸鍨伴崹搴ㄦ焻閻斿搫鑺?
    float externalKiDeadband = 0.5f;           // 缂佸鍨伴崹搴☆潰鐠囨彃闅?

    // === 云台视觉伺服 (DelayCompensator) 参数 ===
    float delayLatencyMs = 12.0f;              // 链路物理延迟(ms), GmcProbe 实测值
    float delayPixelsPerCountX = 0.55f;        // X轴每 count 对应像素移动量
    float delayPixelsPerCountY = 0.55f;        // Y轴每 count 对应像素移动量
    float delayResponseAlpha = 1.0f;           // 比例响应增益
    float delayCompensationStrength = 1.0f;    // 速度前馈预判强度 (0=关闭)
    float delaySoftStartRate = 1.0f;           // 闭环软启动平滑率 (1=全速)

    // 濠㈣埖纰嶇€垫岸寮介崶顏嗏偓娲触閸絾瀚归棅顏嶄簼濞煎牓鏌?
    float trackingWeightIou = 0.4f;       // IoU閻犵儤绻勯‖鍥级閸愵喖娅?
    float trackingWeightCenter = 0.3f;    // 濞戞搩鍘肩缓楣冩倷绾懐鐛╃紒鍌滅帛濞煎牓鏌?
    float trackingWeightAspect = 0.15f;   // 閻庨€涚矙閻濐喖袙閺冨洨鐛╃紒鍌滅帛濞煎牓鏌?
    float trackingWeightArea = 0.15f;     // 闂傚牄鍨昏ⅶ閻犵儤绻勯‖鍥级閸愵喖娅?
    
    // 缂佷胶鍋熺划锛勭磾閹寸姷鎹曢弶鐐姀閹舵鎮介悢绋跨亣闁革絻鍔戦崢銈囩磾?
    bool enableNeuralPath = false;             // 闁哄嫷鍨伴幆渚€宕ラ婊勬殢缂佷胶鍋熺划锛勭磾閹寸姷鎹曢弶鐐姀閹?
    int neuralPathPoints = 25;                 // 閺夌偑鍔忛幎妤呮倷鐟欏嫭娈堕梺?
    double neuralMouseStepSize = 8.0;          // 濮捬呭У閻栵絽顫㈤妷鈺傛瘣
    int neuralTargetRadius = 8;                // 闁烩晩鍠楅悥锝夊础婵犲倻绐為柨娑樼墕閸╁本娼忛幆褍鐏查悗瑙勭啲缁?
    int neuralConsumePerFrame = 2;             // 婵絽绻愰幎姘槈閸絽鐎悹渚灠缁剁偤鎮欑憴鍕闁挎稑鐗嗘慨鐐烘焻閻旂鈷旈悶娑樼焿缁?
    bool enableNeuralPathDebug = false;        // 闁哄嫷鍨伴幆浣规綇閹惧啿姣夌紒浣哄仧缁紕绱旈幋鐘垫崟閻犲鍟抽惁顖炲籍閵夈儳绠?
    
    // 闁哄啫鐖煎Λ鍧楁儎缁嬪灝褰犵紒澶庮嚙婵晠鏌婂鍥╂瀭闁挎稑鐗嗛幎姘舵偝閸ヮ€宕戦崠锛勭
    bool enableTimeBasedMovement = true;       // 闁哄嫷鍨伴幆渚€宕ラ婊勬殢闁哄啫鐖煎Λ鍧楁儎缁嬪灝褰犵紒澶庮嚙婵晠鏁嶉崼婵囧闁绘粌娲╄棢闁稿灏呯槐?
    float targetFrameRate = 60.0f;             // 闁烩晩鍠楅悥锝囨暜瑜忓濂稿春閸濆嫬娅欓柨娑樼墢閺併倖绂嶆惔銈庡悁缂佺姵顨嗗鍌炴⒒閺夋垶绀堥悗娑欏姧缁?

    // 开环人形轨迹（输出整形层）：加速起步→峰值速度→减速接近→(可能的)小幅过冲回正
    // 叠加横向噪声 = 真人手感。依赖 trajectoryModelPath 的统计模型文件；
    // 模型缺失/加载失败时回退默认单峰速度包络。
    bool enableHumanTrajectory = false;
    std::string trajectoryModelPath;           // 统计模型文件路径（YoloAim 训练的 JSON）
    int trajectoryPoints = 25;                 // 轨迹离散点数（每点一帧位移增量）

};

class MouseControllerInterface {
public:
    virtual ~MouseControllerInterface() = default;

    virtual void updateConfig(const MouseControllerConfig& config) = 0;
    
    virtual MouseControllerConfig getConfig() const = 0;

    virtual void setDetections(const std::vector<Detection>& detections) = 0;

    virtual void setDetectionsWithFrameSize(const std::vector<Detection>& detections, int frameWidth, int frameHeight, int cropX, int cropY) = 0;
    virtual void setDetectionsWithFrameSize(std::vector<Detection>&& detections, int frameWidth, int frameHeight, int cropX, int cropY) {
        setDetectionsWithFrameSize(static_cast<const std::vector<Detection>&>(detections), frameWidth, frameHeight, cropX, cropY);
    }

    virtual void tick() = 0;
    
    virtual void setCurrentWeapon(const std::string& weaponName) = 0;
    virtual std::string getCurrentWeapon() const = 0;
    virtual ControllerType getControllerType() const = 0;
    virtual void setInferenceTimeMs(float ms) = 0;

    // 设备连接状态(MAKCU 串口/Logi 驱动等硬件后端 override;
    // 系统 API 后端默认 true)
    virtual bool isDeviceConnected() const { return true; }

    // 热键物理按键状态。默认查本机 (GetAsyncKeyState);
    // MAKCU 等硬件控制器 override 为设备上报状态 (双机场景: 主机按键经固件上报到辅机).
    virtual bool isPhysicalButtonPressed(int vk)
    {
#ifdef _WIN32
        if (vk > 0) {
            return (GetAsyncKeyState(vk) & 0x8000) != 0;
        }
#endif
        return false;
    }

    // 閻犱礁澧介悿鍝朓D闁轰胶澧楀畵渚€宕堕悙鍓佹闁告垼濮ら弳鐔兼晬閸垺鏆忓ù婊冩唉閻ㄧ喓鎷犻弴鐐茶閻熸瑥妫楃€垫煡鏁?
    virtual void setPidDataCallback(PidDataCallback callback) = 0;

    // 閻犱礁澧介悿鍡涙儔閸曨偄娅欓悹褔顥撻崑锝夋晬閸繂娅欓柡鍕枍缂嶅懐绱旈鍡欑闁挎稑鏈ù娑欑閿濆甯涢悹浣靛€楀▓鎴︽偨婵犳碍妗ㄥ☉鎿冨幖缁?
    // x/y 濞戞挸鎼崕姘辨閻樺弶缍忛柡宥呮祫缁辨繄鎷嬮崣銉ㄧ-1閻炴稏鍔庨妵姘媴鐠恒劍鏆忛柣銏狀煼濞肩増绋夐鐐靛
    virtual void setAimOrigin(float x, float y) = 0;

    // 检测结果的真实采集时间戳（steady_clock）。用于 DelayCompensator 等需要曝光时间的控制器。
    // 默认空实现，旧后端无需修改。
    virtual void setDetectionCaptureTime(std::chrono::steady_clock::time_point /*captureTime*/) {}

    // 云台视觉伺服 GmcProbe 标定接口（仅 DelayCompensator 实现，其余后端默认无操作）。
    virtual void requestDelayCalibrationToggle() {}
    virtual bool isDelayCalibrationActive() const { return false; }
    virtual bool takeDelayCalibrationWriteback(double& /*latencyMs*/, double& /*gainX*/, double& /*gainY*/) { return false; }
    virtual void setDelayCalibrationFrame(const uint8_t* /*bgr*/, int /*width*/, int /*height*/,
                                          std::chrono::steady_clock::time_point /*captureTime*/) {}
};

#endif
