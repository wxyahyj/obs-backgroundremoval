#include "yolo-detector-filter.h"

#include <onnxruntime_cxx_api.h>

#ifdef _WIN32
#define NOMINMAX
#include <wchar.h>
#include <windows.h>
#include <gdiplus.h>
#include <commdlg.h>
#pragma comment(lib, "gdiplus.lib")
#include "MouseController.hpp"
#include "MouseControllerFactory.hpp"
#include "ConfigManager.hpp"
#ifdef HAVE_CUDA
#include <d3d11.h>
#endif
#endif

#include <opencv2/imgproc.hpp>

#include <numeric>
#include <memory>
#include <exception>
#include <fstream>
#include <new>
#include <mutex>
#include <thread>
#include <regex>
#include <thread>
#include <chrono>
#include <sstream>
#include <functional>
#include <deque>
#include <map>
#include <algorithm>

#include <plugin-support.h>
#include "models/ModelYOLO.h"
#ifdef _WIN32
#include "models/FydnnModel.h"
#endif
#include "models/IYoloModel.h"
#include "models/Detection.h"
#include "HungarianAlgorithm.hpp"
#include "FilterData.h"
#include "obs-utils/obs-utils.h"
#include "consts.h"
#include "KalmanFilter.hpp"
#include "CrosshairDetector.hpp"
#include "models/DmlPreprocessor.h"
#include "udp/UdpReceiver.h"
#include "ndi/NdiReceiver.h"

// 目标重识别结构体
struct LostTarget {
    int trackId;
    float x, y, width, height;
    float centerX, centerY;
    int lostFrames;
    std::chrono::steady_clock::time_point lostTime;
};

struct yolo_detector_filter : public filter_data, public std::enable_shared_from_this<yolo_detector_filter> {
	// 禁用拷贝语义，防止资源重复管理
	yolo_detector_filter(const yolo_detector_filter&) = delete;
	yolo_detector_filter& operator=(const yolo_detector_filter&) = delete;
	// 保留默认构造和移动语义（make_shared需要）
	yolo_detector_filter() = default;
	yolo_detector_filter(yolo_detector_filter&&) = default;
	yolo_detector_filter& operator=(yolo_detector_filter&&) = default;
	
	std::shared_ptr<IYoloModel> yoloModel;
	std::mutex yoloModelMutex;
	IYoloModel::Version modelVersion;

	std::vector<Detection> detections;
	std::mutex detectionsMutex;

	std::vector<Detection> trackedTargets;
	std::mutex trackedTargetsMutex;
	int nextTrackId;
	int maxLostFrames;
	float iouThreshold;
	
	// KalmanFilter 增强追踪
	bool useKalmanTracker = false;
	int kalmanGenerateThreshold = 2;
	int kalmanTerminateCount = 5;
	KalmanP kalmanTracker;
	
	// 卡尔曼预测位置渲染
	struct KalmanPrediction {
		float x, y, width, height;
		int trackId;
	};
	std::vector<KalmanPrediction> kalmanPredictions;
	std::mutex kalmanPredictionsMutex;
	bool showKalmanPredictions = true;
	uint32_t kalmanPredictionColor = 0xFF00FFFF; // 青色 (ARGB)
	
	// 多帧预测轨迹
	int kalmanPredictionFrames = 5;  // 预测帧数
	std::vector<std::vector<std::pair<float, float>>> kalmanTrajectories;  // 多帧预测轨迹
	std::mutex kalmanTrajectoriesMutex;
	bool showKalmanTrajectories = true;  // 是否显示预测轨迹
	uint32_t kalmanTrajectoryColor = 0xFFFFFF00; // 黄色 (ARGB)
	
	// 多指标融合追踪权重
	float trackingWeightIou;
	float trackingWeightCenter;
	float trackingWeightAspect;
	float trackingWeightArea;
	
	// 目标重识别缓冲区
	std::vector<LostTarget> lostTargets;
	std::mutex lostTargetsMutex;
	int maxReidentifyFrames;  // 重识别最大帧数
	float reidentifyCenterThreshold;  // 重识别中心点距离阈值
	// 检测框 EMA 平滑
	bool detectionSmoothingEnabled = false;
	float detectionSmoothingAlpha = 0.3f;

	std::string modelPath;
	std::string inferenceBackend = "onnxruntime";
	int inputResolution;
	float confidenceThreshold;
	float nmsThreshold;
	int targetClassId;
	std::vector<int> targetClasses;
	std::vector<float> targetClassPriority;  // 与 targetClasses 同序, 每类优先级倍数(缺省1.0)
	int inferenceIntervalFrames;

	bool showBBox;
	bool showLabel;
	bool showConfidence;
	int bboxLineWidth;
	uint32_t bboxColor;

	bool exportCoordinates;
	std::string coordinateOutputPath;

	bool showFOV;
	int fovRadius;
	uint32_t fovColor;
	int fovCrossLineScale;
	int fovCrossLineThickness;
	int fovCircleThickness;
	bool showFOVCircle;
	bool showFOVCross;

	bool showFOV2;
	int fovRadius2;
	uint32_t fovColor2;
	bool useDynamicFOV;
	bool isInFOV2Mode;
	bool hasTargetInFOV2;

	bool showDetectionResults;
	float labelFontScale;

	int regionX;
	int regionY;
	int regionWidth;
	int regionHeight;
	bool useRegion;

	std::thread inferenceThread;
	std::atomic<bool> inferenceRunning;
	int frameCounter;

	int inferenceFrameWidth;
	int inferenceFrameHeight;
	int cropOffsetX;
	int cropOffsetY;
	std::mutex inferenceFrameSizeMutex;

	uint64_t totalFrames;
	uint64_t inferenceCount;
	double avgInferenceTimeMs;

	std::atomic<bool> isInferencing;

	// 异步推理统计
std::atomic<int> framesSubmitted{0};
		std::atomic<int> framesInferred{0};
		std::atomic<int> framesConsumed{0};
		std::atomic<int> framesDropped{0};
		// Render-side capture throttle aligned with inferenceIntervalFrames
		std::atomic<int> renderCaptureCounter{0};

	// === 四缓冲区异步推理 ===
	static constexpr int BUFFER_COUNT = 4;

	// 输入帧缓冲区（主线程 → 推理线程）
	cv::Mat inputFrames[BUFFER_COUNT];
	int inputFrameWidths[BUFFER_COUNT] = {0};
	int inputFrameHeights[BUFFER_COUNT] = {0};
	int inputCropX[BUFFER_COUNT] = {0};
	int inputCropY[BUFFER_COUNT] = {0};
	int inputCropWidth[BUFFER_COUNT] = {0};
	int inputCropHeight[BUFFER_COUNT] = {0};
	
	// 保护 inputFrames 的互斥锁（防止分辨率变化时重新分配导致的竞态条件）
	std::mutex inputFramesMutex;
	std::condition_variable frameReadyCv;

	// 无锁索引管理
	std::atomic<int> inputWriteIdx{0};      // 主线程写入位置
	std::atomic<int> inputReadIdx{0};       // 推理线程读取位置
	std::atomic<int64_t> lastResultTimestamp{0}; // 上次有新结果的时刻

	// 缓冲区状态：0=空闲, 1=有数据待推理, 2=正在推理, 3=推理完成
	std::atomic<uint8_t> bufferState[BUFFER_COUNT] = {};

// === 原子指针数据传递（替代输出缓冲区） ===
		struct InferenceResult {
			std::vector<Detection> detections;
			std::vector<Detection> trackedTargets;
			int frameWidth = 0;
			int frameHeight = 0;
			int cropX = 0;
			int cropY = 0;
			// Steady-clock ms for age gate (not wall clock)
			int64_t timestampMs = 0;
			// 帧采集时刻（steady ms）：检测年龄 = now - grabbedMs
			int64_t grabbedMs = 0;
			// 帧采集时间戳（steady_clock）：DelayCompensator 的真实采集时间来源
			std::chrono::steady_clock::time_point captureTime{};
			// Monotonic generation so consumers can detect "new result"
			uint64_t generation = 0;
		};
		std::atomic<uint64_t> resultGeneration_{0};
		// Last generation already applied to detections (video_tick)
		uint64_t lastConsumedGeneration_ = 0;
		// Max age of a detection result before clearing (ms)
		static constexpr int64_t kMaxResultAgeMs = 200;
	// 使用 mutex 保护的 shared_ptr 替代 atomic<shared_ptr>（MSVC兼容性）
	std::shared_ptr<InferenceResult> inferenceResultPtr_{nullptr};
	mutable std::mutex inferenceResultMutex_;

	std::chrono::high_resolution_clock::time_point lastFpsTime;
	int fpsFrameCount;
	double currentFps;
	double inferenceFps = 0.0;         // 推理吞吐（帧/秒）
	int64_t lastInferredCount = 0;     // 推理 fps 计数基准
	int64_t lastDetectionAgeMs = 0;    // 检测年龄：采集→消费（含排队+推理+帧间隔）
	// 帧采集时刻（steady ms），随四缓冲记录，推理结果消费时算检测年龄
	int64_t inputGrabbedMs[BUFFER_COUNT] = {0};
	// 帧采集时间戳（steady_clock），随四缓冲记录
	std::chrono::steady_clock::time_point inputCaptureTime[BUFFER_COUNT]{};

	gs_effect_t *solidEffect;

	// 线程池相关成员
	std::vector<std::thread> threadPool;
	

#ifdef _WIN32
	bool useGpuTextureInference = false;
	DmlPreprocessedFrame dmlPreprocessedFrames[2];
	std::atomic<int> dmlWriteIdx{0};
	std::atomic<int> dmlReadyIdx{-1};
	DmlPreprocessedFrame dmlPreprocessedFrame;
	std::mutex dmlPreprocessedFrameMutex;
	std::atomic<int> dmlDirectFrames{0};
	DmlPreprocessor dmlPreprocessor;
	std::atomic<int> dmlFallbackFrames{0};

	// Direct TensorRT result handoff: render thread runs the GPU texture
	// inference inside obs_enter_graphics, inference thread applies tracking
	// and publishes the result (same downstream path as regular inference).
	struct TrtDirectResult {
		std::vector<Detection> detections;
		int fullWidth = 0, fullHeight = 0;
		int cropX = 0, cropY = 0, cropWidth = 0, cropHeight = 0;
		int64_t grabbedMs = 0;
		std::chrono::steady_clock::time_point captureTime{};
		double totalMs = 0.0;
	};
	TrtDirectResult trtDirectLatest;
	std::mutex trtDirectMutex;
	std::atomic<uint64_t> trtDirectSeq{0};
	std::atomic<uint64_t> trtDirectConsumedSeq{0};
	std::atomic<int64_t> trtDirectFrames{0};
	std::atomic<int64_t> trtDirectFailures{0};
	std::vector<double> trtDirectLatencySamples; // render thread only
	bool trtDirectFirstLogged = false;           // render thread only
#endif

	
	std::queue<std::function<void()>> taskQueue;
	std::mutex taskQueueMutex;
	std::condition_variable taskCondition;
	std::atomic<bool> threadPoolRunning;

	// 内存池相关成员
	struct ImageBufferKey {
		int rows;
		int cols;
		int type;

		bool operator==(const ImageBufferKey& other) const {
			return rows == other.rows && cols == other.cols && type == other.type;
		}
	};

	struct ImageBufferKeyHash {
		size_t operator()(const ImageBufferKey& key) const {
			size_t h1 = std::hash<int>()(key.rows);
			size_t h2 = std::hash<int>()(key.cols);
			size_t h3 = std::hash<int>()(key.type);
			return h1 ^ (h2 << 1) ^ (h3 << 2);
		}
	};

	std::unordered_map<ImageBufferKey, std::vector<cv::Mat>, ImageBufferKeyHash> imageBufferPool;
	std::vector<std::vector<Detection>> detectionBufferPool;
	std::mutex bufferPoolMutex;
	const int MAX_BUFFER_POOL_SIZE = 3;
	const int THREAD_POOL_SIZE = 4;

#ifdef _WIN32
	bool showFloatingWindow;
	int floatingWindowWidth;
	int floatingWindowHeight;
	int floatingWindowX;
	int floatingWindowY;
	bool floatingWindowDragging;
	POINT floatingWindowDragOffset;
	HWND floatingWindowHandle;
	std::mutex floatingWindowMutex;
	cv::Mat floatingWindowFrame;
	cv::Mat floatingCaptureBuf;
	bool showTrackIdInFloatingWindow;

		// PID调试数据
	static const int PID_HISTORY_SIZE = 200;  // 保存最近200帧的PID数据
	struct PidDataPoint {
		// === 基础数据（原有） ===
		float errorX;
		float errorY;
		float outputX;
		float outputY;
		float targetX;
		float targetY;
		float targetVelocityX;  // 目标X速度（像素/帧）
		float targetVelocityY;  // 目标Y速度（像素/帧）
		float currentKp;        // 当前使用的Kp
		float currentKi;        // 当前使用的Ki
		float currentKd;        // 当前使用的Kd

		// === 新增：P/I/D 分项输出 ===
		float pTermX = 0;
		float pTermY = 0;
		float iTermX = 0;
		float iTermY = 0;
		float dTermX = 0;
		float dTermY = 0;

		// === 新增：积分状态 ===
		float integralAbsX = 0;
		float integralAbsY = 0;
		float integralRatioX = 0;
		float integralRatioY = 0;

		// === 新增：控制诊断 ===
		int controlMode = 0;    // 0=IDLE 1=TRACKING 2=LOCKED 3=I_SATURATION 4=OSCILLATING 5=PREDICTING
		bool isFiring = false;

		std::chrono::steady_clock::time_point timestamp;
	};
	std::deque<PidDataPoint> pidHistory;
	std::mutex pidHistoryMutex;
	bool showPidDebugWindow;
	HWND pidDebugWindowHandle;
	int pidDebugWindowWidth;
	int pidDebugWindowHeight;
	int pidDebugWindowX;
	int pidDebugWindowY;
	bool pidDebugWindowDragging;
	POINT pidDebugWindowDragOffset;
	std::mutex pidDebugWindowMutex;
	cv::Mat pidDebugWindowFrame;

	static const int MAX_CONFIGS = 5;

    // 全局标准PID参数（独立于各配置）
    int algorithmTypeGlobal;  // 0=AdvancedPID, 1=AiModPID (旧值 0~3 读入时归一)
    
    // 动态FOV参数
    float dynamicFovShrinkPercent;      // 缩放百分比 (0.1-1.0)
    float dynamicFovTransitionTime;     // 过渡时间（毫秒）
    float currentFovRadius;             // 当前实际FOV半径
    std::chrono::steady_clock::time_point fovTransitionStartTime;
    bool isFovTransitioning;
    float fovTransitionStartRadius;
    float fovTransitionEndRadius;

	struct MouseControlConfig {
		bool enabled;
		int hotkey;
		float pMin;
		float pMax;
		float pSlope;
		float d;
		float i;
		float maxPixelMove;
		float deadZonePixels;
		int screenOffsetX;
		int screenOffsetY;
		int screenWidth;
		int screenHeight;
		float adaptivePGainRate;       // 自适应P增益变化率
		float dTermScale;              // D项缩放因子
		float targetYOffset;
		int controllerType;
		std::string makcuPort;
		int makcuBaudRate;
		int logiDriverType;  // LogiDriver子类型：0=自动, 1=GHUB, 2=LGS, 3=Razer
		bool enableYAxisUnlock;
		int yAxisUnlockDelay;
		bool enableAutoTrigger;
		int triggerRadius;
		int triggerCooldown;
		int triggerFireDelay;
		int triggerFireDuration;
		int triggerInterval;
		bool enableTriggerDelayRandom;
		int triggerDelayRandomMin;
		int triggerDelayRandomMax;
		bool enableTriggerDurationRandom;
		int triggerDurationRandomMin;
		int triggerDurationRandomMax;
		int triggerMoveCompensation;
		// 积分参数
		// DerivativePredictor参数
		bool useDerivativePredictor;
		float predictionWeightX;
		float predictionWeightY;
		float velocitySmoothFactor;
		float accelerationSmoothFactor;
		float maxPredictionTime;
		// 延迟补偿/预测限幅
		float mouseLatencyMs;       // 执行延迟估计（鼠标→游戏→画面反馈）
		float maxPredictionPixels;  // 预测提前量限幅
		// Smith预估器参数
		bool smithPredictorEnabled;
		float smithModelGain;
		float smithModelTau;
			bool smithAutoTau;
			// 目标中心EMA平滑开关
			// IMM交互多模型滤波器参数
		bool immFilterEnabled;
		float immProcessNoisePos;
		float immProcessNoiseVel;
		float immProcessNoiseAcc;
		float immProcessNoiseTurn;
		float immMeasurementNoiseX;
		float immMeasurementNoiseY;
		int immActiveModels;
		// 变分贝叶斯鲁棒滤波器参数
		bool useVbFilter;
		float vbProcessNoisePos;
		float vbProcessNoiseVel;
		float vbMeasurementNoiseX;
		float vbMeasurementNoiseY;
		float vbNu0;
		float vbRho;
		int vbIterations;
		float vbOutlierGate;
		// OneEuro 误差滤波
		bool useOneEuroFilter;
		float oneEuroMinCutoff;
		float oneEuroBeta;
		float oneEuroDCutoff;
		// 自适应PID控制器参数
		float adaptivePidKp;
		float adaptivePidKi;
		float adaptivePidKd;
		float adaptivePidDeadZone;
		float adaptivePidIntegralLimit;
		float adaptivePidIntegralDeadzone;
		float adaptivePidIntegralGainThreshold;
		float adaptivePidIntegralGainRate;
		float adaptivePidOutputLimit;
		float derivativeFilterAlpha;
		float integralLimit;
		float integralRate;
		float pGainRampInitialScale;
		float pGainRampDuration;
		// 目标选择评分权重（距离/置信度/类别优先级）
		float targetScoreWeightDist;
		float targetScoreWeightConf;
		float targetScoreWeightClass;
		// 速度前馈增益: move += kff * targetVelocity * dt
		float velocityFeedforward;
		// 实时目标速度增益调度（gain scheduling）
		bool adaptiveSpeedScheduleEnabled;
		float adaptiveSpeedLoSpeed;
		float adaptiveSpeedHiSpeed;
		float adaptiveSpeedScaleLoKp;
		float adaptiveSpeedScaleLoKd;
		float adaptiveSpeedScaleHiKp;
		float adaptiveSpeedScaleHiKd;
		// 开环人形轨迹（输出整形层）
		bool enableHumanTrajectory;
		std::string trajectoryModelPath;
		int trajectoryPoints;
		// 持续自瞄和自动压枪参数
		bool continuousAimEnabled;
		bool autoRecoilControlEnabled;
		float recoilStrength;
		int recoilSpeed;
		float recoilPidGainScale;  // 压枪时Y轴PID增益系数
		// 算法选择
		int algorithmType;  // 0=高级PID, 1=动态PID
		// 贝塞尔曲线移动参数
		bool enableBezierMovement;
		float bezierCurvature;
		float bezierRandomness;
		// GhostTracker曲线轨迹参数
		bool enableGhostTracker;
		float ghostCurvature;
		float ghostNoiseIntensity;
		float ghostVerticalSnapRatio;
		float ghostNoiseFreq;
		// 神经网络轨迹生成器参数
		bool enableNeuralPath;
		int neuralPathPoints;
		double neuralMouseStepSize;
		int neuralTargetRadius;
		int neuralConsumePerFrame;  // 每帧消费路径点数（加速执行）
		bool enableNeuralPathDebug;
		// 时间相关移动参数（帧率补偿）
		bool enableTimeBasedMovement;
		float targetFrameRate;

		MouseControlConfig() {
			enabled = false;
			hotkey = VK_XBUTTON1;
			pMin = 0.153f;
			pMax = 0.6f;
			pSlope = 1.0f;
			d = 0.007f;
			i = 0.01f;
			maxPixelMove = 128.0f;
			deadZonePixels = 5.0f;
			screenOffsetX = 0;
			screenOffsetY = 0;
			screenWidth = 0;
			screenHeight = 0;
			targetYOffset = 0.0f;
			controllerType = 0;
			makcuPort = "COM5";
			makcuBaudRate = 4000000;
			logiDriverType = 0;  // 默认自动检测
			enableYAxisUnlock = false;
			yAxisUnlockDelay = 500;
			enableAutoTrigger = false;
			triggerRadius = 5;
			triggerCooldown = 200;
			triggerFireDelay = 0;
			triggerFireDuration = 50;
			triggerInterval = 50;
			enableTriggerDelayRandom = false;
			triggerDelayRandomMin = 0;
			triggerDelayRandomMax = 0;
			enableTriggerDurationRandom = false;
			triggerDurationRandomMin = 0;
			triggerDurationRandomMax = 0;
			triggerMoveCompensation = 0;
			// 积分参数默认值
			predictionWeightX = 0.3f;
		predictionWeightY = 0.1f;
useDerivativePredictor = false;
				maxPredictionTime = 0.1f;
				mouseLatencyMs = 15.0f;
				maxPredictionPixels = 30.0f;
			// Smith预估器默认值
			smithPredictorEnabled = false;
			smithModelGain = 1.0f;
			smithModelTau = 0.02f;
			smithAutoTau = true;
			// 目标中心EMA平滑开关
			// IMM交互多模型滤波器默认值
			immFilterEnabled = false;
			immProcessNoisePos = 0.1f;
			immProcessNoiseVel = 0.5f;
			immProcessNoiseAcc = 1.0f;
			immProcessNoiseTurn = 0.1f;
			immMeasurementNoiseX = 1.0f;
			immMeasurementNoiseY = 1.0f;
			immActiveModels = 3;
			// 变分贝叶斯鲁棒滤波器默认值
			useVbFilter = false;
			vbProcessNoisePos = 0.1f;
			vbProcessNoiseVel = 0.5f;
			vbMeasurementNoiseX = 1.0f;
			vbMeasurementNoiseY = 1.0f;
			vbNu0 = 5.0f;
			vbRho = 0.97f;
			vbIterations = 5;
			vbOutlierGate = 4.0f;
			// OneEuro 误差滤波默认值
			useOneEuroFilter = false;
			oneEuroMinCutoff = 1.0f;
			oneEuroBeta = 0.007f;
			oneEuroDCutoff = 1.0f;
			// 自适应PID控制器默认值
			adaptivePidKp = 1.0f;
			adaptivePidKi = 0.1f;
			adaptivePidKd = 0.05f;
			adaptivePidDeadZone = 0.3f;
			adaptivePidIntegralLimit = 100.0f;
			adaptivePidIntegralDeadzone = 1.0f;
			adaptivePidIntegralGainThreshold = 50.0f;
			adaptivePidIntegralGainRate = 0.015f;
			adaptivePidOutputLimit = 10.0f;
			// 持续自瞄和自动压枪默认值
			continuousAimEnabled = false;
			autoRecoilControlEnabled = false;
			recoilStrength = 5.0f;
			recoilSpeed = 16;
			recoilPidGainScale = 0.3f;  // 压枪时Y轴PID增益系数默认30%
			// 算法选择默认值
			algorithmType = 0;  // 默认使用高级PID
			// 标准PID参数默认值
			algorithmType = 0;  // 默认高级PID
			// 贝塞尔曲线移动参数默认值
			enableBezierMovement = false;
			bezierCurvature = 0.3f;
			bezierRandomness = 0.2f;
			// GhostTracker曲线轨迹默认值
			enableGhostTracker = false;
			ghostCurvature = 0.5f;
			ghostNoiseIntensity = 12.0f;
			ghostVerticalSnapRatio = 3.0f;
			ghostNoiseFreq = 0.8f;
			// 神经网络轨迹生成器默认值
			enableNeuralPath = false;
			neuralPathPoints = 35;
			neuralMouseStepSize = 8.0;
			neuralTargetRadius = 8;
			neuralConsumePerFrame = 2;
			enableNeuralPathDebug = false;
			// 时间相关移动默认值
			enableTimeBasedMovement = true;
			targetFrameRate = 60.0f;
		}
	};

	int targetSwitchDelayMs = 500;
	float targetSwitchTolerance = 0.15f;

	std::array<MouseControlConfig, MAX_CONFIGS> mouseConfigs;
	int currentConfigIndex;
	std::unique_ptr<MouseControllerInterface> mouseController;

	std::string configName;
	std::string configList;

	// 专业PID参数
	float externalKpX;
	float externalKiX;
	float externalKdX;
	float externalKpY;
	float externalKiY;
	float externalKdY;
	float externalPredictX;
	float externalPredictY;
	float externalRateX;
	float externalRateY;
	float externalKiMode;
	float externalKpLimit;
	float externalKiLimit;
	float externalKdLimit;
	float externalOutputLimit;
	float externalKiRate;
	float externalKiDeadband;

	// 云台视觉伺服 (DelayCompensator) 参数
	float delayLatencyMs = 12.0f;
	float delayPixelsPerCountX = 0.55f;
	float delayPixelsPerCountY = 0.55f;
	float delayResponseAlpha = 1.0f;
	float delayCompensationStrength = 1.0f;
	float delaySoftStartRate = 1.0f;


	// 自适应PID控制器全局参数
	float adaptivePidKp;
	float adaptivePidKi;
	float adaptivePidKd;
	float adaptivePidDeadZone;
	float adaptivePidIntegralLimit;
	float adaptivePidIntegralDeadzone;
	float adaptivePidIntegralGainThreshold;
	float adaptivePidIntegralGainRate;
	float adaptivePidOutputLimit;
	// 目标选择评分权重（距离/置信度/类别优先级）
	float targetScoreWeightDist = 0.6f;
	float targetScoreWeightConf = 0.4f;
	float targetScoreWeightClass = 0.3f;
	// 速度前馈增益: move += kff * targetVelocity * dt
	float velocityFeedforward = 0.0f;
	// 实时目标速度增益调度（gain scheduling）
	bool adaptiveSpeedScheduleEnabled = false;
	float adaptiveSpeedLoSpeed = 60.0f;
	float adaptiveSpeedHiSpeed = 180.0f;
	float adaptiveSpeedScaleLoKp = 0.7f;
	float adaptiveSpeedScaleLoKd = 0.7f;
	float adaptiveSpeedScaleHiKp = 1.6f;
	float adaptiveSpeedScaleHiKd = 1.4f;
	// 开环人形轨迹（输出整形层）
	bool enableHumanTrajectory = false;
	std::string trajectoryModelPath;
	int trajectoryPoints = 25;

		// 准星检测器
	CrosshairDetector crosshairDetector;
	CrosshairDetectorConfig crosshairConfig;
	cv::Mat crosshairFrameBuf;
	cv::Mat crosshairTickFrame;
	std::mutex crosshairFrameMutex;
	bool crosshairNeedsPick = false;
	float crosshairPixelX = -1.0f, crosshairPixelY = -1.0f;
	bool crosshairDetected = false;
	// ??????????????????????? crosshairFrameBuf ??????????
	int crosshairCropOffsetX = 0, crosshairCropOffsetY = 0;
#endif

	// === UDP 直收通道 (绕过 OBS 渲染管线, 直接喂推理队列) ===
	bool udpEnabled = false;
	int udpPort = 12345;
	std::unique_ptr<UdpReceiver> udpReceiver;
	int udpFrameWidth = 0, udpFrameHeight = 0; // 最近 UDP 解码帧尺寸

	// === NDI 直收通道 (双机作战: 主机推 NDI → 辅机直收, 同样绕过 OBS 渲染) ===
	bool ndiEnabled = false;
	std::string ndiSourceName;      // 空 = 自动连第一个发现的源
	std::unique_ptr<NdiReceiver> ndiReceiver;
	int ndiFrameWidth = 0, ndiFrameHeight = 0;

	// 控制器检测同步门控: 只在推理结果 generation 变化 (或清空) 时 setDetectionsWithFrameSize,
	// 让 controller 感知真实检测新鲜度 (双机低检测帧率下输出衰减防振荡).
	uint64_t lastControllerDetectionsGeneration_ = 0;
	bool controllerDetectionsEmpty_ = true;
	int lastControllerConfigIndex_ = -1;
	std::chrono::steady_clock::time_point lastConsumedCaptureTime_{};

	// 云台视觉伺服 GmcProbe 标定帧中转（video_render 写紧凑 BGR crop，video_tick 交给控制器）
	std::mutex delayCalibFrameMutex;
	cv::Mat delayCalibFrameBgr;
	std::chrono::steady_clock::time_point delayCalibCaptureTime{};
	uint64_t delayCalibFrameSeq = 0;
	uint64_t delayCalibFrameSentSeq = 0;
	std::atomic<bool> delayCalibActive{false};
	std::atomic<bool> delayCalibToggleRequested{false};

	~yolo_detector_filter() {
		obs_log(LOG_INFO, "YOLO detector filter destructor called");
	}
};

// UDP 直收 (实现见文件后半):
bool publishFrameToInference(yolo_detector_filter *filter, const cv::Mat &frame, int width, int height,
			     int frameCropX, int frameCropY, int frameCropWidth, int frameCropHeight,
			     std::chrono::steady_clock::time_point captureTime = {});
void startUdpReceiver(yolo_detector_filter *filter);
void startNdiReceiver(yolo_detector_filter *filter);
void drawDetectionsOnFloatingFrame(yolo_detector_filter *filter);

static void renderDetectionBoxes(yolo_detector_filter *filter, uint32_t frameWidth, uint32_t frameHeight);
static void renderKalmanPredictions(yolo_detector_filter *filter, uint32_t frameWidth, uint32_t frameHeight);
static void renderKalmanTrajectories(yolo_detector_filter *filter, uint32_t frameWidth, uint32_t frameHeight);
static void renderFOV(yolo_detector_filter *filter, uint32_t frameWidth, uint32_t frameHeight);
static void renderRegion(yolo_detector_filter *filter, uint32_t frameWidth, uint32_t frameHeight);
static void exportCoordinatesToFile(yolo_detector_filter *filter, uint32_t frameWidth, uint32_t frameHeight);
static bool toggleInference(obs_properties_t *props, obs_property_t *property, void *data);
static bool refreshStats(obs_properties_t *props, obs_property_t *property, void *data);
static bool testMAKCUConnection(obs_properties_t *props, obs_property_t *property, void *data);
static bool autoCenterRegion(obs_properties_t *props, obs_property_t *property, void *data);
static bool delayCalibrationButton(obs_properties_t *props, obs_property_t *property, void *data);
#ifdef _WIN32
static bool saveConfigCallback(obs_properties_t *props, obs_property_t *property, void *data);
static bool loadConfigCallback(obs_properties_t *props, obs_property_t *property, void *data);

// UTF-8 → UTF-16。源码里的中文字面量是 UTF-8, 而 MessageBoxA 按 ANSI(GBK) 解释,
// 在非中文区域设置的 Windows 上会显示乱码。统一走 MessageBoxW 避免。
static std::wstring utf8ToWide(const std::string& s)
{
    if (s.empty()) return std::wstring();
    int need = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
    if (need <= 0) return std::wstring();
    std::wstring w((size_t)need, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), &w[0], need);
    return w;
}

// 统一的弹出入口: 内部转宽字符后调 MessageBoxW, 中文在任何区域设置下都正常。
static void showMessageBox(const std::string& text, const std::string& title, UINT flags)
{
    MessageBoxW(NULL, utf8ToWide(text).c_str(), utf8ToWide(title).c_str(), flags);
}
#endif


#ifdef _WIN32
static LRESULT CALLBACK FloatingWindowProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);
static void createFloatingWindow(yolo_detector_filter *filter);
static void destroyFloatingWindow(yolo_detector_filter *filter);
static void updateFloatingWindowFrame(yolo_detector_filter *filter, const cv::Mat &frame);
static void renderFloatingWindow(yolo_detector_filter *filter);
static void setupPidDataCallback(yolo_detector_filter *filter);
static void createPidDebugWindow(yolo_detector_filter *filter);
static void destroyPidDebugWindow(yolo_detector_filter *filter);
static void updatePidDebugWindow(yolo_detector_filter *filter);
#endif

const char *yolo_detector_filter_getname(void *unused)
{
	UNUSED_PARAMETER(unused);
	return obs_module_text("YOLODetector");
}

static bool onPageChanged(obs_properties_t *props, obs_property_t *property, obs_data_t *settings);
static bool onKalmanTrackerChanged(obs_properties_t *props, obs_property_t *property, obs_data_t *settings);
static bool onNeuralPathChanged(obs_properties_t *props, obs_property_t *property, obs_data_t *settings);
static bool onConfigChanged(obs_properties_t *props, obs_property_t *property, obs_data_t *settings);
static void setConfigPropertiesVisible(obs_properties_t *props, int configIndex, bool visible);
static void setBezierMovementPropertiesVisible(obs_properties_t *props, int configIndex, bool visible);
static void setPredictorPropertiesVisible(obs_properties_t *props, int configIndex, bool visible);
static void setReceiverPropertiesVisible(obs_properties_t *props, bool visible);

obs_properties_t *yolo_detector_filter_properties(void *data)
{
	obs_properties_t *props = obs_properties_create();

	obs_property_t *toggleBtn = obs_properties_add_button(props, "toggle_inference", obs_module_text("ToggleInference"), toggleInference);
	obs_properties_add_text(props, "inference_status", obs_module_text("InferenceStatus"), OBS_TEXT_INFO);

	obs_property_t *pageList = obs_properties_add_list(props, "settings_page", "设置页面", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(pageList, "模型与检测", 0);
	obs_property_list_add_int(pageList, "视觉与区域", 1);
	obs_property_list_add_int(pageList, "鼠标控制 - 基础", 2);
	obs_property_list_add_int(pageList, "鼠标控制 - PID参数", 3);
	obs_property_list_add_int(pageList, "鼠标控制 - 扳机", 4);
	obs_property_list_add_int(pageList, "追踪与高级", 5);
	obs_property_list_add_int(pageList, "预测与滤波", 6);
	obs_property_list_add_int(pageList, "准星检测", 7);
	obs_property_list_add_int(pageList, "画面直收 (UDP/NDI)", 8);
	obs_property_set_modified_callback(pageList, onPageChanged);

	// ---- 画面直收通道: UDP / NDI 独立分页 (页面8), 不暴露在其它页面 ----
	obs_property_t *udpEnabledProp = obs_properties_add_bool(props, "udp_enabled", "启用 UDP 直收 (绕过 OBS 渲染)");
	obs_property_set_long_description(udpEnabledProp,
		"直接接收 UDP MPEG-TS(H.264) 画面喂给检测器, 不经过 OBS 渲染管线, 降低延迟。"
		"发送端: OBS 设置 -> 输出 -> 输出模式[高级] -> 串流 -> 自定义: ffmpeg muxer settings 填 "
		"udp://<本机IP>:<端口>?pkt_size=1316 (mpegts H.264)。开启后本滤镜的 OBS 画面输出被跳过, "
		"画面显示在浮动窗口中。");
	obs_property_t *udpPortProp = obs_properties_add_int(props, "udp_port", "UDP 端口", 1024, 65535, 1);
	obs_property_set_long_description(udpPortProp, "监听端口, 发送端需推流到此端口");
	obs_property_t *udpStatusProp = obs_properties_add_text(props, "udp_status", "接收状态", OBS_TEXT_INFO);
	{
		if (data) {
			auto *ptr = static_cast<std::shared_ptr<yolo_detector_filter> *>(data);
			if (ptr && *ptr) {
				auto &tf = *ptr;
				char status[256];
				if (tf->udpEnabled && tf->udpReceiver && tf->udpReceiver->isRunning()) {
					snprintf(status, sizeof(status), "运行中: %dx%d @ %.1f fps | 解码 %llu 帧",
						 tf->udpReceiver->frameWidth(), tf->udpReceiver->frameHeight(),
						 tf->udpReceiver->fps(),
						 (unsigned long long)tf->udpReceiver->decodedFrames());
				} else if (tf->udpEnabled) {
					snprintf(status, sizeof(status), "未运行: %s",
						 (tf->udpReceiver && !tf->udpReceiver->lastError().empty())
							 ? tf->udpReceiver->lastError().c_str()
							 : "未启动");
				} else {
					snprintf(status, sizeof(status), "已禁用");
				}
				obs_property_set_description(udpStatusProp, status);
			}
		}
	}
	{
		obs_property_t *ndiEnabledProp = obs_properties_add_bool(
			props, "ndi_enabled",
			NdiReceiver::isCompiledIn() ? "启用 NDI 直收 (绕过 OBS 渲染)"
						    : "启用 NDI 直收 (本版本未编译 NDI 支持)");
		obs_property_set_long_description(ndiEnabledProp,
			"直接从网络上接收 NDI 画面喂给检测器, 不经过 OBS 渲染管线, 延迟最低。\n\n"
			"主机端: 装 NDI Tools 用 Screen Capture 输出, 或 OBS 装 obs-ndi 后开启 NDI 输出。\n"
			"辅机端: 需安装 NDI Runtime (随 NDI Tools 附带)。\n\n"
			"开启后本滤镜的 OBS 画面输出被跳过, 画面显示在浮动窗口中。\n"
			"注意: 与「UDP 直收」互斥, 同时开启时 UDP 优先。");
#ifndef HAVE_NDI_SDK
		obs_property_set_enabled(ndiEnabledProp, false);
#endif
	}
	obs_property_t *ndiSourceProp = obs_properties_add_text(
		props, "ndi_source_name", "NDI 源名 (留空=自动连第一个)", OBS_TEXT_DEFAULT);
	obs_property_set_long_description(ndiSourceProp,
		"填主机 NDI 输出的名字, 例如 \"DESKTOP-ABC (Screen Capture)\"。\n"
		"留空则自动连接发现到的第一个源。\n"
		"改完源名需要重新触发一次设置保存才会重连。");
	obs_property_t *ndiStatusProp = obs_properties_add_text(props, "ndi_status", "NDI 状态", OBS_TEXT_INFO);
	{
		if (data) {
			auto *ptr = static_cast<std::shared_ptr<yolo_detector_filter> *>(data);
			if (ptr && *ptr) {
				auto &tf = *ptr;
				char status[320];
				if (!NdiReceiver::isCompiledIn()) {
					snprintf(status, sizeof(status),
						 "不可用: 本版本未编译 NDI 支持 (需 -DENABLE_NDI=ON + NDI SDK)");
				} else if (tf->ndiEnabled && tf->ndiReceiver && tf->ndiReceiver->isRunning()) {
					snprintf(status, sizeof(status),
						 "运行中: %dx%d @ %.1f fps | 收 %llu 帧 | 延迟 %.1f ms\n源: %s",
						 tf->ndiReceiver->frameWidth(), tf->ndiReceiver->frameHeight(),
						 tf->ndiReceiver->fps(),
						 (unsigned long long)tf->ndiReceiver->receivedFrames(),
						 tf->ndiReceiver->lastLatencyMs(),
						 tf->ndiReceiver->connectedSource().c_str());
				} else if (tf->ndiEnabled) {
					snprintf(status, sizeof(status), "未运行: %s",
						 (tf->ndiReceiver && !tf->ndiReceiver->lastError().empty())
							 ? tf->ndiReceiver->lastError().c_str()
							 : "未启动");
				} else {
					snprintf(status, sizeof(status), "已禁用");
				}
				obs_property_set_description(ndiStatusProp, status);
			}
		}
	}

	obs_properties_add_group(props, "model_group", obs_module_text("ModelConfiguration"), OBS_GROUP_NORMAL, nullptr);
	obs_property_t *inferenceBackendProp = obs_properties_add_list(props, "inference_backend", "推理后端", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
	obs_property_list_add_string(inferenceBackendProp, "ONNX Runtime（默认）", "onnxruntime");
#ifdef _WIN32
	obs_property_list_add_string(inferenceBackendProp, "fydnn Vulkan（实验，需 .fymf）", "fydnn");
#endif
	obs_property_set_long_description(inferenceBackendProp,
		"默认 ONNX Runtime 路径不变。fydnn 为可选实验后端：先用工具 onnx2fymf.exe 把 ONNX 转成 .fymf；"
		"仅支持 Vulkan，不接受 CPU 回退，也不支持 GPU 纹理直推；失败时请切回 ONNX Runtime。");
	obs_property_set_modified_callback(inferenceBackendProp, onConfigChanged);
	obs_property_t *modelPathProp = obs_properties_add_path(props, "model_path", obs_module_text("ModelPath"), OBS_PATH_FILE, "Model files (*.onnx *.fymf)", nullptr);
	obs_property_set_long_description(modelPathProp, "选择YOLO模型文件：ONNX Runtime 使用 .onnx，fydnn 实验后端使用转换后的 .fymf");
	obs_property_t *modelVersion = obs_properties_add_list(props, "model_version", obs_module_text("ModelVersion"), OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(modelVersion, "YOLOv5", static_cast<int>(IYoloModel::Version::YOLOv5));
	obs_property_list_add_int(modelVersion, "YOLOv8", static_cast<int>(IYoloModel::Version::YOLOv8));
	obs_property_list_add_int(modelVersion, "YOLOv11", static_cast<int>(IYoloModel::Version::YOLOv11));
	obs_property_set_long_description(modelVersion, "选择YOLO模型版本（V5/V8/V11等）");
	obs_property_t *useGPUList = obs_properties_add_list(props, "use_gpu", obs_module_text("UseGPU"), OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
	obs_property_list_add_string(useGPUList, "CPU", USEGPU_CPU);
#ifdef HAVE_ONNXRUNTIME_CUDA_EP
	obs_property_list_add_string(useGPUList, "CUDA", USEGPU_CUDA);
#endif
#ifdef HAVE_ONNXRUNTIME_ROCM_EP
	obs_property_list_add_string(useGPUList, "ROCm", USEGPU_ROCM);
#endif
#ifdef HAVE_ONNXRUNTIME_TENSORRT_EP
	obs_property_list_add_string(useGPUList, "TensorRT", USEGPU_TENSORRT);
#endif
#ifdef HAVE_ONNXRUNTIME_COREML_EP
	obs_property_list_add_string(useGPUList, "CoreML", USEGPU_COREML);
#endif
#ifdef HAVE_ONNXRUNTIME_DML_EP
	obs_property_list_add_string(useGPUList, "DirectML", USEGPU_DML);
#endif
#ifdef HAVE_NCNN
	obs_property_list_add_string(useGPUList, "ncnn (Vulkan)", USEGPU_NCNN);
#endif
	obs_property_set_long_description(useGPUList, "选择推理设备（CUDA/GPU/DirectML/ncnn/CPU）");
	
#ifdef _WIN32
	obs_property_t *useGpuTextureProp = obs_properties_add_bool(props, "use_gpu_texture_inference", "启用GPU纹理推理(实验性)");
	obs_property_set_long_description(useGpuTextureProp, "直接在GPU上处理纹理，避免GPU-CPU数据传输（支持CUDA/DML设备）");
#endif
	
	obs_property_t *resolutionList = obs_properties_add_list(props, "input_resolution", obs_module_text("InputResolution"), OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(resolutionList, "320x320", 320);
	obs_property_list_add_int(resolutionList, "416x416", 416);
	obs_property_list_add_int(resolutionList, "512x512", 512);
	obs_property_list_add_int(resolutionList, "640x640", 640);
	obs_property_set_long_description(resolutionList, "模型输入分辨率，影响精度和速度");
	obs_property_t *numThreadsProp = obs_properties_add_int_slider(props, "num_threads", obs_module_text("NumThreads"), 1, 16, 1);
	obs_property_set_long_description(numThreadsProp, "CPU推理线程数，建议设置为物理核心数");

	obs_properties_add_group(props, "detection_group", obs_module_text("DetectionConfiguration"), OBS_GROUP_NORMAL, nullptr);
	obs_property_t *confThresholdProp = obs_properties_add_float_slider(props, "confidence_threshold", obs_module_text("ConfidenceThreshold"), 0.01, 1.0, 0.01);
	obs_property_set_long_description(confThresholdProp, "检测置信度阈值，低于此值的检测结果将被过滤");
	obs_property_t *nmsThresholdProp = obs_properties_add_float_slider(props, "nms_threshold", obs_module_text("NMSThreshold"), 0.01, 1.0, 0.01);
	obs_property_set_long_description(nmsThresholdProp, "NMS非极大值抑制阈值，用于去除重叠框");
	obs_property_t *targetClass = obs_properties_add_list(props, "target_class", obs_module_text("TargetClass"), OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(targetClass, obs_module_text("AllClasses"), -1);
	// 用当前已加载模型内嵌的类别名动态填充下拉框（如 body/head/敌人）
	{
		std::vector<std::string> modelClassNames;
		if (data) {
			auto *ptr = static_cast<std::shared_ptr<yolo_detector_filter> *>(data);
			if (ptr && *ptr) {
				auto &tf = *ptr;
				std::lock_guard<std::mutex> lock(tf->yoloModelMutex);
				if (tf->yoloModel)
					modelClassNames = tf->yoloModel->getClassNames();
			}
		}
		for (size_t i = 0; i < modelClassNames.size(); ++i) {
			std::string label = std::to_string(i) + " - " + modelClassNames[i];
			obs_property_list_add_int(targetClass, label.c_str(), static_cast<int>(i));
		}
		char desc[512];
		snprintf(desc, sizeof(desc), "要检测的目标类别（模型共 %zu 类，可填名称或序号）", modelClassNames.size());
		obs_property_set_long_description(targetClass, desc);
	}
	obs_property_t *targetClassesTextProp = obs_properties_add_text(props, "target_classes_text", "目标类别(多个用逗号分隔)", OBS_TEXT_DEFAULT);
	obs_property_set_long_description(targetClassesTextProp,
		"指定多个目标类别，用逗号分隔。支持序号或模型内类别名（如：0,1,2 或 body,head,敌人）");
	obs_property_t *inferenceIntervalProp = obs_properties_add_int_slider(props, "inference_interval_frames", obs_module_text("InferenceIntervalFrames"), 0, 10, 1);
	obs_property_set_long_description(inferenceIntervalProp, "每隔多少帧进行一次推理，0表示每帧都推理");

	obs_properties_add_group(props, "render_group", obs_module_text("RenderConfiguration"), OBS_GROUP_NORMAL, nullptr);
	obs_property_t *showDetectionResultsProp = obs_properties_add_bool(props, "show_detection_results", obs_module_text("ShowDetectionResults"));
	obs_property_set_long_description(showDetectionResultsProp, "显示检测结果（边界框、类别标签、置信度）");
	obs_property_t *bboxLineWidthProp = obs_properties_add_int_slider(props, "bbox_line_width", obs_module_text("LineWidth"), 1, 5, 1);
	obs_property_set_long_description(bboxLineWidthProp, "边界框线宽");
	obs_property_t *bboxColorProp = obs_properties_add_color(props, "bbox_color", obs_module_text("BoxColor"));
	obs_property_set_long_description(bboxColorProp, "边界框颜色");
	obs_property_t *labelFontScaleProp = obs_properties_add_float_slider(props, "label_font_scale", obs_module_text("LabelFontScale"), 0.2, 1.0, 0.05);
	obs_property_set_long_description(labelFontScaleProp, "标签字体大小");

	obs_properties_add_group(props, "region_group", obs_module_text("RegionDetection"), OBS_GROUP_NORMAL, nullptr);
	obs_property_t *useRegionProp = obs_properties_add_bool(props, "use_region", obs_module_text("UseRegionDetection"));
	obs_property_set_long_description(useRegionProp, "只在指定区域内进行检测");
	obs_property_t *regionXProp = obs_properties_add_int(props, "region_x", obs_module_text("RegionX"), 0, 3840, 1);
	obs_property_set_long_description(regionXProp, "检测区域左上角X坐标");
	obs_property_t *regionYProp = obs_properties_add_int(props, "region_y", obs_module_text("RegionY"), 0, 2160, 1);
	obs_property_set_long_description(regionYProp, "检测区域左上角Y坐标");
	obs_property_t *regionWidthProp = obs_properties_add_int(props, "region_width", obs_module_text("RegionWidth"), 1, 3840, 1);
	obs_property_set_long_description(regionWidthProp, "检测区域宽度");
	obs_property_t *regionHeightProp = obs_properties_add_int(props, "region_height", obs_module_text("RegionHeight"), 1, 2160, 1);
	obs_property_set_long_description(regionHeightProp, "检测区域高度");
	obs_property_t *regionAutoCenterProp = obs_properties_add_button(props, "region_auto_center", "自动居中 (按屏幕分辨率)", autoCenterRegion);
	obs_property_set_long_description(regionAutoCenterProp, "保持当前区域宽高不变，按屏幕分辨率计算区域X/Y使区域居中");

	obs_properties_add_group(props, "advanced_group", obs_module_text("AdvancedConfiguration"), OBS_GROUP_NORMAL, nullptr);
	obs_property_t *exportCoordinatesProp = obs_properties_add_bool(props, "export_coordinates", obs_module_text("ExportCoordinates"));
	obs_property_set_long_description(exportCoordinatesProp, "将检测结果坐标导出到JSON文件");
	obs_property_t *coordinateOutputPathProp = obs_properties_add_path(props, "coordinate_output_path", obs_module_text("CoordinateOutputPath"), OBS_PATH_FILE_SAVE, "JSON Files (*.json)", nullptr);
	obs_property_set_long_description(coordinateOutputPathProp, "坐标输出文件路径");

	obs_properties_add_group(props, "fov_group", obs_module_text("FOVSettings"), OBS_GROUP_NORMAL, nullptr);
	obs_property_t *showFovProp = obs_properties_add_bool(props, "show_fov", obs_module_text("ShowFOV"));
	obs_property_set_long_description(showFovProp, "是否显示瞄准FOV区域");
	obs_property_t *fovRadiusProp = obs_properties_add_int_slider(props, "fov_radius", obs_module_text("FOVRadius"), 1, 500, 1);
	obs_property_set_long_description(fovRadiusProp, "FOV半径（像素）");
	obs_property_t *showFovCircleProp = obs_properties_add_bool(props, "show_fov_circle", obs_module_text("ShowFOVCircle"));
	obs_property_set_long_description(showFovCircleProp, "是否显示FOV圆圈");
	obs_property_t *showFovCrossProp = obs_properties_add_bool(props, "show_fov_cross", obs_module_text("ShowFOVCross"));
	obs_property_set_long_description(showFovCrossProp, "是否显示FOV十字线");
	obs_property_t *fovCrossLineScaleProp = obs_properties_add_int_slider(props, "fov_cross_line_scale", obs_module_text("FOVCrossLineScale"), 1, 300, 5);
	obs_property_set_long_description(fovCrossLineScaleProp, "FOV十字线长度");
	obs_property_t *fovCrossLineThicknessProp = obs_properties_add_int_slider(props, "fov_cross_line_thickness", obs_module_text("FOVCrossLineThickness"), 1, 10, 1);
	obs_property_set_long_description(fovCrossLineThicknessProp, "FOV十字线粗细");
	obs_property_t *fovCircleThicknessProp = obs_properties_add_int_slider(props, "fov_circle_thickness", obs_module_text("FOVCircleThickness"), 1, 10, 1);
	obs_property_set_long_description(fovCircleThicknessProp, "FOV圆圈粗细");
	obs_property_t *fovColorProp = obs_properties_add_color(props, "fov_color", obs_module_text("FOVColor"));
	obs_property_set_long_description(fovColorProp, "FOV颜色");

	obs_properties_add_group(props, "fov2_group", "动态FOV设置", OBS_GROUP_NORMAL, nullptr);
	obs_property_t *useDynamicFovProp = obs_properties_add_bool(props, "use_dynamic_fov", "启用动态FOV");
	obs_property_set_long_description(useDynamicFovProp, "启用动态FOV，根据目标距离自动调整");
	obs_property_t *showFov2Prop = obs_properties_add_bool(props, "show_fov2", "显示第二个FOV");
	obs_property_set_long_description(showFov2Prop, "是否显示第二个FOV区域");
	obs_property_t *fovRadius2Prop = obs_properties_add_int_slider(props, "fov_radius2", "第二个FOV半径", 1, 200, 1);
	obs_property_set_long_description(fovRadius2Prop, "第二个FOV半径（像素）");
	obs_property_t *fovColor2Prop = obs_properties_add_color(props, "fov_color2", "第二个FOV颜色");
    obs_property_set_long_description(fovColor2Prop, "第二个FOV颜色");

    // 动态FOV参数
    obs_property_t *dynamicFovShrinkPercentProp = obs_properties_add_int_slider(props, "dynamic_fov_shrink_percent", "动态FOV缩放百分比", 10, 100, 1);
    obs_property_set_long_description(dynamicFovShrinkPercentProp, "动态FOV缩放到原FOV的百分比（例如：50表示缩小到50%)");
    
    obs_property_t *dynamicFovTransitionTimeProp = obs_properties_add_int_slider(props, "dynamic_fov_transition_time", "动态FOV过渡时间", 0, 1000, 10);
    obs_property_set_long_description(dynamicFovTransitionTimeProp, "动态FOV过渡动画时间（毫秒）， 0表示立即切换，100表示线性过渡， 100-500表示缓动过渡");

	// KalmanFilter 追踪设置
	obs_property_t *useKalmanTrackerProp = obs_properties_add_bool(props, "use_kalman_tracker", "启用卡尔曼追踪");
	obs_property_set_long_description(useKalmanTrackerProp, "启用卡尔曼滤波器进行目标追踪，提供更稳定的目标ID和预测能力");
	obs_property_set_modified_callback(useKalmanTrackerProp, onKalmanTrackerChanged);
	obs_property_t *kalmanGenerateThresholdProp = obs_properties_add_int_slider(props, "kalman_generate_threshold", "追踪确认阈值", 1, 10, 1);
	obs_property_set_long_description(kalmanGenerateThresholdProp, "目标需要连续检测到的帧数才能被确认追踪");
	obs_property_t *kalmanTerminateCountProp = obs_properties_add_int_slider(props, "kalman_terminate_count", "追踪丢失阈值", 1, 10, 1);
	obs_property_set_long_description(kalmanTerminateCountProp, "目标丢失多少帧后停止追踪");
	obs_property_t *showKalmanPredictionsProp = obs_properties_add_bool(props, "show_kalman_predictions", "显示预测位置");
	obs_property_set_long_description(showKalmanPredictionsProp, "在画面上显示卡尔曼滤波器预测的目标位置（青色虚线框）");
	obs_property_t *kalmanPredictionFramesProp = obs_properties_add_int_slider(props, "kalman_prediction_frames", "预测帧数", 1, 20, 1);
	obs_property_set_long_description(kalmanPredictionFramesProp, "卡尔曼滤波器预测的未来帧数，用于显示预测轨迹");
	obs_property_t *showKalmanTrajectoriesProp = obs_properties_add_bool(props, "show_kalman_trajectories", "显示预测轨迹");
	obs_property_set_long_description(showKalmanTrajectoriesProp, "在画面上显示卡尔曼滤波器预测的轨迹线（黄色）");

	// 神经网络轨迹生成器设置
	obs_property_t *enableNeuralPathProp = obs_properties_add_bool(props, "enable_neural_path", "启用神经网络轨迹");
	obs_property_set_long_description(enableNeuralPathProp, "启用神经网络轨迹生成器，生成更自然的鼠标移动轨迹");
	obs_property_set_modified_callback(enableNeuralPathProp, onNeuralPathChanged);
	obs_property_t *neuralPathPointsProp = obs_properties_add_int_slider(props, "neural_path_points", "轨迹点数量", 10, 100, 5);
	obs_property_set_long_description(neuralPathPointsProp, "轨迹点数量，越多越平滑但移动越慢");
	obs_property_t *neuralMouseStepSizeProp = obs_properties_add_float_slider(props, "neural_mouse_step_size", "鼠标步长", 1.0, 20.0, 0.5);
	obs_property_set_long_description(neuralMouseStepSizeProp, "每次移动的步长大小");
	obs_property_t *neuralTargetRadiusProp = obs_properties_add_int_slider(props, "neural_target_radius", "目标半径", 1, 50, 1);
	obs_property_set_long_description(neuralTargetRadiusProp, "到达目标的判定半径");
	obs_property_t *neuralConsumeProp = obs_properties_add_int_slider(props, "neural_consume_per_frame", "每帧消费点数", 1, 5, 1);
	obs_property_set_long_description(neuralConsumeProp, "每帧消费的路径点数量，越大移动越快但曲线越粗略（1=拟人,2=平衡,3+=快速）");
	obs_property_t *enableNeuralPathDebugProp = obs_properties_add_bool(props, "enable_neural_path_debug", "神经网络调试日志");
	obs_property_set_long_description(enableNeuralPathDebugProp, "开启后会输出详细的神经网络轨迹运行日志，用于调试");

#ifdef _WIN32
	obs_property_t *configSelectList = obs_properties_add_list(props, "mouse_config_select", "配置选择", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(configSelectList, "配置1", 0);
	obs_property_list_add_int(configSelectList, "配置2", 1);
	obs_property_list_add_int(configSelectList, "配置3", 2);
	obs_property_list_add_int(configSelectList, "配置4", 3);
	obs_property_list_add_int(configSelectList, "配置5", 4);
	obs_property_set_modified_callback(configSelectList, onConfigChanged);

	for (int i = 0; i < 5; i++) {
		char propName[64];

		snprintf(propName, sizeof(propName), "enable_config_%d", i);
		obs_property_t *enableConfigProp = obs_properties_add_bool(props, propName, "启用此配置");
		obs_property_set_long_description(enableConfigProp, "启用当前鼠标控制配置");


		snprintf(propName, sizeof(propName), "continuous_aim_%d", i);
		obs_property_t *continuousAimProp = obs_properties_add_bool(props, propName, "启用持续自瞄");
		obs_property_set_long_description(continuousAimProp, "启用后无需按住热键，自动持续瞄准目标");

		snprintf(propName, sizeof(propName), "hotkey_%d", i);
		obs_property_t *hotkeyList = obs_properties_add_list(props, propName, "热键", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
		obs_property_list_add_int(hotkeyList, "鼠标左键", VK_LBUTTON);
		obs_property_list_add_int(hotkeyList, "鼠标右键", VK_RBUTTON);
		obs_property_list_add_int(hotkeyList, "鼠标中键", VK_MBUTTON);
		obs_property_list_add_int(hotkeyList, "侧键1", VK_XBUTTON1);
		obs_property_list_add_int(hotkeyList, "侧键2", VK_XBUTTON2);
		obs_property_list_add_int(hotkeyList, "空格", VK_SPACE);
		obs_property_list_add_int(hotkeyList, "Shift", VK_SHIFT);
		obs_property_list_add_int(hotkeyList, "Control", VK_CONTROL);
		obs_property_list_add_int(hotkeyList, "A", 'A');
		obs_property_list_add_int(hotkeyList, "D", 'D');
		obs_property_list_add_int(hotkeyList, "W", 'W');
		obs_property_list_add_int(hotkeyList, "S", 'S');
		obs_property_list_add_int(hotkeyList, "F1", VK_F1);
		obs_property_list_add_int(hotkeyList, "F2", VK_F2);
		obs_property_set_long_description(hotkeyList, "激活此配置的热键");

		snprintf(propName, sizeof(propName), "controller_type_%d", i);
		obs_property_t *controllerTypeList = obs_properties_add_list(props, propName, "控制方式", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
		obs_property_list_add_int(controllerTypeList, "Windows API", 0);
		obs_property_list_add_int(controllerTypeList, "MAKCU", 1);
		obs_property_list_add_int(controllerTypeList, "罗技/雷蛇驱动", 2);
			obs_property_list_add_int(controllerTypeList, "UU remote GvInput", 3);
			obs_property_list_add_int(controllerTypeList, "TencInput", 4);
			obs_property_list_add_int(controllerTypeList, "NtUserSendInput", 5);
		obs_property_list_add_int(controllerTypeList, "NtUserInjectMouse", 6);
		obs_property_list_add_int(controllerTypeList, "NtUserInjectPointer", 7);
        obs_property_set_long_description(controllerTypeList, "mouse control: WindowsAPI=system API, MAKCU=serial, Logi/Razer=kernel driver, GvInput=Netease WHQL HID, NtUserSendInput=direct NtUserSendInput call, NtUserInjectMouse=virtual pointer device injection, NtUserInjectPointer=low-level pointer injection");
		obs_property_set_modified_callback(controllerTypeList, onConfigChanged);

		snprintf(propName, sizeof(propName), "logi_driver_type_%d", i);
		obs_property_t *logiDriverTypeList = obs_properties_add_list(props, propName, "驱动子类型", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
		obs_property_list_add_int(logiDriverTypeList, "自动检测", 0);
		obs_property_list_add_int(logiDriverTypeList, "Logitech G HUB", 1);
		obs_property_list_add_int(logiDriverTypeList, "Logitech LGS", 2);
		obs_property_list_add_int(logiDriverTypeList, "Razer Synapse", 3);
		obs_property_set_long_description(logiDriverTypeList, "驱动子类型：自动检测优先尝试所有驱动，或强制指定特定驱动");
		obs_property_set_modified_callback(logiDriverTypeList, onConfigChanged);

		snprintf(propName, sizeof(propName), "makcu_port_%d", i);
		obs_property_t *makcuPortProp = obs_properties_add_text(props, propName, "MAKCU 端口", OBS_TEXT_DEFAULT);
		obs_property_set_long_description(makcuPortProp, "MAKCU串口端口号（如COM5）");

		snprintf(propName, sizeof(propName), "makcu_baud_rate_%d", i);
		obs_property_t *baudRateList = obs_properties_add_list(props, propName, "波特率", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
		obs_property_list_add_int(baudRateList, "9600", 9600);
		obs_property_list_add_int(baudRateList, "19200", 19200);
		obs_property_list_add_int(baudRateList, "38400", 38400);
		obs_property_list_add_int(baudRateList, "57600", 57600);
		obs_property_list_add_int(baudRateList, "115200", 115200);
		obs_property_list_add_int(baudRateList, "4000000 (4Mbps)", 4000000);
		obs_property_set_long_description(baudRateList, "MAKCU串口波特率");

		snprintf(propName, sizeof(propName), "p_min_%d", i);
		obs_property_t *pMinProp = obs_properties_add_float_slider(props, propName, "P最小值(远距离)", 0.00, 10.0, 0.01);
		obs_property_set_long_description(pMinProp, "远距离时使用的比例增益。距离越远增益越低(防过冲); 这是速度最「闷」的一端。建议只调 P最大值。");
		snprintf(propName, sizeof(propName), "p_max_%d", i);
		obs_property_t *pMaxProp = obs_properties_add_float_slider(props, propName, "P最大值(近距离)", 0.00, 10.0, 0.01);
		obs_property_set_long_description(pMaxProp, "★ 调这个就够了。近距离(准星快贴上目标)时使用的增益, 直接决定跟随速度。\n\n注意: P最小值 和 P最大值 不要设成同一个值 —— 两者相等会让「动态P增益」(近快远慢的智能调节)完全失效, 变成恒定P —— 表现为「怎么调都一样」。\n默认: 远 0.15 / 近 0.6");
		snprintf(propName, sizeof(propName), "p_slope_%d", i);
		obs_property_t *pSlopeProp = obs_properties_add_float_slider(props, propName, "P增长斜率", 0.00, 10, 0.01);
		obs_property_set_long_description(pSlopeProp, "距离-增益曲线斜率，控制P值随距离变化的敏感度");
		snprintf(propName, sizeof(propName), "d_%d", i);
		obs_property_t *dProp = obs_properties_add_float_slider(props, propName, "微分系数", 0.0, 10.0, 0.01);
		obs_property_set_long_description(dProp, "微分增益，控制对误差变化率的响应。值越大响应越快但容易抖动，值越小越平滑但锁定感弱。注意：改回原来的计算方式后，数值范围已调整");
		snprintf(propName, sizeof(propName), "i_%d", i);
		obs_property_t *iProp = obs_properties_add_float_slider(props, propName, "积分系数", 0.0, 2.0, 0.001);
		obs_property_set_long_description(iProp, "积分增益，用于消除稳态误差。值越大消除误差越快但容易超调，值越小越稳定但可能有残留误差");
		snprintf(propName, sizeof(propName), "derivative_filter_alpha_%d", i);
		obs_property_t *derivFilterProp = obs_properties_add_float_slider(props, propName, "微分滤波系数", 0.01, 1.00, 0.01);
		obs_property_set_long_description(derivFilterProp, "微分滤波系数，用于平滑D项，减少抖动");
		
		snprintf(propName, sizeof(propName), "adaptive_p_gain_rate_%d", i);
		obs_property_t *adaptPRateProp = obs_properties_add_float_slider(props, propName, "自适应P变化率", 0.001, 0.5, 0.001);
		obs_property_set_long_description(adaptPRateProp, "自适应P增益变化率（对应专业PID的预测参数），值越大P增益调整越快");
		
		snprintf(propName, sizeof(propName), "d_term_scale_%d", i);
		obs_property_t *dScaleProp = obs_properties_add_float_slider(props, propName, "D项缩放因子", 0.0, 1.0, 0.01);
		obs_property_set_long_description(dScaleProp, "D项缩放因子（对应专业PID的采样率），值越大D项影响越大");

		snprintf(propName, sizeof(propName), "integral_limit_%d", i);
		obs_property_t *intLimitProp = obs_properties_add_float_slider(props, propName, "积分限幅", 1.0, 500.0, 1.0);
		obs_property_set_long_description(intLimitProp, "积分项的上下限。防止积分饱和导致持续过冲; 目标长时间偏离时尤其重要");

		snprintf(propName, sizeof(propName), "integral_rate_%d", i);
		obs_property_t *intRateProp = obs_properties_add_float_slider(props, propName, "积分速率", 0.0, 5.0, 0.01);
		obs_property_set_long_description(intRateProp, "积分累加速度。越大消除稳态误差越快, 但过大易超调");

		snprintf(propName, sizeof(propName), "p_gain_ramp_initial_scale_%d", i);
		obs_property_t *pRampScaleProp = obs_properties_add_float_slider(props, propName, "锁定瞬间P缩放", 0.1, 2.0, 0.05);
		obs_property_set_long_description(pRampScaleProp, "刚锁定目标瞬间把P乘上的系数。1.0=不缩放; 调低可避免抢过头, 调高更激进");

		snprintf(propName, sizeof(propName), "p_gain_ramp_duration_%d", i);
		obs_property_t *pRampDurProp = obs_properties_add_float_slider(props, propName, "P渐入时长(秒)", 0.0, 2.0, 0.05);
		obs_property_set_long_description(pRampDurProp, "P从「锁定瞬间P缩放」线性过渡到 1.0 所需时间。0=瞬间完成(无渐入)");

		snprintf(propName, sizeof(propName), "target_y_offset_%d", i);
		obs_property_t *targetYOffsetProp = obs_properties_add_float_slider(props, propName, "Y轴目标偏移(%)", -50.0, 50.0, 1.0);
		obs_property_set_long_description(targetYOffsetProp, "目标Y轴偏移量（相对于目标框高度的百分比），正值向上偏移，负值向下偏移");
		snprintf(propName, sizeof(propName), "max_pixel_move_%d", i);
		obs_property_t *maxPixelMoveProp = obs_properties_add_float_slider(props, propName, "最大移动量", 0.0, 200.0, 1.0);
		obs_property_set_long_description(maxPixelMoveProp, "单次最大移动像素数，限制最大移动速度");
		snprintf(propName, sizeof(propName), "dead_zone_pixels_%d", i);
		obs_property_t *deadZoneProp = obs_properties_add_float_slider(props, propName, "瞄准死区", 0.0, 20.0, 0.5);
		obs_property_set_long_description(deadZoneProp, "瞄准死区，误差小于此值时不移动鼠标");

		snprintf(propName, sizeof(propName), "screen_offset_x_%d", i);
		obs_property_t *screenOffsetXProp = obs_properties_add_int(props, propName, "屏幕偏移X", 0, 3840, 1);
		obs_property_set_long_description(screenOffsetXProp, "屏幕中心X轴偏移量，用于校准瞄准点");
		snprintf(propName, sizeof(propName), "screen_offset_y_%d", i);
		obs_property_t *screenOffsetYProp = obs_properties_add_int(props, propName, "屏幕偏移Y", 0, 2160, 1);
		obs_property_set_long_description(screenOffsetYProp, "屏幕中心Y轴偏移量，用于校准瞄准点");
		snprintf(propName, sizeof(propName), "screen_width_%d", i);
		obs_property_t *screenWidthProp = obs_properties_add_int(props, propName, "屏幕宽度", 0, 3840, 1);
		obs_property_set_long_description(screenWidthProp, "屏幕分辨率宽度，0表示自动检测");
		snprintf(propName, sizeof(propName), "screen_height_%d", i);
		obs_property_t *screenHeightProp = obs_properties_add_int(props, propName, "屏幕高度", 0, 2160, 1);
		obs_property_set_long_description(screenHeightProp, "屏幕分辨率高度，0表示自动检测");

		snprintf(propName, sizeof(propName), "enable_y_axis_unlock_%d", i);
		obs_property_t *enableYUnlockProp = obs_properties_add_bool(props, propName, "启用长按解锁Y轴");
		obs_property_set_long_description(enableYUnlockProp, "长按热键一段时间后临时解锁Y轴移动");
		snprintf(propName, sizeof(propName), "y_axis_unlock_delay_%d", i);
		obs_property_t *yUnlockDelayProp = obs_properties_add_int_slider(props, propName, "Y 轴解锁延迟 (ms)", 100, 2000, 50);
		obs_property_set_long_description(yUnlockDelayProp, "Y轴解锁延迟时间（毫秒）");

		// 自动扳机分组（可折叠）
		snprintf(propName, sizeof(propName), "auto_trigger_group_%d", i);
		obs_properties_t *autoTriggerProps = obs_properties_create();
		snprintf(propName, sizeof(propName), "trigger_radius_%d", i);
		obs_property_t *triggerRadiusProp = obs_properties_add_int_slider(autoTriggerProps, propName, "扳机触发半径(像素)", 1, 50, 1);
		obs_property_set_long_description(triggerRadiusProp, "自动扳机触发半径（像素）");
		snprintf(propName, sizeof(propName), "trigger_cooldown_%d", i);
		obs_property_t *triggerCooldownProp = obs_properties_add_int_slider(autoTriggerProps, propName, "扳机冷却时间(ms)", 50, 1000, 50);
		obs_property_set_long_description(triggerCooldownProp, "两次自动点击之间的最小间隔（毫秒）");
		snprintf(propName, sizeof(propName), "trigger_fire_delay_%d", i);
		obs_property_t *triggerFireDelayProp = obs_properties_add_int_slider(autoTriggerProps, propName, "开火延时(ms)", 0, 500, 10);
		obs_property_set_long_description(triggerFireDelayProp, "检测到目标后延迟多久开火（毫秒）");
		snprintf(propName, sizeof(propName), "trigger_fire_duration_%d", i);
		obs_property_t *triggerFireDurationProp = obs_properties_add_int_slider(autoTriggerProps, propName, "开火时长(ms)", 10, 500, 10);
		obs_property_set_long_description(triggerFireDurationProp, "鼠标按下持续时间（毫秒）");
		snprintf(propName, sizeof(propName), "trigger_interval_%d", i);
		obs_property_t *triggerIntervalProp = obs_properties_add_int_slider(autoTriggerProps, propName, "间隔设置(ms)", 10, 500, 10);
		obs_property_set_long_description(triggerIntervalProp, "自动扳机触发间隔（毫秒）");
		snprintf(propName, sizeof(propName), "enable_trigger_delay_random_%d", i);
		obs_property_t *enableTriggerDelayRandomProp = obs_properties_add_bool(autoTriggerProps, propName, "启用随机延时");
		obs_property_set_long_description(enableTriggerDelayRandomProp, "启用随机开火延时，增加不可预测性");
		snprintf(propName, sizeof(propName), "trigger_delay_random_min_%d", i);
		obs_property_t *triggerDelayRandomMinProp = obs_properties_add_int_slider(autoTriggerProps, propName, "随机延时下限(ms)", 0, 200, 5);
		obs_property_set_long_description(triggerDelayRandomMinProp, "随机开火延时的下限");
		snprintf(propName, sizeof(propName), "trigger_delay_random_max_%d", i);
		obs_property_t *triggerDelayRandomMaxProp = obs_properties_add_int_slider(autoTriggerProps, propName, "随机延时上限(ms)", 0, 200, 5);
		obs_property_set_long_description(triggerDelayRandomMaxProp, "随机开火延时的上限");
		snprintf(propName, sizeof(propName), "enable_trigger_duration_random_%d", i);
		obs_property_t *enableTriggerDurationRandomProp = obs_properties_add_bool(autoTriggerProps, propName, "启用随机时长");
		obs_property_set_long_description(enableTriggerDurationRandomProp, "启用随机开火时长");
		snprintf(propName, sizeof(propName), "trigger_duration_random_min_%d", i);
		obs_property_t *triggerDurationRandomMinProp = obs_properties_add_int_slider(autoTriggerProps, propName, "随机时长下限(ms)", 0, 200, 5);
		obs_property_set_long_description(triggerDurationRandomMinProp, "随机开火时长的下限");
		snprintf(propName, sizeof(propName), "trigger_duration_random_max_%d", i);
		obs_property_t *triggerDurationRandomMaxProp = obs_properties_add_int_slider(autoTriggerProps, propName, "随机时长上限(ms)", 0, 200, 5);
		obs_property_set_long_description(triggerDurationRandomMaxProp, "随机开火时长的上限");
		snprintf(propName, sizeof(propName), "trigger_move_compensation_%d", i);
		obs_property_t *triggerMoveCompensationProp = obs_properties_add_int_slider(autoTriggerProps, propName, "移动补偿(像素)", 0, 100, 1);
		obs_property_set_long_description(triggerMoveCompensationProp, "移动补偿像素数，用于补偿鼠标移动时的延迟");
		snprintf(propName, sizeof(propName), "auto_trigger_group_%d", i);
		obs_properties_add_group(props, propName, "自动扳机", OBS_GROUP_CHECKABLE, autoTriggerProps);

		// 积分参数设置
		snprintf(propName, sizeof(propName), "recoil_group_%d", i);
		obs_properties_t *recoilProps = obs_properties_create();
		snprintf(propName, sizeof(propName), "recoil_strength_%d", i);
		obs_property_t *recoilStrengthProp = obs_properties_add_float_slider(recoilProps, propName, "压枪强度(像素)", 0.0, 50.0, 1.0);
		obs_property_set_long_description(recoilStrengthProp, "每次压枪移动的像素数，值越大压枪幅度越大");
		snprintf(propName, sizeof(propName), "recoil_speed_%d", i);
		obs_property_t *recoilSpeedProp = obs_properties_add_int_slider(recoilProps, propName, "压枪速度(ms)", 1, 100, 1);
		obs_property_set_long_description(recoilSpeedProp, "压枪移动的时间间隔（毫秒），值越小压枪频率越高");
		snprintf(propName, sizeof(propName), "recoil_pid_gain_scale_%d", i);
		obs_property_t *recoilPidGainScaleProp = obs_properties_add_float_slider(recoilProps, propName, "压枪时Y轴PID增益", 0.0, 1.0, 0.05);
		obs_property_set_long_description(recoilPidGainScaleProp, "压枪时Y轴PID控制的增益系数，0表示完全禁用Y轴PID，1表示保持原增益");
		snprintf(propName, sizeof(propName), "recoil_group_%d", i);
		obs_properties_add_group(props, propName, "后坐力控制", OBS_GROUP_CHECKABLE, recoilProps);
	}

	// 预测器配置组
	for (int i = 0; i < 5; i++) {
		char propName[64];
		
		// 导数预测器分组（可折叠）
		snprintf(propName, sizeof(propName), "derivative_predictor_group_%d", i);
		obs_properties_t *derivPredProps = obs_properties_create();
		
		snprintf(propName, sizeof(propName), "prediction_weight_x_%d", i);
		obs_property_t *predictionWeightXProp = obs_properties_add_float_slider(derivPredProps, propName, "导数预测权重X", 0.0f, 1.0f, 0.1f);
		obs_property_set_long_description(predictionWeightXProp, "导数预测器在X轴的融合权重，值越大预测效果越强");
		
		snprintf(propName, sizeof(propName), "prediction_weight_y_%d", i);
		obs_property_t *predictionWeightYProp = obs_properties_add_float_slider(derivPredProps, propName, "导数预测权重Y", 0.0f, 1.0f, 0.1f);
		obs_property_set_long_description(predictionWeightYProp, "导数预测器在Y轴的融合权重，值越大预测效果越强");
		
		snprintf(propName, sizeof(propName), "max_prediction_time_%d", i);
		obs_property_t *maxPredTimeProp = obs_properties_add_float_slider(derivPredProps, propName, "最大预测时间(秒)", 0.01f, 0.3f, 0.01f);
		obs_property_set_long_description(maxPredTimeProp, "预测的最大时间范围，值越大预测越远但误差越大，建议0.05-0.15");
		
		snprintf(propName, sizeof(propName), "derivative_predictor_group_%d", i);
		obs_properties_add_group(props, propName, "导数预测器", OBS_GROUP_CHECKABLE, derivPredProps);

		// 延迟补偿与预测限幅（预测页独立控件，作用于所有预测器）
		snprintf(propName, sizeof(propName), "mouse_latency_ms_%d", i);
		obs_property_t *mouseLatProp = obs_properties_add_int_slider(props, propName, "执行延迟(ms)", 0, 100, 1);
		obs_property_set_long_description(mouseLatProp, "鼠标输出→游戏响应→下一帧画面反馈的延迟估计。预测外推h = 检测年龄 + 此值。默认15ms，可后续实测标定");

		snprintf(propName, sizeof(propName), "max_prediction_pixels_%d", i);
		obs_property_t *maxPredPixProp = obs_properties_add_int_slider(props, propName, "预测限幅(像素)", 0, 200, 1);
		obs_property_set_long_description(maxPredPixProp, "提前量最大像素数。防YOLO误检/速度估计爆炸导致大幅过冲。0=不限幅。默认30");
	}

// Smith预估器分组（CHECKABLE 组勾选即启用，无内层冗余 enabled）
		for (int i = 0; i < 5; i++) {
			char propName[64];
			obs_properties_t *smithProps = obs_properties_create();

			snprintf(propName, sizeof(propName), "smith_model_gain_%d", i);
			obs_property_t *smithGainProp = obs_properties_add_float_slider(smithProps, propName, "模型增益K", 0.1f, 5.0f, 0.1f);
			obs_property_set_long_description(smithGainProp, "被控对象静态增益，默认1.0。勾选组标题启用Smith");

			snprintf(propName, sizeof(propName), "smith_model_tau_%d", i);
			obs_property_t *smithTauProp = obs_properties_add_float_slider(smithProps, propName, "预估纯滞后τ(秒)", 0.005f, 0.2f, 0.005f);
			obs_property_set_long_description(smithTauProp, "手动指定纯滞后时间。若开启自动τ则忽略此值");

			snprintf(propName, sizeof(propName), "smith_auto_tau_%d", i);
			obs_property_t *smithAutoTauProp = obs_properties_add_bool(smithProps, propName, "自动τ(使用实测推理延迟)");
			obs_property_set_long_description(smithAutoTauProp, "自动用 avgInferenceTimeMs 作为纯滞后τ，推荐开启");

			snprintf(propName, sizeof(propName), "smith_predictor_group_%d", i);
			obs_properties_add_group(props, propName, "Smith预估器", OBS_GROUP_CHECKABLE, smithProps);
		}

		// IMM交互多模型滤波器（陈金广《目标跟踪系统中的滤波方法》）
	for (int i = 0; i < 5; i++) {
		char immPropName[64];
		snprintf(immPropName, sizeof(immPropName), "imm_filter_group_%d", i);
		obs_properties_t *immProps = obs_properties_create();

		snprintf(immPropName, sizeof(immPropName), "imm_enabled_%d", i);
		obs_property_t *immEnabledProp = obs_properties_add_bool(immProps, immPropName, "IMM交互多模型预测");
		obs_property_set_long_description(immEnabledProp, "CV匀速+CA匀加速+CT转弯三模型并行，自动择优。替代DerivativePredictor");

		snprintf(immPropName, sizeof(immPropName), "imm_process_noise_pos_%d", i);
		obs_property_t *immQPosProp = obs_properties_add_float_slider(immProps, immPropName, "过程噪声(位置)", 0.01f, 2.0f, 0.01f);
		obs_property_set_long_description(immQPosProp, "位置不确定性。越小→跟踪越平滑但滞后。默认0.1");

		snprintf(immPropName, sizeof(immPropName), "imm_process_noise_vel_%d", i);
		obs_property_t *immQVelProp = obs_properties_add_float_slider(immProps, immPropName, "过程噪声(速度)", 0.1f, 5.0f, 0.1f);
		obs_property_set_long_description(immQVelProp, "速度不确定性。越大→对变速目标越灵敏。默认0.5");

		snprintf(immPropName, sizeof(immPropName), "imm_process_noise_acc_%d", i);
		obs_property_t *immQAccProp = obs_properties_add_float_slider(immProps, immPropName, "过程噪声(加速度)", 0.1f, 10.0f, 0.1f);
		obs_property_set_long_description(immQAccProp, "加速度不确定性。CA模型使用。越大→对急停起跑越灵敏。默认1.0");

		snprintf(immPropName, sizeof(immPropName), "imm_process_noise_turn_%d", i);
		obs_property_t *immQTurnProp = obs_properties_add_float_slider(immProps, immPropName, "过程噪声(转弯角速)", 0.01f, 1.0f, 0.01f);
		obs_property_set_long_description(immQTurnProp, "转弯不确定性。CT模型使用。越大→对走位越灵敏。默认0.1");

		snprintf(immPropName, sizeof(immPropName), "imm_measurement_noise_x_%d", i);
		obs_property_t *immRXProp = obs_properties_add_float_slider(immProps, immPropName, "测量噪声(X)", 0.1f, 10.0f, 0.1f);
		obs_property_set_long_description(immRXProp, "X轴测量噪声。越大→更依赖预测而非观测。默认1.0");

		snprintf(immPropName, sizeof(immPropName), "imm_measurement_noise_y_%d", i);
		obs_property_t *immRYProp = obs_properties_add_float_slider(immProps, immPropName, "测量噪声(Y)", 0.1f, 10.0f, 0.1f);
		obs_property_set_long_description(immRYProp, "Y轴测量噪声。越大→更依赖预测而非观测。默认1.0");

		snprintf(immPropName, sizeof(immPropName), "imm_filter_group_%d", i);
		obs_properties_add_group(props, immPropName, "IMM交互多模型", OBS_GROUP_CHECKABLE, immProps);
	}

		// 变分贝叶斯鲁棒滤波器（VB-AKF，Särkkä & Nummenmaa 2009）
	for (int i = 0; i < 5; i++) {
		char vbPropName[64];
		snprintf(vbPropName, sizeof(vbPropName), "vb_filter_group_%d", i);
		obs_properties_t *vbProps = obs_properties_create();

		snprintf(vbPropName, sizeof(vbPropName), "vb_rho_%d", i);
		obs_property_t *vbRhoProp = obs_properties_add_float_slider(vbProps, vbPropName, "遗忘因子ρ", 0.5f, 0.999f, 0.001f);
		obs_property_set_long_description(vbRhoProp, "R估计时变跟踪速度。越大→越平滑，越小→越跟手。默认0.97，一般不用改");

		snprintf(vbPropName, sizeof(vbPropName), "vb_outlier_gate_%d", i);
		obs_property_t *vbGateProp = obs_properties_add_float_slider(vbProps, vbPropName, "野值门限(σ倍数)", 0.0f, 10.0f, 0.1f);
		obs_property_set_long_description(vbGateProp, "新息超过门限则Huber截断，检测框瞬跳不会打飞状态。0=关闭。默认4");

		snprintf(vbPropName, sizeof(vbPropName), "vb_filter_group_%d", i);
		obs_properties_add_group(props, vbPropName, "变分贝叶斯鲁棒滤波", OBS_GROUP_CHECKABLE, vbProps);
	}

		// 贝塞尔曲线移动分组
	for (int i = 0; i < 5; i++) {
		char propName[64];
		
		// 贝塞尔曲线移动分组（可折叠）
		snprintf(propName, sizeof(propName), "bezier_movement_group_%d", i);
		obs_properties_t *bezierProps = obs_properties_create();
		
		snprintf(propName, sizeof(propName), "bezier_curvature_%d", i);
		obs_property_t *bezierCurvatureProp = obs_properties_add_float_slider(bezierProps, propName, "曲线弯曲程度", 0.0f, 1.0f, 0.05f);
		obs_property_set_long_description(bezierCurvatureProp, "贝塞尔曲线的弯曲程度，值越大曲线越弯曲");
		
		snprintf(propName, sizeof(propName), "bezier_randomness_%d", i);
		obs_property_t *bezierRandomnessProp = obs_properties_add_float_slider(bezierProps, propName, "随机程度", 0.0f, 0.5f, 0.05f);
		obs_property_set_long_description(bezierRandomnessProp, "曲线的随机程度，值越大每次移动的轨迹越不固定");
		
		snprintf(propName, sizeof(propName), "bezier_movement_group_%d", i);
		obs_properties_add_group(props, propName, "贝塞尔曲线移动", OBS_GROUP_CHECKABLE, bezierProps);
		
		// GhostTracker曲线轨迹参数
		obs_properties_t *ghostProps = obs_properties_create();
		
		snprintf(propName, sizeof(propName), "ghost_curvature_%d", i);
		obs_property_t *ghostCurvProp = obs_properties_add_float_slider(ghostProps, propName, "曲线强度", 0.0f, 1.0f, 0.05f);
		obs_property_set_long_description(ghostCurvProp, "曲线轨迹的弯曲强度，值越大曲线越弯曲");
		
		snprintf(propName, sizeof(propName), "ghost_noise_intensity_%d", i);
		obs_property_t *ghostNoiseProp = obs_properties_add_float_slider(ghostProps, propName, "噪声强度", 0.0f, 30.0f, 1.0f);
		obs_property_set_long_description(ghostNoiseProp, "Perlin噪声的最大像素偏移，模拟手部抖动");
		
		snprintf(propName, sizeof(propName), "ghost_vertical_snap_%d", i);
		obs_property_t *ghostSnapProp = obs_properties_add_float_slider(ghostProps, propName, "垂直吸附比例", 1.0f, 10.0f, 0.5f);
		obs_property_set_long_description(ghostSnapProp, "垂直方向吸附阈值，值越大越容易锁定垂直轨道");
		
		snprintf(propName, sizeof(propName), "ghost_noise_freq_%d", i);
		obs_property_t *ghostFreqProp = obs_properties_add_float_slider(ghostProps, propName, "噪声频率", 0.1f, 2.0f, 0.1f);
		obs_property_set_long_description(ghostFreqProp, "Perlin噪声的变化频率，值越大抖动越快");
		
		snprintf(propName, sizeof(propName), "ghost_tracker_group_%d", i);
		obs_properties_add_group(props, propName, "曲线轨迹(GhostTracker)", OBS_GROUP_CHECKABLE, ghostProps);
		
	}

	obs_property_t *testMakcuProp = obs_properties_add_button(props, "test_makcu_connection", "测试 MAKCU 连接 (会移动鼠标)", testMAKCUConnection);
	obs_property_set_long_description(testMakcuProp,
		"诊断 MAKCU 连接。点击后会实际发送一串 Z 字形移动指令 —— "
		"如果光标动了, 说明串口通、固件在执行、接线与供电都正常。\n\n"
		"测试会复用当前已激活的连接(如果该配置槽已在运行), 不会抢占串口。\n"
		"弹窗会报告: 串口号 / 波特率 / 固件版本 / VID:PID / 移动帧成功率。");

	obs_properties_add_group(props, "tracking_group", "目标追踪设置", OBS_GROUP_NORMAL, nullptr);
	obs_property_t *iouThresholdProp = obs_properties_add_float_slider(props, "iou_threshold", "IoU阈值", 0.1, 0.9, 0.05);
	obs_property_set_long_description(iouThresholdProp, "目标追踪的IoU阈值，用于判断是否是同一目标");
	obs_property_t *maxLostFramesProp = obs_properties_add_int_slider(props, "max_lost_frames", "最大丢失帧数", 0, 30, 1);
	obs_property_set_long_description(maxLostFramesProp, "目标丢失多少帧后放弃追踪");
	obs_property_t *targetSwitchDelayProp = obs_properties_add_int_slider(props, "target_switch_delay", "转火延迟(ms)", 0, 1500, 50);
	obs_property_set_long_description(targetSwitchDelayProp, "切换目标前的延迟时间（毫秒）");
	obs_property_t *targetSwitchToleranceProp = obs_properties_add_float_slider(props, "target_switch_tolerance", "切换容差", 0.0, 0.5, 0.05);
	obs_property_set_long_description(targetSwitchToleranceProp, "切换目标的容差，防止频繁切换");
	
	// 多指标融合追踪权重
	obs_property_t *trackingWeightIouProp = obs_properties_add_float_slider(props, "tracking_weight_iou", "IoU权重", 0.0, 1.0, 0.05);
	obs_property_set_long_description(trackingWeightIouProp, "IoU距离在目标匹配中的权重，值越大越重视检测框重叠度");
	obs_property_t *trackingWeightCenterProp = obs_properties_add_float_slider(props, "tracking_weight_center", "中心点权重", 0.0, 1.0, 0.05);
	obs_property_set_long_description(trackingWeightCenterProp, "中心点距离在目标匹配中的权重，值越大越重视目标位置");
	obs_property_t *trackingWeightAspectProp = obs_properties_add_float_slider(props, "tracking_weight_aspect", "宽高比权重", 0.0, 1.0, 0.05);
	obs_property_set_long_description(trackingWeightAspectProp, "宽高比距离在目标匹配中的权重，值越大越重视目标形状");
	obs_property_t *trackingWeightAreaProp = obs_properties_add_float_slider(props, "tracking_weight_area", "面积权重", 0.0, 1.0, 0.05);
	obs_property_set_long_description(trackingWeightAreaProp, "面积距离在目标匹配中的权重，值越大越重视目标大小");
	
	// 重识别设置
	obs_property_t *maxReidentifyFramesProp = obs_properties_add_int_slider(props, "max_reidentify_frames", "重识别帧数", 0, 60, 5);
	obs_property_set_long_description(maxReidentifyFramesProp, "目标丢失后保留重识别的最大帧数，超过则完全放弃");
	obs_property_t *reidentifyCenterThresholdProp = obs_properties_add_float_slider(props, "reidentify_center_threshold", "重识别距离阈值", 0.01, 0.3, 0.01);
	obs_property_set_long_description(reidentifyCenterThresholdProp, "重识别时中心点距离阈值，距离小于此值认为是同一目标");
	
	obs_properties_add_group(props, "floating_window_group", obs_module_text("FloatingWindow"), OBS_GROUP_NORMAL, nullptr);
	obs_property_t *showFloatingWindowProp = obs_properties_add_bool(props, "show_floating_window", obs_module_text("ShowFloatingWindow"));
	obs_property_set_long_description(showFloatingWindowProp, "显示独立的预览窗口");
	obs_property_t *floatingWindowWidthProp = obs_properties_add_int_slider(props, "floating_window_width", obs_module_text("WindowWidth"), 320, 1920, 10);
	obs_property_set_long_description(floatingWindowWidthProp, "浮动窗口的宽度");
	obs_property_t *floatingWindowHeightProp = obs_properties_add_int_slider(props, "floating_window_height", obs_module_text("WindowHeight"), 240, 1080, 10);
	obs_property_set_long_description(floatingWindowHeightProp, "浮动窗口的高度");
	obs_property_t *showPidDebugWindowProp = obs_properties_add_bool(props, "show_pid_debug_window", "显示PID调试曲线");
	obs_property_set_long_description(showPidDebugWindowProp, "在浮动窗口中显示PID调试曲线，方便调整参数");
	obs_property_t *showTrackIdProp = obs_properties_add_bool(props, "show_track_id_in_floating_window", "显示目标ID");
	obs_property_set_long_description(showTrackIdProp, "在浮动窗口中显示目标追踪ID");

	obs_properties_add_group(props, "config_management_group", "配置管理", OBS_GROUP_NORMAL, nullptr);
	obs_properties_add_button(props, "save_config", "保存配置", saveConfigCallback);
	obs_properties_add_button(props, "load_config", "加载配置", loadConfigCallback);
	
#endif

	obs_properties_add_text(props, "avg_inference_time", obs_module_text("AvgInferenceTime"), OBS_TEXT_INFO);
	obs_properties_add_text(props, "detected_objects", obs_module_text("DetectedObjects"), OBS_TEXT_INFO);

	// 页面6: PID参数 - 算法选择放在最上面
	// 算法选择（全局）
	obs_property_t *algorithmTypeList = obs_properties_add_list(props, "algorithm_type_global", "控制算法", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(algorithmTypeList, "高级PID (动态P增益+卡尔曼级联)", 0);
	obs_property_list_add_int(algorithmTypeList, "AiMod PID (双卡尔曼+atan2限幅)", 1);
	obs_property_list_add_int(algorithmTypeList, "云台视觉伺服 (DelayCompensator)", 10);
	obs_property_set_long_description(algorithmTypeList,
		"选择控制算法："
		"高级PID —— 动态P增益(按距离调节) + 自适应D + 卡尔曼输出级联, 响应快、跟随紧；"
		"AiMod PID —— 双卡尔曼 + atan2限幅 + kp/ki积分自适应, 参数复用下方『卡尔曼PID配置』组(Kp 默认 25/30)；"
		"云台视觉伺服 —— DelayCompensator 两轴独立闭环, 负责延迟补偿与速度前馈, 输出整数 counts 驱动执行器。"
		"前两者的滤波与预测器在页面6『预测与滤波』中配置。");
	obs_property_set_modified_callback(algorithmTypeList, onConfigChanged);

	// 云台视觉伺服 (DelayCompensator) 参数组
	obs_properties_t *delayServoProps = obs_properties_create();
	obs_property_t *delayLatencyProp = obs_properties_add_float_slider(delayServoProps, "delay_latency_ms", "链路延迟 (ms)", 0.1f, 150.0f, 0.1f);
	obs_property_set_long_description(delayLatencyProp, "GmcProbe 实测链路延迟(ms)。内部自动乘 1.15 安全系数，并参与双轴在线自校准（上限 150ms）");
	obs_property_t *delayPpcXProp = obs_properties_add_float_slider(delayServoProps, "delay_ppc_x", "X轴 像素/计数", 0.01f, 20.0f, 0.01f);
	obs_property_set_long_description(delayPpcXProp, "X轴单位驱动计数对应的画面像素移动量 (GmcProbe gainX)");
	obs_property_t *delayPpcYProp = obs_properties_add_float_slider(delayServoProps, "delay_ppc_y", "Y轴 像素/计数", 0.01f, 20.0f, 0.01f);
	obs_property_set_long_description(delayPpcYProp, "Y轴单位驱动计数对应的画面像素移动量 (GmcProbe gainY)");
	obs_property_t *delayAlphaProp = obs_properties_add_float_slider(delayServoProps, "delay_response_alpha", "比例响应增益", 0.05f, 5.0f, 0.01f);
	obs_property_set_long_description(delayAlphaProp, "DelayCompensator responseAlpha：比例响应增益，默认 1.0");
	obs_property_t *delayCompProp = obs_properties_add_float_slider(delayServoProps, "delay_compensation_strength", "速度前馈强度", 0.0f, 5.0f, 0.01f);
	obs_property_set_long_description(delayCompProp, "DelayCompensator compensationStrength：前馈速度预判强度，0=关闭，默认 1.0");
	obs_property_t *delaySoftProp = obs_properties_add_float_slider(delayServoProps, "delay_soft_start_rate", "软启动平滑率", 0.05f, 5.0f, 0.01f);
	obs_property_set_long_description(delaySoftProp, "DelayCompensator softStartRate：闭环启动软启动平滑率，1=全速，默认 1.0");
	obs_properties_add_button(delayServoProps, "delay_calibration_btn", "启动/停止 GmcProbe 标定（点击后 5 秒开始，脉冲 40 counts × 6 轮）", delayCalibrationButton);
	obs_properties_add_group(props, "delay_servo_group", "云台视觉伺服 (DelayCompensator)", OBS_GROUP_NORMAL, delayServoProps);
	
	// 专业PID参数组
	obs_properties_add_group(props, "external_pid_group", "卡尔曼PID配置 (专业PID / AiModPID 共用)", OBS_GROUP_NORMAL, nullptr);
	obs_property_t *extKpXProp = obs_properties_add_float_slider(props, "external_kp_x", "X轴-Kp", 0.0, 100.0, 0.01);
	obs_property_set_long_description(extKpXProp, "卡尔曼PID X轴比例系数");
	obs_property_t *extKiXProp = obs_properties_add_float_slider(props, "external_ki_x", "X轴-Ki", 0.0, 5.0, 0.001);
	obs_property_set_long_description(extKiXProp, "卡尔曼PID X轴积分系数");
	obs_property_t *extKdXProp = obs_properties_add_float_slider(props, "external_kd_x", "X轴-Kd", 0.0, 100.0, 0.01);
	obs_property_set_long_description(extKdXProp, "卡尔曼PID X轴微分系数");
	obs_property_t *extKpYProp = obs_properties_add_float_slider(props, "external_kp_y", "Y轴-Kp", 0.0, 100.0, 0.01);
	obs_property_set_long_description(extKpYProp, "卡尔曼PID Y轴比例系数");
	obs_property_t *extKiYProp = obs_properties_add_float_slider(props, "external_ki_y", "Y轴-Ki", 0.0, 5.0, 0.001);
	obs_property_set_long_description(extKiYProp, "卡尔曼PID Y轴积分系数");
	obs_property_t *extKdYProp = obs_properties_add_float_slider(props, "external_kd_y", "Y轴-Kd", 0.0, 100.0, 0.01);
	obs_property_set_long_description(extKdYProp, "卡尔曼PID Y轴微分系数");
	obs_property_t *extPredictXProp = obs_properties_add_float_slider(props, "external_predict_x", "X轴-预测参数", 0.0, 5.0, 0.01);
	obs_property_set_long_description(extPredictXProp, "卡尔曼PID X轴预测参数");
	obs_property_t *extPredictYProp = obs_properties_add_float_slider(props, "external_predict_y", "Y轴-预测参数", 0.0, 5.0, 0.01);
	obs_property_set_long_description(extPredictYProp, "卡尔曼PID Y轴预测参数");
	obs_property_t *extRateXProp = obs_properties_add_float_slider(props, "external_rate_x", "X轴-采样率", 0.0, 1.0, 0.001);
	obs_property_set_long_description(extRateXProp, "卡尔曼PID X轴采样率");
	obs_property_t *extRateYProp = obs_properties_add_float_slider(props, "external_rate_y", "Y轴-采样率", 0.0, 1.0, 0.001);
	obs_property_set_long_description(extRateYProp, "卡尔曼PID Y轴采样率");
	obs_property_t *extKiModeProp = obs_properties_add_int_slider(props, "external_ki_mode", "积分模式", 0, 1, 1);
	obs_property_set_long_description(extKiModeProp, "积分模式: 0=标准积分, 1=自适应积分");
	obs_property_t *extKpLimitProp = obs_properties_add_float_slider(props, "external_kp_limit", "P项限幅", 0.0, 10000.0, 1.0);
	obs_property_set_long_description(extKpLimitProp, "P项输出限幅，0=不限幅");
	obs_property_t *extKiLimitProp = obs_properties_add_float_slider(props, "external_ki_limit", "I项限幅", 0.0, 10000.0, 1.0);
	obs_property_set_long_description(extKiLimitProp, "I项输出限幅，0=不限幅");
	obs_property_t *extKdLimitProp = obs_properties_add_float_slider(props, "external_kd_limit", "D项限幅", 0.0, 10000.0, 1.0);
	obs_property_set_long_description(extKdLimitProp, "D项输出限幅，0=不限幅");
	obs_property_t *extOutputLimitProp = obs_properties_add_float_slider(props, "external_output_limit", "总输出限幅", 0.0, 10000.0, 1.0);
	obs_property_set_long_description(extOutputLimitProp, "总输出限幅，0=不限幅");
	obs_property_t *extKiRateProp = obs_properties_add_float_slider(props, "external_ki_rate", "积分速率", 0.0, 1.0, 0.001);
	obs_property_set_long_description(extKiRateProp, "卡尔曼滤波器采样率，影响积分和平滑");
	obs_property_t *extKiDeadbandProp = obs_properties_add_float_slider(props, "external_ki_deadband", "积分死区", 0.0, 10.0, 0.01);
	obs_property_set_long_description(extKiDeadbandProp, "误差变化超过此值时重置状态");


		// 自适应PID控制器配置 (全局，算法切换时显示)
		obs_properties_t *adaptivePidProps = obs_properties_create();
		obs_property_t *adaptKpProp = obs_properties_add_float_slider(adaptivePidProps, "adaptive_pid_kp", "比例增益 Kp", 0.0f, 5.0f, 0.01f);
		obs_property_set_long_description(adaptKpProp, "位置式PID比例系数，默认1.0");
		obs_property_t *adaptKiProp = obs_properties_add_float_slider(adaptivePidProps, "adaptive_pid_ki", "积分增益 Ki", 0.0f, 1.0f, 0.001f);
		obs_property_set_long_description(adaptKiProp, "积分系数，消除稳态误差，默认0.1");
		obs_property_t *adaptKdProp = obs_properties_add_float_slider(adaptivePidProps, "adaptive_pid_kd", "微分增益 Kd", 0.0f, 1.0f, 0.001f);
		obs_property_set_long_description(adaptKdProp, "微分系数，抑制超调，默认0.05");
		obs_property_t *adaptDzProp = obs_properties_add_float_slider(adaptivePidProps, "adaptive_pid_dead_zone", "输入死区", 0.0f, 10.0f, 0.01f);
		obs_property_set_long_description(adaptDzProp, "误差小于此值时置零，避免微小抖动，默认0.3");
		obs_property_t *adaptILimitProp = obs_properties_add_float_slider(adaptivePidProps, "adaptive_pid_integral_limit", "积分限幅", 1.0f, 500.0f, 1.0f);
		obs_property_set_long_description(adaptILimitProp, "积分累积限幅，防止积分饱和，默认100.0");
		obs_property_t *adaptIDzProp = obs_properties_add_float_slider(adaptivePidProps, "adaptive_pid_integral_deadzone", "积分死区", 0.0f, 10.0f, 0.01f);
		obs_property_set_long_description(adaptIDzProp, "积分累积小于此值时忽略积分项，默认1.0");
		obs_property_t *adaptIGainThrProp = obs_properties_add_float_slider(adaptivePidProps, "adaptive_pid_integral_gain_threshold", "积分自适应阈值", 1.0f, 200.0f, 1.0f);
		obs_property_set_long_description(adaptIGainThrProp, "误差小于此值时积分增强，大于时衰减，默认50.0");
		obs_property_t *adaptIGainRateProp = obs_properties_add_float_slider(adaptivePidProps, "adaptive_pid_integral_gain_rate", "积分自适应速率", 0.001f, 0.1f, 0.001f);
		obs_property_set_long_description(adaptIGainRateProp, "积分增益自适应调整速率，默认0.015");
		obs_property_t *adaptOutLimitProp = obs_properties_add_float_slider(adaptivePidProps, "adaptive_pid_output_limit", "输出限幅", 1.0f, 200.0f, 1.0f);
		obs_property_set_long_description(adaptOutLimitProp, "单帧输出最大值，默认10.0");
		obs_properties_add_group(props, "adaptive_pid_controller_group", "自适应PID 控制器配置", OBS_GROUP_NORMAL, adaptivePidProps);

		// === 目标选择评分权重（距离/置信度/类别优先级）===
		// 归属页面5(追踪与高级): 与目标追踪/重识别同域, 决定"选哪个目标"
		obs_properties_t *targetScoreProps = obs_properties_create();
		obs_property_t *tswDistProp = obs_properties_add_float_slider(targetScoreProps, "target_score_weight_dist", "评分权重·距离", 0.0f, 3.0f, 0.05f);
		obs_property_t *tswConfProp = obs_properties_add_float_slider(targetScoreProps, "target_score_weight_conf", "评分权重·置信度", 0.0f, 3.0f, 0.05f);
		obs_property_t *tswClassProp = obs_properties_add_float_slider(targetScoreProps, "target_score_weight_class", "评分权重·类别优先级", 0.0f, 3.0f, 0.05f);
		obs_property_t *tswPriorityProp = obs_properties_add_text(targetScoreProps, "target_class_priority_text", "各类别优先级(与目标类别同序, 逗号分隔)", OBS_TEXT_DEFAULT);
		obs_property_set_long_description(tswDistProp, "目标选择打分权重。距离分=1/(1+距离*0.01)。默认 0.6/0.4/0.3,类别权重置0可退回纯距离+置信度");
		obs_property_set_long_description(tswConfProp, "置信度在目标选择中的权重。越大越倾向选高置信度目标");
		obs_property_set_long_description(tswClassProp, "类别优先级权重。0=不启用类别偏好,此时下面那行不生效");
		obs_property_set_long_description(tswPriorityProp,
			"每个类别的优先倍数, 顺序与「目标类别」逗号列表一致(如目标类别填 0,1,2, 这里填 1.0,2.0,0.5)。"
			"留空=所有类别同等(1.0)。倍数越大越优先被选为目标。");
		obs_properties_add_group(props, "target_score_group", "目标选择评分", OBS_GROUP_NORMAL, targetScoreProps);

	// === 速度前馈 / 速度增益调度 / 人形轨迹 ===
	// 归属页面3(PID参数): 依附自适应PID, 仅 algorithm==2 时可见
	obs_properties_t *aimEnhanceProps = obs_properties_create();

	obs_property_t *vffProp = obs_properties_add_float_slider(aimEnhanceProps, "velocity_feedforward", "速度前馈增益", 0.0f, 2.0f, 0.01f);
	obs_property_set_long_description(vffProp, "前馈补偿: move += 增益 * 目标速度 * dt。消除匀速移动目标的跟踪滞后,0=关闭");

	obs_property_t *assEnableProp = obs_properties_add_bool(aimEnhanceProps, "adaptive_speed_schedule_enabled", "启用速度增益调度");
	obs_property_t *assLoProp = obs_properties_add_float_slider(aimEnhanceProps, "adaptive_speed_lo_speed", "低速阈值 (px/s)", 1.0f, 600.0f, 5.0f);
	obs_property_t *assHiProp = obs_properties_add_float_slider(aimEnhanceProps, "adaptive_speed_hi_speed", "高速阈值 (px/s)", 1.0f, 1200.0f, 5.0f);
	obs_property_t *assLoKpProp = obs_properties_add_float_slider(aimEnhanceProps, "adaptive_speed_scale_lo_kp", "低速 Kp 缩放", 0.05f, 3.0f, 0.05f);
	obs_property_t *assLoKdProp = obs_properties_add_float_slider(aimEnhanceProps, "adaptive_speed_scale_lo_kd", "低速 Kd 缩放", 0.05f, 3.0f, 0.05f);
	obs_property_t *assHiKpProp = obs_properties_add_float_slider(aimEnhanceProps, "adaptive_speed_scale_hi_kp", "高速 Kp 缩放", 0.05f, 3.0f, 0.05f);
	obs_property_t *assHiKdProp = obs_properties_add_float_slider(aimEnhanceProps, "adaptive_speed_scale_hi_kd", "高速 Kd 缩放", 0.05f, 3.0f, 0.05f);
	obs_property_set_long_description(assEnableProp, "目标移动越快自动放大 Kp/Kd, 静止或慢速时缩小以防抖。仅对自适应PID生效");

	obs_property_t *trajEnableProp = obs_properties_add_bool(aimEnhanceProps, "enable_human_trajectory", "启用人形轨迹");
	obs_property_t *trajPathProp = obs_properties_add_text(aimEnhanceProps, "trajectory_model_path", "轨迹模型文件(留空=默认)", OBS_TEXT_DEFAULT);
	obs_property_t *trajPtsProp = obs_properties_add_int_slider(aimEnhanceProps, "trajectory_points", "轨迹点数", 10, 60, 1);
	obs_property_set_long_description(trajEnableProp, "开环人形轨迹整形: 主轴仍由PID全速驱动,只叠加垂直方向的弯曲痕迹(权重0.3),不降低跟随速度");
	obs_property_set_long_description(trajPathProp, "统计模型JSON文件(YoloAim训练导出)。留空或加载失败时使用默认单峰速度包络");
	obs_property_set_long_description(trajPtsProp, "轨迹离散点数,越大越细腻(每点消费一帧)");

	obs_properties_add_group(props, "aim_enhance_group", "瞄准增强 (速度前馈 / 增益调度 / 人形轨迹)", OBS_GROUP_NORMAL, aimEnhanceProps);

		// ========== 页面7: 准星检测 ==========
#ifdef _WIN32
	obs_properties_add_group(props, "crosshair_group", "准星检测", OBS_GROUP_NORMAL, nullptr);
	obs_property_t *crosshairEnabledProp = obs_properties_add_bool(props, "crosshair_enabled", "启用准星检测");
	obs_property_set_long_description(crosshairEnabledProp, "使用HSV颜色+形态学+子矩阵分位数+模板匹配检测准星");
	
	// 吸管取色
	obs_property_t *crosshairPickColorProp = obs_properties_add_button(props, "crosshair_pick_color", "🎯 吸管取色（点击自动采集准星颜色）", [](obs_properties_t *, obs_property_t *, void *data) -> bool {
		auto *ptr = static_cast<std::shared_ptr<yolo_detector_filter> *>(data);
		if (!ptr) return false;
		auto tf = *ptr;
		if (!tf) return false;
		tf->crosshairConfig.pickingColor = true;
		return true;
	});
	obs_property_set_long_description(crosshairPickColorProp, "点击后自动从帧中心采样HSV颜色并设置范围");
	obs_property_t *crosshairColorInfoProp = obs_properties_add_text(props, "crosshair_color_info", "取色结果", OBS_TEXT_INFO);
	obs_property_set_long_description(crosshairColorInfoProp, "显示最近一次取色的RGB和HSV值");

	// 手动RGB输入（已知准星颜色时直接填入）
	obs_property_t *chManualRProp = obs_properties_add_int_slider(props, "crosshair_manual_r", "准星颜色 R", 0, 255, 1);
	obs_property_set_long_description(chManualRProp, "准星颜色的红色分量(0-255)，可从游戏设置中查看");
	obs_property_t *chManualGProp = obs_properties_add_int_slider(props, "crosshair_manual_g", "准星颜色 G", 0, 255, 1);
	obs_property_set_long_description(chManualGProp, "准星颜色的绿色分量(0-255)");
	obs_property_t *chManualBProp = obs_properties_add_int_slider(props, "crosshair_manual_b", "准星颜色 B", 0, 255, 1);
	obs_property_set_long_description(chManualBProp, "准星颜色的蓝色分量(0-255)");
	obs_property_t *crosshairApplyRgbProp = obs_properties_add_button(props, "crosshair_apply_rgb", "✅ 应用RGB颜色（转换为HSV范围）", [](obs_properties_t *, obs_property_t *, void *data) -> bool {
		auto *ptr = static_cast<std::shared_ptr<yolo_detector_filter> *>(data);
		if (!ptr) return false;
		auto tf = *ptr;
		if (!tf) return false;
		// 从settings读取RGB值
		obs_data_t *settings = obs_source_get_settings(tf->source);
		if (!settings) return false;
		int r = (int)obs_data_get_int(settings, "crosshair_manual_r");
		int g = (int)obs_data_get_int(settings, "crosshair_manual_g");
		int b = (int)obs_data_get_int(settings, "crosshair_manual_b");
		obs_data_release(settings);
		// 应用RGB→HSV
		tf->crosshairDetector.applyManualRgb(r, g, b);
		CrosshairDetectorConfig& chCfg = tf->crosshairConfig;
		chCfg.pickedR = r; chCfg.pickedG = g; chCfg.pickedB = b;
		chCfg.pickedH = tf->crosshairDetector.getConfig().pickedH;
		chCfg.pickedS = tf->crosshairDetector.getConfig().pickedS;
		chCfg.pickedV = tf->crosshairDetector.getConfig().pickedV;
		chCfg.hMin = tf->crosshairDetector.getConfig().hMin;
		chCfg.hMax = tf->crosshairDetector.getConfig().hMax;
		chCfg.sMin = tf->crosshairDetector.getConfig().sMin;
		chCfg.sMax = tf->crosshairDetector.getConfig().sMax;
		chCfg.vMin = tf->crosshairDetector.getConfig().vMin;
		chCfg.vMax = tf->crosshairDetector.getConfig().vMax;
		chCfg.colorPicked = true;
		tf->crosshairDetector.updateConfig(chCfg);
		// 回写settings
		obs_data_t *applySettings = obs_source_get_settings(tf->source);
		if (applySettings) {
			obs_data_set_int(applySettings, "crosshair_h_min", chCfg.hMin);
			obs_data_set_int(applySettings, "crosshair_h_max", chCfg.hMax);
			obs_data_set_int(applySettings, "crosshair_s_min", chCfg.sMin);
			obs_data_set_int(applySettings, "crosshair_s_max", chCfg.sMax);
			obs_data_set_int(applySettings, "crosshair_v_min", chCfg.vMin);
			obs_data_set_int(applySettings, "crosshair_v_max", chCfg.vMax);
			char infoText[256];
			snprintf(infoText, sizeof(infoText),
				"RGB(%d,%d,%d) HSV(%d,%d,%d) H[%d~%d] S[%d~%d] V[%d~%d]",
				r, g, b, chCfg.pickedH, chCfg.pickedS, chCfg.pickedV,
				chCfg.hMin, chCfg.hMax, chCfg.sMin, chCfg.sMax, chCfg.vMin, chCfg.vMax);
			obs_data_set_string(applySettings, "crosshair_color_info", infoText);
			obs_source_update(tf->source, applySettings);
			obs_data_release(applySettings);
		}
		return true;
	});
	obs_property_set_long_description(crosshairApplyRgbProp, "将手动输入的RGB颜色转换为HSV搜索范围并应用");

	// HSV手动微调
	obs_property_t *chHMinProp = obs_properties_add_int_slider(props, "crosshair_h_min", "H最小", 0, 180, 1);
	obs_property_set_long_description(chHMinProp, "HSV色调下限(0-180)");
	obs_property_t *chHMaxProp = obs_properties_add_int_slider(props, "crosshair_h_max", "H最大", 0, 180, 1);
	obs_property_set_long_description(chHMaxProp, "HSV色调上限(0-180)");
	obs_property_t *chSMinProp = obs_properties_add_int_slider(props, "crosshair_s_min", "S最小", 0, 255, 1);
	obs_property_set_long_description(chSMinProp, "HSV饱和度下限(0-255)");
	obs_property_t *chSMaxProp = obs_properties_add_int_slider(props, "crosshair_s_max", "S最大", 0, 255, 1);
	obs_property_set_long_description(chSMaxProp, "HSV饱和度上限(0-255)");
	obs_property_t *chVMinProp = obs_properties_add_int_slider(props, "crosshair_v_min", "V最小", 0, 255, 1);
	obs_property_set_long_description(chVMinProp, "HSV明度下限(0-255)");
	obs_property_t *chVMaxProp = obs_properties_add_int_slider(props, "crosshair_v_max", "V最大", 0, 255, 1);
	obs_property_set_long_description(chVMaxProp, "HSV明度上限(0-255)");

	// 取色容差
	obs_property_t *chHTolProp = obs_properties_add_int_slider(props, "crosshair_h_tolerance", "H容差", 1, 90, 1);
	obs_property_set_long_description(chHTolProp, "吸管取色时H通道的容差范围");
	obs_property_t *chSTolProp = obs_properties_add_int_slider(props, "crosshair_s_tolerance", "S容差", 1, 128, 1);
	obs_property_set_long_description(chSTolProp, "吸管取色时S通道的容差范围");
	obs_property_t *chVTolProp = obs_properties_add_int_slider(props, "crosshair_v_tolerance", "V容差", 1, 128, 1);
	obs_property_set_long_description(chVTolProp, "吸管取色时V通道的容差范围");

	// 形态学参数
	obs_property_t *chMorphKernelProp = obs_properties_add_int_slider(props, "crosshair_morph_kernel", "形态学核大小", 1, 15, 2);
	obs_property_set_long_description(chMorphKernelProp, "腐蚀/膨胀的核大小（仅奇数）");
	obs_property_t *chErodeIterProp = obs_properties_add_int_slider(props, "crosshair_erode_iter", "腐蚀迭代次数", 0, 5, 1);
	obs_property_set_long_description(chErodeIterProp, "腐蚀操作迭代次数，去噪点");
	obs_property_t *chDilateIterProp = obs_properties_add_int_slider(props, "crosshair_dilate_iter", "膨胀迭代次数", 0, 10, 1);
	obs_property_set_long_description(chDilateIterProp, "膨胀操作迭代次数，填充间隙");

	// 子矩阵分位数过滤
	obs_property_t *chGridRowsProp = obs_properties_add_int_slider(props, "crosshair_grid_rows", "网格行数", 2, 20, 1);
	obs_property_set_long_description(chGridRowsProp, "将二值图划分为多少行网格");
	obs_property_t *chGridColsProp = obs_properties_add_int_slider(props, "crosshair_grid_cols", "网格列数", 2, 20, 1);
	obs_property_set_long_description(chGridColsProp, "将二值图划分为多少列网格");
	obs_property_t *chQuantileProp = obs_properties_add_float_slider(props, "crosshair_quantile_threshold", "分位数阈值", 0.0, 1.0, 0.01);
	obs_property_set_long_description(chQuantileProp, "子区域白像素比例低于此值则清零，去除稀疏噪声");

	// 模板匹配
	obs_property_t *chTemplatePathProp = obs_properties_add_path(props, "crosshair_template_path", "模板图片路径", OBS_PATH_FILE, "Image Files (*.png *.jpg *.bmp)", nullptr);
	obs_property_set_long_description(chTemplatePathProp, "准星模板图片（灰度），留空则仅用轮廓定位");
	obs_property_t *chMatchThresholdProp = obs_properties_add_float_slider(props, "crosshair_match_threshold", "匹配阈值", 0.0, 1.0, 0.05);
	obs_property_set_long_description(chMatchThresholdProp, "模板匹配置信度阈值，低于此值不认为匹配成功");

	// 通用参数
	obs_property_t *chMinAreaProp = obs_properties_add_int_slider(props, "crosshair_min_area", "最小面积", 1, 10000, 10);
	obs_property_set_long_description(chMinAreaProp, "检测候选区域的最小像素面积");
	obs_property_t *chMaxAreaProp = obs_properties_add_int_slider(props, "crosshair_max_area", "最大面积", 1, 50000, 100);
	obs_property_set_long_description(chMaxAreaProp, "检测候选区域的最大像素面积");

	// 轮廓形状过滤
	obs_property_t *chShapeFilterProp = obs_properties_add_bool(props, "crosshair_shape_filter_enabled", "启用形状过滤");
	obs_property_set_long_description(chShapeFilterProp, "根据轮廓形状特征过滤，提高准心识别准确度");
	obs_property_t *chShapeTypeProp = obs_properties_add_list(props, "crosshair_shape_type", "准心形状", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(chShapeTypeProp, "任意形状", 0);
	obs_property_list_add_int(chShapeTypeProp, "十字形 (+字)", 1);
	obs_property_list_add_int(chShapeTypeProp, "点状 (圆点)", 2);
	obs_property_list_add_int(chShapeTypeProp, "T字形", 3);
	obs_property_set_long_description(chShapeTypeProp, "选择准心形状类型，CS:GO选十字形，三角洲选点状");
	obs_property_t *chMinFillRatioProp = obs_properties_add_float_slider(props, "crosshair_min_fill_ratio", "最小填充率", 0.0, 1.0, 0.05);
	obs_property_set_long_description(chMinFillRatioProp, "轮廓面积/包围盒面积的最小值，点状准心建议0.3以上");
	obs_property_t *chMaxFillRatioProp = obs_properties_add_float_slider(props, "crosshair_max_fill_ratio", "最大填充率", 0.0, 1.0, 0.05);
	obs_property_set_long_description(chMaxFillRatioProp, "轮廓面积/包围盒面积的最大值，十字准心建议0.5以下");
	obs_property_t *chMinAspectProp = obs_properties_add_float_slider(props, "crosshair_min_aspect_ratio", "最小纵横比", 0.1, 5.0, 0.1);
	obs_property_set_long_description(chMinAspectProp, "宽/高的最小值，十字和点状建议0.5以上");
	obs_property_t *chMaxAspectProp = obs_properties_add_float_slider(props, "crosshair_max_aspect_ratio", "最大纵横比", 0.1, 5.0, 0.1);
	obs_property_set_long_description(chMaxAspectProp, "宽/高的最大值，十字和点状建议2.0以下");

	obs_property_t *chSearchRadiusProp = obs_properties_add_int_slider(props, "crosshair_search_radius", "搜索半径", 0, 1920, 10);
	obs_property_set_long_description(chSearchRadiusProp, "准星搜索范围半径（像素，0=自动1/6帧宽），越小越快但可能漏检偏移大的准星");
	obs_property_t *chDetectIntervalProp = obs_properties_add_int_slider(props, "crosshair_detect_interval", "检测帧间隔", 1, 60, 1);
	obs_property_set_long_description(chDetectIntervalProp, "每隔多少帧检测一次，传统CV很快建议1");
	obs_property_t *chColorIsolationProp = obs_properties_add_bool(props, "crosshair_color_isolation", "🎨 颜色隔离视图");
	obs_property_set_long_description(chColorIsolationProp, "悬浮窗黑底只显示HSV匹配颜色+YOLO框，直观看到找色效果");
	obs_property_t *chDebugMaskProp = obs_properties_add_bool(props, "crosshair_debug_mask", "显示HSV掩码调试");
	obs_property_set_long_description(chDebugMaskProp, "在悬浮窗半透明叠加HSV二值化掩码用于调参");
#endif

	UNUSED_PARAMETER(data);

	// OBS 打开属性时不一定触发 onPageChanged：默认隐藏 5 槽预测器组
	// IMM 之前未进 setPredictorPropertiesVisible，会 5 组常显在所有页面
	setReceiverPropertiesVisible(props, false);
	{
		obs_property_t *p = obs_properties_get(props, "delay_servo_group");
		if (p) obs_property_set_visible(p, false);
	}
	for (int i = 0; i < 5; i++) {
		char propName[64];
		obs_property_t *p;
		snprintf(propName, sizeof(propName), "derivative_predictor_group_%d", i);
		p = obs_properties_get(props, propName); if (p) obs_property_set_visible(p, false);
		snprintf(propName, sizeof(propName), "smith_predictor_group_%d", i);
		p = obs_properties_get(props, propName); if (p) obs_property_set_visible(p, false);
		snprintf(propName, sizeof(propName), "imm_filter_group_%d", i);
		p = obs_properties_get(props, propName); if (p) obs_property_set_visible(p, false);
		snprintf(propName, sizeof(propName), "vb_filter_group_%d", i);
		p = obs_properties_get(props, propName); if (p) obs_property_set_visible(p, false);
		snprintf(propName, sizeof(propName), "bezier_movement_group_%d", i);
		p = obs_properties_get(props, propName); if (p) obs_property_set_visible(p, false);
		snprintf(propName, sizeof(propName), "ghost_tracker_group_%d", i);
		p = obs_properties_get(props, propName); if (p) obs_property_set_visible(p, false);
	}
	return props;
}

// 画面直收通道 (UDP/NDI) —— 独立分页, 不混在模型/检测等页面里
static void setReceiverPropertiesVisible(obs_properties_t *props, bool visible)
{
	static const char *const names[] = {
		"udp_receiver_group", "udp_enabled", "udp_port", "udp_status",
		"ndi_receiver_group", "ndi_enabled", "ndi_source_name", "ndi_status",
	};
	for (const char *name : names) {
		obs_property_t *p = obs_properties_get(props, name);
		if (p)
			obs_property_set_visible(p, visible);
	}
}

// 设置鼠标控制-基础页面的控件可见性
// 高级PID(动态P增益+自适应D)专属参数 —— 只在 algorithm==0 时显示
static void setAdvancedPIDPropertiesVisible(obs_properties_t *props, int configIndex, bool visible)
{
	char propName[64];
	snprintf(propName, sizeof(propName), "p_min_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "p_max_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "p_slope_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "p_gain_ramp_initial_scale_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "p_gain_ramp_duration_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "integral_limit_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "integral_rate_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "d_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "i_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "derivative_filter_alpha_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "adaptive_p_gain_rate_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "d_term_scale_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "integral_limit_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "integral_rate_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "p_gain_ramp_initial_scale_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "p_gain_ramp_duration_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
}

static void setMouseBasicPropertiesVisible(obs_properties_t *props, int configIndex, bool visible)
{
	char propName[64];

	snprintf(propName, sizeof(propName), "enable_config_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "continuous_aim_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "hotkey_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "controller_type_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "makcu_port_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "makcu_baud_rate_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "logi_driver_type_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "dead_zone_pixels_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "max_pixel_move_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "aim_smoothing_x_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "aim_smoothing_y_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "screen_offset_x_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "screen_offset_y_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "screen_width_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "screen_height_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	// Y轴偏移与解锁（从页面3迁移）
	snprintf(propName, sizeof(propName), "target_y_offset_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "enable_y_axis_unlock_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "y_axis_unlock_delay_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
}

// 设置鼠标控制-PID页面的控件可见性

// 设置贝塞尔曲线移动页面的控件可见性
static void setBezierMovementPropertiesVisible(obs_properties_t *props, int configIndex, bool visible)
{
	char propName[64];
	// 贝塞尔曲线移动分组（CHECKABLE，勾选即启用）
	snprintf(propName, sizeof(propName), "bezier_movement_group_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	// GhostTracker曲线轨迹参数可见性
	snprintf(propName, sizeof(propName), "ghost_curvature_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "ghost_noise_intensity_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "ghost_vertical_snap_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "ghost_noise_freq_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "ghost_tracker_group_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
}

// 设置预测器配置页面的控件可见性
static void setPredictorPropertiesVisible(obs_properties_t *props, int configIndex, bool visible)
{
	char propName[64];
	// 导数预测器分组（CHECKABLE，勾选即启用）
	snprintf(propName, sizeof(propName), "derivative_predictor_group_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	// Smith预估器分组（CHECKABLE，勾选即启用）
	snprintf(propName, sizeof(propName), "smith_predictor_group_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	// IMM 交互多模型（与导数/Smith 同属预测页 page==6，按当前配置槽显示）
	snprintf(propName, sizeof(propName), "imm_filter_group_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	// 变分贝叶斯鲁棒滤波（与 IMM 同页）
	snprintf(propName, sizeof(propName), "vb_filter_group_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	// OneEuro 误差滤波（裸控件, 没有 CHECKABLE 分组包裹, 必须逐项控制,
	// 否则 5 个配置槽的这些滑块会同时暴露在所有槽下）
	snprintf(propName, sizeof(propName), "use_one_euro_filter_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "one_euro_min_cutoff_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "one_euro_beta_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "one_euro_d_cutoff_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	// VB 组的子控件(部分不在 vb_filter_group 内, 需显式控制)
	snprintf(propName, sizeof(propName), "vb_process_noise_pos_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "vb_process_noise_vel_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "vb_measurement_noise_x_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "vb_measurement_noise_y_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "vb_nu0_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "vb_iterations_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	// 延迟补偿与预测限幅（独立控件）
	snprintf(propName, sizeof(propName), "mouse_latency_ms_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	snprintf(propName, sizeof(propName), "max_prediction_pixels_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
}

// 设置鼠标控制-扳机页面的控件可见性
static void setMouseTriggerPropertiesVisible(obs_properties_t *props, int configIndex, bool visible)
{
	char propName[64];

	// 自动扳机分组（CHECKABLE，勾选即启用）
	snprintf(propName, sizeof(propName), "auto_trigger_group_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
	// 后坐力控制分组（CHECKABLE，勾选即启用）
	snprintf(propName, sizeof(propName), "recoil_group_%d", configIndex);
	obs_property_set_visible(obs_properties_get(props, propName), visible);
}

static bool onConfigChanged(obs_properties_t *props, obs_property_t *property, obs_data_t *settings)
{
	int currentConfig = (int)obs_data_get_int(settings, "mouse_config_select");
	int page = (int)obs_data_get_int(settings, "settings_page");
	int algorithm = (int)obs_data_get_int(settings, "algorithm_type_global");
	if (algorithm != 10 && (algorithm < 0 || algorithm > 1)) algorithm = 0;  // 0=AdvancedPID 1=AiModPID 10=DelayCompensator

	for (int i = 0; i < 5; i++) {
		bool isCurrentConfig = (i == currentConfig);
		setMouseBasicPropertiesVisible(props, i, isCurrentConfig && page == 2);
		setAdvancedPIDPropertiesVisible(props, i, isCurrentConfig && page == 3 && algorithm == 0);
		// 高级PID(动态P增益)已随独立版精简移除 —— 恒定隐藏该组
		setMouseTriggerPropertiesVisible(props, i, isCurrentConfig && page == 4);
		setPredictorPropertiesVisible(props, i, isCurrentConfig && page == 6);
		setBezierMovementPropertiesVisible(props, i, isCurrentConfig && page == 6);
	}

	// 根据控制器类型动态显示/隐藏专属字段
	for (int i = 0; i < 5; i++) {
		bool isCurrentConfig = (i == currentConfig);
		if (!isCurrentConfig || page != 2) continue;

		char propName[64];
		snprintf(propName, sizeof(propName), "controller_type_%d", i);
		int ctrlType = (int)obs_data_get_int(settings, propName);

		bool showMakcu = (ctrlType == 1);     // MAKCU
		bool showLogi = (ctrlType == 2);      // LogiDriver
		// showGvInput = (ctrlType == 3);    // GvInput has no exclusive fields to hide

		snprintf(propName, sizeof(propName), "makcu_port_%d", i);
		obs_property_set_visible(obs_properties_get(props, propName), showMakcu);
		snprintf(propName, sizeof(propName), "makcu_baud_rate_%d", i);
		obs_property_set_visible(obs_properties_get(props, propName), showMakcu);
		snprintf(propName, sizeof(propName), "logi_driver_type_%d", i);
		obs_property_set_visible(obs_properties_get(props, propName), showLogi);
	}

	// external_* 参数组同时服务 专业PID(1) 与 AiModPID(3) —— 两者复用同一批参数。
	// 独立版只保留 AdaptivePID + AiModPID 两个控制器, AiModPID 的参数就是这批 external_*。
	const bool usesAiModParams = (algorithm == 1);  // AiModPID 复用 external_* 参数组
	obs_property_set_visible(obs_properties_get(props, "external_pid_group"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_kp_x"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_ki_x"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_kd_x"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_kp_y"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_ki_y"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_kd_y"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_predict_x"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_predict_y"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_rate_x"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_rate_y"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_ki_mode"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_kp_limit"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_ki_limit"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_kd_limit"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_output_limit"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_ki_rate"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_ki_deadband"), page == 3 && usesAiModParams);

	// 自适应PID(AdaptivePID) 已不在保留列表 —— 该组恒隐藏
	obs_property_set_visible(obs_properties_get(props, "adaptive_pid_controller_group"), false);
	// 瞄准增强(速度前馈/增益调度/人形轨迹) —— 挂在页面3, 跟随高级PID
	obs_property_set_visible(obs_properties_get(props, "aim_enhance_group"), page == 3 && algorithm == 0);
	obs_property_set_visible(obs_properties_get(props, "delay_servo_group"), page == 3 && algorithm == 10);

	// 目标选择评分: 页面5(追踪与高级)—— 与目标追踪/重识别同域, 决定"选哪个目标"
	obs_property_set_visible(obs_properties_get(props, "target_score_group"), page == 5);

	// 画面直收通道 (UDP/NDI): 独立页面8
	setReceiverPropertiesVisible(props, page == 8);

		obs_property_set_visible(obs_properties_get(props, "mouse_config_select"), page == 2 || page == 3 || page == 4 || page == 6 || page == 7);
	obs_property_set_visible(obs_properties_get(props, "test_makcu_connection"), page == 2);

	return true;
}

static bool onKalmanTrackerChanged(obs_properties_t *props, obs_property_t *property, obs_data_t *settings)
{
	bool useKalman = obs_data_get_bool(settings, "use_kalman_tracker");
	
	obs_property_set_visible(obs_properties_get(props, "kalman_generate_threshold"), useKalman);
	obs_property_set_visible(obs_properties_get(props, "kalman_terminate_count"), useKalman);
	obs_property_set_visible(obs_properties_get(props, "show_kalman_predictions"), useKalman);
	obs_property_set_visible(obs_properties_get(props, "kalman_prediction_frames"), useKalman);
	obs_property_set_visible(obs_properties_get(props, "show_kalman_trajectories"), useKalman);
	
	return true;
}

static bool onNeuralPathChanged(obs_properties_t *props, obs_property_t *property, obs_data_t *settings)
{
	bool useNeuralPath = obs_data_get_bool(settings, "enable_neural_path");
	
	obs_property_set_visible(obs_properties_get(props, "neural_path_points"), useNeuralPath);
	obs_property_set_visible(obs_properties_get(props, "neural_mouse_step_size"), useNeuralPath);
	obs_property_set_visible(obs_properties_get(props, "neural_target_radius"), useNeuralPath);
	obs_property_set_visible(obs_properties_get(props, "enable_neural_path_debug"), useNeuralPath);
	
	return true;
}

static bool onPageChanged(obs_properties_t *props, obs_property_t *property, obs_data_t *settings)
{
	int page = (int)obs_data_get_int(settings, "settings_page");

	// 页面0: 模型与检测 - 显示模型组和检测组
	obs_property_set_visible(obs_properties_get(props, "model_group"), page == 0);
	obs_property_set_visible(obs_properties_get(props, "detection_group"), page == 0);

	// 页面0: 模型与检测参数
	obs_property_set_visible(obs_properties_get(props, "model_path"), page == 0);
	obs_property_set_visible(obs_properties_get(props, "model_version"), page == 0);
	obs_property_set_visible(obs_properties_get(props, "use_gpu"), page == 0);
#ifdef _WIN32
	obs_property_set_visible(obs_properties_get(props, "use_gpu_texture_inference"), page == 0);
#endif
	obs_property_set_visible(obs_properties_get(props, "input_resolution"), page == 0);
	obs_property_set_visible(obs_properties_get(props, "num_threads"), page == 0);
	obs_property_set_visible(obs_properties_get(props, "confidence_threshold"), page == 0);
	obs_property_set_visible(obs_properties_get(props, "nms_threshold"), page == 0);
	obs_property_set_visible(obs_properties_get(props, "target_class"), page == 0);
	obs_property_set_visible(obs_properties_get(props, "target_classes_text"), page == 0);
	obs_property_set_visible(obs_properties_get(props, "inference_interval_frames"), page == 0);

	// 页面1: 视觉与区域 - 显示渲染组、区域组和FOV组
	obs_property_set_visible(obs_properties_get(props, "render_group"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "region_group"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "fov_group"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "fov2_group"), page == 1);

	// 页面1: 视觉与区域参数
	obs_property_set_visible(obs_properties_get(props, "show_detection_results"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "bbox_line_width"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "bbox_color"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "label_font_scale"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "use_region"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "region_x"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "region_y"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "region_width"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "region_height"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "region_auto_center"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "show_fov"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "fov_radius"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "show_fov_circle"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "show_fov_cross"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "fov_cross_line_scale"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "fov_cross_line_thickness"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "fov_circle_thickness"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "fov_color"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "use_dynamic_fov"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "show_fov2"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "fov_radius2"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "fov_color2"), page == 1);
	
	// 动态FOV参数只在FOV设置页面显示
	obs_property_set_visible(obs_properties_get(props, "dynamic_fov_shrink_percent"), page == 1);
	obs_property_set_visible(obs_properties_get(props, "dynamic_fov_transition_time"), page == 1);

#ifdef _WIN32
	// 配置选择器在鼠标控制页面(2,3,4)和预测与滤波页面(6)显示
	obs_property_set_visible(obs_properties_get(props, "mouse_config_select"), page == 2 || page == 3 || page == 4 || page == 6 || page == 7);

	// 根据当前页面和配置设置鼠标控制参数可见性
	int currentConfig = (int)obs_data_get_int(settings, "mouse_config_select");
	int algorithm = (int)obs_data_get_int(settings, "algorithm_type_global");
	if (algorithm != 10 && (algorithm < 0 || algorithm > 1)) algorithm = 0;  // 0=AdvancedPID 1=AiModPID 10=DelayCompensator
	for (int i = 0; i < 5; i++) {
		bool isCurrentConfig = (i == currentConfig);
		setMouseBasicPropertiesVisible(props, i, isCurrentConfig && page == 2);
		setAdvancedPIDPropertiesVisible(props, i, isCurrentConfig && page == 3 && algorithm == 0);
		// 高级PID(动态P增益)已随独立版精简移除 —— 恒定隐藏该组
		setMouseTriggerPropertiesVisible(props, i, isCurrentConfig && page == 4);
		setPredictorPropertiesVisible(props, i, isCurrentConfig && page == 6);
		setBezierMovementPropertiesVisible(props, i, isCurrentConfig && page == 6);
	}

	// 根据控制器类型动态显示/隐藏专属字段
	for (int i = 0; i < 5; i++) {
		bool isCurrentConfig = (i == currentConfig);
		if (!isCurrentConfig || page != 2) continue;

		char propName[64];
		snprintf(propName, sizeof(propName), "controller_type_%d", i);
		int ctrlType = (int)obs_data_get_int(settings, propName);

		bool showMakcu = (ctrlType == 1);     // MAKCU
		bool showLogi = (ctrlType == 2);      // LogiDriver

		snprintf(propName, sizeof(propName), "makcu_port_%d", i);
		obs_property_set_visible(obs_properties_get(props, propName), showMakcu);
		snprintf(propName, sizeof(propName), "makcu_baud_rate_%d", i);
		obs_property_set_visible(obs_properties_get(props, propName), showMakcu);
		snprintf(propName, sizeof(propName), "logi_driver_type_%d", i);
		obs_property_set_visible(obs_properties_get(props, propName), showLogi);
	}

	// external_* 参数组同时服务 专业PID(1) 与 AiModPID(3) —— 两者复用同一批参数。
	// 独立版只保留 AdaptivePID + AiModPID 两个控制器, AiModPID 的参数就是这批 external_*。
	const bool usesAiModParams = (algorithm == 1);  // AiModPID 复用 external_* 参数组
	obs_property_set_visible(obs_properties_get(props, "external_pid_group"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_kp_x"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_ki_x"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_kd_x"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_kp_y"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_ki_y"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_kd_y"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_predict_x"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_predict_y"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_rate_x"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_rate_y"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_ki_mode"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_kp_limit"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_ki_limit"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_kd_limit"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_output_limit"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_ki_rate"), page == 3 && usesAiModParams);
	obs_property_set_visible(obs_properties_get(props, "external_ki_deadband"), page == 3 && usesAiModParams);

	// 自适应PID(AdaptivePID) 已不在保留列表 —— 该组恒隐藏
	obs_property_set_visible(obs_properties_get(props, "adaptive_pid_controller_group"), false);
	// 瞄准增强(速度前馈/增益调度/人形轨迹) —— 挂在页面3, 跟随高级PID
	obs_property_set_visible(obs_properties_get(props, "aim_enhance_group"), page == 3 && algorithm == 0);
	obs_property_set_visible(obs_properties_get(props, "delay_servo_group"), page == 3 && algorithm == 10);

	// 目标选择评分: 页面5(追踪与高级)—— 与目标追踪/重识别同域, 决定"选哪个目标"
	obs_property_set_visible(obs_properties_get(props, "target_score_group"), page == 5);

	// 画面直收通道 (UDP/NDI): 独立页面8
	setReceiverPropertiesVisible(props, page == 8);

	// 测试连接按钮只在基础页面显示
	obs_property_set_visible(obs_properties_get(props, "test_makcu_connection"), page == 2);

	// 页面5: 追踪与高级
	obs_property_set_visible(obs_properties_get(props, "tracking_group"), page == 5);
	obs_property_set_visible(obs_properties_get(props, "iou_threshold"), page == 5);
	obs_property_set_visible(obs_properties_get(props, "max_lost_frames"), page == 5);
	obs_property_set_visible(obs_properties_get(props, "target_switch_delay"), page == 5);
	obs_property_set_visible(obs_properties_get(props, "target_switch_tolerance"), page == 5);
	
	// 卡尔曼追踪设置（页面5）
	bool useKalman = obs_data_get_bool(settings, "use_kalman_tracker");
	obs_property_set_visible(obs_properties_get(props, "use_kalman_tracker"), page == 5);
	obs_property_set_visible(obs_properties_get(props, "kalman_generate_threshold"), page == 5 && useKalman);
	obs_property_set_visible(obs_properties_get(props, "kalman_terminate_count"), page == 5 && useKalman);
	obs_property_set_visible(obs_properties_get(props, "show_kalman_predictions"), page == 5 && useKalman);
	obs_property_set_visible(obs_properties_get(props, "kalman_prediction_frames"), page == 5 && useKalman);
	obs_property_set_visible(obs_properties_get(props, "show_kalman_trajectories"), page == 5 && useKalman);
	
	// 神经网络轨迹生成器设置（页面5）
	bool useNeuralPath = obs_data_get_bool(settings, "enable_neural_path");
	obs_property_set_visible(obs_properties_get(props, "enable_neural_path"), page == 5);
	obs_property_set_visible(obs_properties_get(props, "neural_path_points"), page == 5 && useNeuralPath);
	obs_property_set_visible(obs_properties_get(props, "neural_mouse_step_size"), page == 5 && useNeuralPath);
	obs_property_set_visible(obs_properties_get(props, "neural_target_radius"), page == 5 && useNeuralPath);
	obs_property_set_visible(obs_properties_get(props, "neural_consume_per_frame"), page == 5 && useNeuralPath);
	obs_property_set_visible(obs_properties_get(props, "enable_neural_path_debug"), page == 5 && useNeuralPath);
	
	// 多指标融合追踪权重（页面5）
	obs_property_set_visible(obs_properties_get(props, "tracking_weight_iou"), page == 5);
	obs_property_set_visible(obs_properties_get(props, "tracking_weight_center"), page == 5);
	obs_property_set_visible(obs_properties_get(props, "tracking_weight_aspect"), page == 5);
	obs_property_set_visible(obs_properties_get(props, "tracking_weight_area"), page == 5);
	
	// 重识别设置（页面5）
	obs_property_set_visible(obs_properties_get(props, "max_reidentify_frames"), page == 5);
	obs_property_set_visible(obs_properties_get(props, "reidentify_center_threshold"), page == 5);
	
	obs_property_set_visible(obs_properties_get(props, "floating_window_group"), page == 5);
	obs_property_set_visible(obs_properties_get(props, "show_floating_window"), page == 5);
    obs_property_set_visible(obs_properties_get(props, "floating_window_width"), page == 5);
    obs_property_set_visible(obs_properties_get(props, "floating_window_height"), page == 5);
    obs_property_set_visible(obs_properties_get(props, "show_pid_debug_window"), page == 5);
    obs_property_set_visible(obs_properties_get(props, "config_management_group"), page == 5);
	obs_property_set_visible(obs_properties_get(props, "save_config"), page == 5);
	obs_property_set_visible(obs_properties_get(props, "load_config"), page == 5);
	obs_property_set_visible(obs_properties_get(props, "advanced_group"), page == 5);
	obs_property_set_visible(obs_properties_get(props, "export_coordinates"), page == 5);
	obs_property_set_visible(obs_properties_get(props, "coordinate_output_path"), page == 5);

	// 页面3: 鼠标控制 - PID参数（整合所有控制算法）
	// 算法选择（在页面3始终显示）
	obs_property_set_visible(obs_properties_get(props, "algorithm_type_global"), page == 3);

	// 页面6: 预测与滤波（整合预测器、贝塞尔）
	obs_property_set_visible(obs_properties_get(props, "predictor_group"), page == 6);
	obs_property_set_visible(obs_properties_get(props, "bezier_movement_group"), page == 6);

	// 页面7: 准星检测
	obs_property_set_visible(obs_properties_get(props, "crosshair_group"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_enabled"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_pick_color"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_color_info"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_manual_r"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_manual_g"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_manual_b"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_apply_rgb"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_h_min"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_h_max"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_s_min"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_s_max"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_v_min"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_v_max"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_h_tolerance"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_s_tolerance"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_v_tolerance"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_morph_kernel"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_erode_iter"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_dilate_iter"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_grid_rows"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_grid_cols"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_quantile_threshold"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_template_path"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_match_threshold"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_min_area"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_max_area"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_shape_filter_enabled"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_shape_type"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_min_fill_ratio"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_max_fill_ratio"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_min_aspect_ratio"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_max_aspect_ratio"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_detect_interval"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_search_radius"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_color_isolation"), page == 7);
	obs_property_set_visible(obs_properties_get(props, "crosshair_debug_mask"), page == 7);

#else
	(void)page;
#endif

	return true;
}

void yolo_detector_filter_defaults(obs_data_t *settings)
{
	obs_data_set_default_string(settings, "model_path", "");
	obs_data_set_default_string(settings, "inference_backend", "onnxruntime");
	// UDP 直收通道
	obs_data_set_default_bool(settings, "udp_enabled", false);
	obs_data_set_default_int(settings, "udp_port", 12345);
	obs_data_set_default_bool(settings, "ndi_enabled", false);
	obs_data_set_default_string(settings, "ndi_source_name", "");
	obs_data_set_default_int(settings, "model_version", static_cast<int>(IYoloModel::Version::YOLOv8));
	obs_data_set_default_string(settings, "use_gpu", USEGPU_DML);
#ifdef _WIN32
	obs_data_set_default_bool(settings, "use_gpu_texture_inference", false);
#endif
	obs_data_set_default_int(settings, "input_resolution", 640);
	obs_data_set_default_int(settings, "num_threads", 4);
	obs_data_set_default_double(settings, "confidence_threshold", 0.5);
	obs_data_set_default_double(settings, "nms_threshold", 0.45);
	obs_data_set_default_int(settings, "target_class", -1);
	obs_data_set_default_int(settings, "inference_interval_frames", 1);
	obs_data_set_default_bool(settings, "is_inferencing", false);
	obs_data_set_default_bool(settings, "show_detection_results", true);
	obs_data_set_default_int(settings, "bbox_line_width", 2);
	obs_data_set_default_int(settings, "bbox_color", 0xFF00FF00);
	obs_data_set_default_bool(settings, "show_fov", false);
	obs_data_set_default_int(settings, "fov_radius", 200);
	obs_data_set_default_bool(settings, "show_fov_circle", true);
	obs_data_set_default_bool(settings, "show_fov_cross", true);
	obs_data_set_default_int(settings, "fov_cross_line_scale", 100);
	obs_data_set_default_int(settings, "fov_cross_line_thickness", 2);
	obs_data_set_default_int(settings, "fov_circle_thickness", 2);
	obs_data_set_default_int(settings, "fov_color", 0xFFFF0000);

	// 第二个FOV默认值
	obs_data_set_default_bool(settings, "use_dynamic_fov", false);
    obs_data_set_default_bool(settings, "show_fov2", true);
    obs_data_set_default_int(settings, "fov_radius2", 50);
    obs_data_set_default_int(settings, "fov_color2", 0xFF00FF00);
    
    // 动态FOV参数
    obs_data_set_default_int(settings, "dynamic_fov_shrink_percent", 50);
    obs_data_set_default_int(settings, "dynamic_fov_transition_time", 200);
    
    // 检测框平滑参数
    obs_data_set_default_bool(settings, "detection_smoothing_enabled", false);
    obs_data_set_default_double(settings, "detection_smoothing_alpha", 0.3);
    
    // KalmanFilter 追踪参数
    obs_data_set_default_bool(settings, "use_kalman_tracker", false);
    obs_data_set_default_int(settings, "kalman_generate_threshold", 2);
    obs_data_set_default_int(settings, "kalman_terminate_count", 5);
    obs_data_set_default_bool(settings, "show_kalman_predictions", true);
    obs_data_set_default_int(settings, "kalman_prediction_frames", 5);
    obs_data_set_default_bool(settings, "show_kalman_trajectories", true);
    
    // MotionSimulator 人类行为模拟器参数
    obs_data_set_default_bool(settings, "enable_motion_simulator", false);
    obs_data_set_default_bool(settings, "motion_sim_random_pos", true);
    obs_data_set_default_bool(settings, "motion_sim_overshoot", true);
    obs_data_set_default_bool(settings, "motion_sim_micro_overshoot", true);
    obs_data_set_default_bool(settings, "motion_sim_inertia", true);
    obs_data_set_default_bool(settings, "motion_sim_left_btn_adaptive", true);
    obs_data_set_default_bool(settings, "motion_sim_spray_mode", true);
    obs_data_set_default_bool(settings, "motion_sim_tap_pause", true);
    obs_data_set_default_bool(settings, "motion_sim_retry", true);
    obs_data_set_default_int(settings, "motion_sim_max_retry", 2);
    obs_data_set_default_int(settings, "motion_sim_delay_ms", 80);
    obs_data_set_default_double(settings, "motion_sim_direct_prob", 0.85);
    obs_data_set_default_double(settings, "motion_sim_overshoot_prob", 0.10);
    obs_data_set_default_double(settings, "motion_sim_micro_ovshoot_prob", 0.05);
    
    // 神经网络轨迹生成器默认值
    obs_data_set_default_bool(settings, "enable_neural_path", false);
    obs_data_set_default_int(settings, "neural_path_points", 25);
    obs_data_set_default_double(settings, "neural_mouse_step_size", 8.0);
    obs_data_set_default_int(settings, "neural_target_radius", 8);
    obs_data_set_default_int(settings, "neural_consume_per_frame", 2);
    obs_data_set_default_bool(settings, "enable_neural_path_debug", false);
    
    // 稳定性检测默认值
    obs_data_set_default_bool(settings, "enable_stability_check", false);
    obs_data_set_default_int(settings, "stability_required_frames", 3);
    obs_data_set_default_double(settings, "stability_position_threshold", 5.0);
    obs_data_set_default_double(settings, "stability_size_threshold", 0.1);
    
    obs_data_set_default_double(settings, "label_font_scale", 0.35);
	obs_data_set_default_bool(settings, "use_region", false);
	obs_data_set_default_int(settings, "region_x", 0);
	obs_data_set_default_int(settings, "region_y", 0);
	obs_data_set_default_int(settings, "region_width", 640);
	obs_data_set_default_int(settings, "region_height", 480);
	obs_data_set_default_bool(settings, "export_coordinates", false);
	obs_data_set_default_string(settings, "coordinate_output_path", "");
#ifdef _WIN32
	obs_data_set_default_bool(settings, "show_floating_window", false);
	obs_data_set_default_int(settings, "floating_window_width", 640);
	obs_data_set_default_int(settings, "floating_window_height", 480);
	obs_data_set_default_bool(settings, "show_pid_debug_window", false);
	obs_data_set_default_bool(settings, "show_track_id_in_floating_window", false);
#endif

#ifdef _WIN32
	obs_data_set_default_int(settings, "mouse_config_select", 0);

	for (int i = 0; i < 5; i++) {
		char propName[64];

		snprintf(propName, sizeof(propName), "enable_config_%d", i);
		obs_data_set_default_bool(settings, propName, false);

		snprintf(propName, sizeof(propName), "hotkey_%d", i);
		obs_data_set_default_int(settings, propName, VK_XBUTTON1);

		snprintf(propName, sizeof(propName), "controller_type_%d", i);
		obs_data_set_default_int(settings, propName, 0);

		snprintf(propName, sizeof(propName), "logi_driver_type_%d", i);
		obs_data_set_default_int(settings, propName, 0);

		// 高级PID(AdvancedPID)专属参数默认值。
		// 曾经连同 UI 一起被删除, 导致 UI 滑块还在但读取与默认值双缺 ——
		// 表现是"怎么调 PID 都是同一个速度"(实际一直用 MouseControlConfig 构造值)。
		snprintf(propName, sizeof(propName), "p_min_%d", i);
		obs_data_set_default_double(settings, propName, 0.15);
		snprintf(propName, sizeof(propName), "p_max_%d", i);
		obs_data_set_default_double(settings, propName, 0.6);
		snprintf(propName, sizeof(propName), "p_slope_%d", i);
		obs_data_set_default_double(settings, propName, 1.0);
		snprintf(propName, sizeof(propName), "d_%d", i);
		obs_data_set_default_double(settings, propName, 0.007);
		snprintf(propName, sizeof(propName), "i_%d", i);
		obs_data_set_default_double(settings, propName, 0.01);
		snprintf(propName, sizeof(propName), "derivative_filter_alpha_%d", i);
		obs_data_set_default_double(settings, propName, 0.2);
		snprintf(propName, sizeof(propName), "adaptive_p_gain_rate_%d", i);
		obs_data_set_default_double(settings, propName, 0.03);
		snprintf(propName, sizeof(propName), "d_term_scale_%d", i);
		obs_data_set_default_double(settings, propName, 0.3);
		snprintf(propName, sizeof(propName), "integral_limit_%d", i);
		obs_data_set_default_double(settings, propName, 100.0);
		snprintf(propName, sizeof(propName), "integral_rate_%d", i);
		obs_data_set_default_double(settings, propName, 1.0);
		snprintf(propName, sizeof(propName), "p_gain_ramp_initial_scale_%d", i);
		obs_data_set_default_double(settings, propName, 0.6);
		snprintf(propName, sizeof(propName), "p_gain_ramp_duration_%d", i);
		obs_data_set_default_double(settings, propName, 0.5);

		snprintf(propName, sizeof(propName), "makcu_port_%d", i);
		obs_data_set_default_string(settings, propName, "COM5");

		snprintf(propName, sizeof(propName), "makcu_baud_rate_%d", i);
		obs_data_set_default_int(settings, propName, 4000000);

		snprintf(propName, sizeof(propName), "target_y_offset_%d", i);
		obs_data_set_default_double(settings, propName, 0.0);
		snprintf(propName, sizeof(propName), "max_pixel_move_%d", i);
		obs_data_set_default_double(settings, propName, 128.0);
		snprintf(propName, sizeof(propName), "dead_zone_pixels_%d", i);
		obs_data_set_default_double(settings, propName, 5.0);

		snprintf(propName, sizeof(propName), "screen_offset_x_%d", i);
		obs_data_set_default_int(settings, propName, 0);
		snprintf(propName, sizeof(propName), "screen_offset_y_%d", i);
		obs_data_set_default_int(settings, propName, 0);
		snprintf(propName, sizeof(propName), "screen_width_%d", i);
		obs_data_set_default_int(settings, propName, 0);
		snprintf(propName, sizeof(propName), "screen_height_%d", i);
		obs_data_set_default_int(settings, propName, 0);

		snprintf(propName, sizeof(propName), "enable_y_axis_unlock_%d", i);
		obs_data_set_default_bool(settings, propName, false);
		snprintf(propName, sizeof(propName), "y_axis_unlock_delay_%d", i);
		obs_data_set_default_int(settings, propName, 500);

		snprintf(propName, sizeof(propName), "auto_trigger_group_%d", i);
		obs_data_set_default_bool(settings, propName, false);
		snprintf(propName, sizeof(propName), "trigger_radius_%d", i);
		obs_data_set_default_int(settings, propName, 5);
		snprintf(propName, sizeof(propName), "trigger_cooldown_%d", i);
		obs_data_set_default_int(settings, propName, 200);
		snprintf(propName, sizeof(propName), "trigger_fire_delay_%d", i);
		obs_data_set_default_int(settings, propName, 0);
		snprintf(propName, sizeof(propName), "trigger_fire_duration_%d", i);
		obs_data_set_default_int(settings, propName, 50);
		snprintf(propName, sizeof(propName), "trigger_interval_%d", i);
		obs_data_set_default_int(settings, propName, 50);
		snprintf(propName, sizeof(propName), "enable_trigger_delay_random_%d", i);
		obs_data_set_default_bool(settings, propName, false);
		snprintf(propName, sizeof(propName), "trigger_delay_random_min_%d", i);
		obs_data_set_default_int(settings, propName, 0);
		snprintf(propName, sizeof(propName), "trigger_delay_random_max_%d", i);
		obs_data_set_default_int(settings, propName, 0);
		snprintf(propName, sizeof(propName), "enable_trigger_duration_random_%d", i);
		obs_data_set_default_bool(settings, propName, false);
		snprintf(propName, sizeof(propName), "trigger_duration_random_min_%d", i);
		obs_data_set_default_int(settings, propName, 0);
		snprintf(propName, sizeof(propName), "trigger_duration_random_max_%d", i);
		obs_data_set_default_int(settings, propName, 0);
		snprintf(propName, sizeof(propName), "trigger_move_compensation_%d", i);
		obs_data_set_default_int(settings, propName, 0);

		// 积分参数默认值
		snprintf(propName, sizeof(propName), "prediction_weight_x_%d", i);
		obs_data_set_default_double(settings, propName, 0.3);
		snprintf(propName, sizeof(propName), "prediction_weight_y_%d", i);
		obs_data_set_default_double(settings, propName, 0.1);

		// 持续自瞄和后坐力控制默认值
		snprintf(propName, sizeof(propName), "continuous_aim_%d", i);
		obs_data_set_default_bool(settings, propName, false);
		snprintf(propName, sizeof(propName), "recoil_group_%d", i);
		obs_data_set_default_bool(settings, propName, false);
		snprintf(propName, sizeof(propName), "recoil_strength_%d", i);
		obs_data_set_default_double(settings, propName, 5.0);
		snprintf(propName, sizeof(propName), "recoil_speed_%d", i);
		obs_data_set_default_int(settings, propName, 16);
		snprintf(propName, sizeof(propName), "recoil_pid_gain_scale_%d", i);
		obs_data_set_default_double(settings, propName, 0.3);
// DerivativePredictor参数默认值（不重复写 prediction_weight，沿用上面 0.3/0.1）
			snprintf(propName, sizeof(propName), "derivative_predictor_group_%d", i);
			obs_data_set_default_bool(settings, propName, false); // 默认关，避免与 Smith/PID 叠加重
		snprintf(propName, sizeof(propName), "max_prediction_time_%d", i);
		obs_data_set_default_double(settings, propName, 0.1);
		snprintf(propName, sizeof(propName), "mouse_latency_ms_%d", i);
		obs_data_set_default_int(settings, propName, 15);
		snprintf(propName, sizeof(propName), "max_prediction_pixels_%d", i);
		obs_data_set_default_int(settings, propName, 30);
		// Smith 默认值（组 CHECKABLE 默认关）
			snprintf(propName, sizeof(propName), "smith_predictor_group_%d", i);
			obs_data_set_default_bool(settings, propName, false);
			snprintf(propName, sizeof(propName), "smith_model_gain_%d", i);
			obs_data_set_default_double(settings, propName, 1.0);
			snprintf(propName, sizeof(propName), "smith_model_tau_%d", i);
			obs_data_set_default_double(settings, propName, 0.02);
			snprintf(propName, sizeof(propName), "smith_auto_tau_%d", i);
			obs_data_set_default_bool(settings, propName, true);
			// IMM 交互多模型默认值（键名必须带 _%d，与 UI/读取一致）
			snprintf(propName, sizeof(propName), "imm_filter_group_%d", i);
			obs_data_set_default_bool(settings, propName, false);
		snprintf(propName, sizeof(propName), "imm_process_noise_pos_%d", i);
		obs_data_set_default_double(settings, propName, 0.1);
		snprintf(propName, sizeof(propName), "imm_process_noise_vel_%d", i);
		obs_data_set_default_double(settings, propName, 0.5);
		snprintf(propName, sizeof(propName), "imm_process_noise_acc_%d", i);
		obs_data_set_default_double(settings, propName, 1.0);
		snprintf(propName, sizeof(propName), "imm_process_noise_turn_%d", i);
		obs_data_set_default_double(settings, propName, 0.1);
		snprintf(propName, sizeof(propName), "imm_measurement_noise_x_%d", i);
		obs_data_set_default_double(settings, propName, 1.0);
		snprintf(propName, sizeof(propName), "imm_measurement_noise_y_%d", i);
		obs_data_set_default_double(settings, propName, 1.0);
		// 变分贝叶斯鲁棒滤波默认值（键名必须带 _%d，与 UI/读取一致）
		snprintf(propName, sizeof(propName), "vb_filter_group_%d", i);
		obs_data_set_default_bool(settings, propName, false);
		snprintf(propName, sizeof(propName), "vb_process_noise_pos_%d", i);
		obs_data_set_default_double(settings, propName, 0.1);
		snprintf(propName, sizeof(propName), "vb_process_noise_vel_%d", i);
		obs_data_set_default_double(settings, propName, 0.5);
		snprintf(propName, sizeof(propName), "vb_measurement_noise_x_%d", i);
		obs_data_set_default_double(settings, propName, 1.0);
		snprintf(propName, sizeof(propName), "vb_measurement_noise_y_%d", i);
		obs_data_set_default_double(settings, propName, 1.0);
		snprintf(propName, sizeof(propName), "vb_nu0_%d", i);
		obs_data_set_default_double(settings, propName, 5.0);
		snprintf(propName, sizeof(propName), "vb_rho_%d", i);
		obs_data_set_default_double(settings, propName, 0.97);
		snprintf(propName, sizeof(propName), "vb_iterations_%d", i);
		obs_data_set_default_int(settings, propName, 5);
		snprintf(propName, sizeof(propName), "vb_outlier_gate_%d", i);
		obs_data_set_default_double(settings, propName, 4.0);
		// OneEuro 默认值
		snprintf(propName, sizeof(propName), "use_one_euro_filter_%d", i);
		obs_data_set_default_bool(settings, propName, false);
		snprintf(propName, sizeof(propName), "one_euro_min_cutoff_%d", i);
		obs_data_set_default_double(settings, propName, 1.0);
		snprintf(propName, sizeof(propName), "one_euro_beta_%d", i);
		obs_data_set_default_double(settings, propName, 0.007);
		snprintf(propName, sizeof(propName), "one_euro_d_cutoff_%d", i);
		obs_data_set_default_double(settings, propName, 1.0);
		// 贝塞尔曲线移动参数默认值
		snprintf(propName, sizeof(propName), "bezier_movement_group_%d", i);
		obs_data_set_default_bool(settings, propName, false);
		snprintf(propName, sizeof(propName), "bezier_curvature_%d", i);
		obs_data_set_default_double(settings, propName, 0.3);
		snprintf(propName, sizeof(propName), "bezier_randomness_%d", i);
		obs_data_set_default_double(settings, propName, 0.2);
		
		// GhostTracker曲线轨迹默认值
		snprintf(propName, sizeof(propName), "ghost_tracker_group_%d", i);
		obs_data_set_default_bool(settings, propName, false);
		snprintf(propName, sizeof(propName), "ghost_curvature_%d", i);
		obs_data_set_default_double(settings, propName, 0.5);
		snprintf(propName, sizeof(propName), "ghost_noise_intensity_%d", i);
		obs_data_set_default_double(settings, propName, 12.0);
		snprintf(propName, sizeof(propName), "ghost_vertical_snap_%d", i);
		obs_data_set_default_double(settings, propName, 3.0);
		snprintf(propName, sizeof(propName), "ghost_noise_freq_%d", i);
		obs_data_set_default_double(settings, propName, 0.8);
	}

    obs_data_set_default_string(settings, "config_name", "");
    obs_data_set_default_string(settings, "config_list", "");
    obs_data_set_default_double(settings, "iou_threshold", 0.3);
    obs_data_set_default_int(settings, "max_lost_frames", 10);
    obs_data_set_default_int(settings, "target_switch_delay", 500);
    obs_data_set_default_double(settings, "target_switch_tolerance", 0.15);
    
    // 多指标融合追踪权重默认值
    obs_data_set_default_double(settings, "tracking_weight_iou", 0.4);
    obs_data_set_default_double(settings, "tracking_weight_center", 0.3);
    obs_data_set_default_double(settings, "tracking_weight_aspect", 0.15);
    obs_data_set_default_double(settings, "tracking_weight_area", 0.15);
    
    // 重识别参数默认值
    obs_data_set_default_int(settings, "max_reidentify_frames", 30);
    obs_data_set_default_double(settings, "reidentify_center_threshold", 0.1);

    obs_data_set_default_int(settings, "settings_page", 0);
    
    // 全局标准PID参数默认值
    obs_data_set_default_int(settings, "algorithm_type_global", 0);  // 默认高级PID
    obs_data_set_default_double(settings, "std_kp_global", 0.3);
    obs_data_set_default_double(settings, "std_ki_global", 0.01);
    obs_data_set_default_double(settings, "std_kd_global", 0.005);
    obs_data_set_default_double(settings, "std_output_limit_global", 50.0);
    obs_data_set_default_double(settings, "std_dead_zone_global", 0.3);
    obs_data_set_default_double(settings, "std_integral_deadzone_global", 1.0);
    obs_data_set_default_double(settings, "std_integral_threshold_global", 50.0);
    
    // ChrisPID参数默认值
    obs_data_set_default_double(settings, "chris_kp", 0.45);
    obs_data_set_default_double(settings, "chris_ki", 0.02);
    obs_data_set_default_double(settings, "chris_kd", 0.04);
    obs_data_set_default_double(settings, "chris_pred_weight_x", 0.5);
    obs_data_set_default_double(settings, "chris_pred_weight_y", 0.1);
    obs_data_set_default_double(settings, "chris_init_scale", 0.6);
    obs_data_set_default_double(settings, "chris_ramp_time", 0.5);
    obs_data_set_default_double(settings, "chris_output_max", 150.0);
    obs_data_set_default_double(settings, "chris_i_max", 100.0);
    obs_data_set_default_double(settings, "chris_d_filter_alpha", 0.3);

    // DynamicPID默认值
    obs_data_set_default_double(settings, "dynamic_kp", 0.5);
    obs_data_set_default_double(settings, "dynamic_ki", 0.1);
    obs_data_set_default_double(settings, "dynamic_kd", 0.05);
    obs_data_set_default_double(settings, "dynamic_target_threshold", 4.0);
    obs_data_set_default_double(settings, "dynamic_speed_multiplier", 1.0);
    obs_data_set_default_double(settings, "dynamic_min_coefficient", 1.6);
    obs_data_set_default_double(settings, "dynamic_max_coefficient", 2.7);
    obs_data_set_default_double(settings, "dynamic_transition_sharpness", 5.0);
    obs_data_set_default_double(settings, "dynamic_transition_midpoint", 0.0);
    obs_data_set_default_int(settings, "dynamic_min_data_points", 2);
    obs_data_set_default_double(settings, "dynamic_error_tolerance", 3.0);
    obs_data_set_default_double(settings, "dynamic_smoothing_factor", 0.8);
    
    // AdaptivePID默认值
    obs_data_set_default_double(settings, "adaptive_base_kp", 0.5);
    obs_data_set_default_double(settings, "adaptive_base_ki", 0.1);
    obs_data_set_default_double(settings, "adaptive_base_kd", 0.05);
    obs_data_set_default_double(settings, "adaptive_integral_threshold", 5.0);
    obs_data_set_default_double(settings, "adaptive_kp_threshold", 5.0);
    obs_data_set_default_double(settings, "adaptive_integral_rate", 0.1);
    obs_data_set_default_double(settings, "adaptive_kp_rate", 0.1);
    obs_data_set_default_double(settings, "adaptive_large_error_rate", 0.1);
    obs_data_set_default_double(settings, "adaptive_max_output", 1000.0);
    obs_data_set_default_double(settings, "adaptive_max_integral", 1000.0);
    obs_data_set_default_bool(settings, "adaptive_use_predictor", true);
    obs_data_set_default_double(settings, "adaptive_pred_weight_x", 0.5);
    obs_data_set_default_double(settings, "adaptive_pred_weight_y", 0.1);
    obs_data_set_default_double(settings, "adaptive_max_pred_time", 0.1);
    obs_data_set_default_double(settings, "adaptive_output_smoothing", 0.7);
    obs_data_set_default_double(settings, "adaptive_derivative_filter", 0.3);
    
    // IncrementalPID默认值
    obs_data_set_default_double(settings, "incremental_kp", 0.5);
    obs_data_set_default_double(settings, "incremental_ki", 0.1);
    obs_data_set_default_double(settings, "incremental_kd", 0.05);
    obs_data_set_default_double(settings, "incremental_speed_x", 1.0);
    obs_data_set_default_double(settings, "incremental_speed_y", 1.0);
    obs_data_set_default_int(settings, "incremental_aim_radius", 200);
    obs_data_set_default_bool(settings, "incremental_jitter", false);
    obs_data_set_default_bool(settings, "incremental_pid_enabled", true);
    obs_data_set_default_bool(settings, "incremental_side_comp", false);
    obs_data_set_default_double(settings, "incremental_side_comp_cap", 5.0);
    
    // 专业PID默认值
    obs_data_set_default_double(settings, "external_kp_x", 25.0);
    obs_data_set_default_double(settings, "external_ki_x", 0.0);
    obs_data_set_default_double(settings, "external_kd_x", 25.0);
    obs_data_set_default_double(settings, "external_kp_y", 30.0);
    obs_data_set_default_double(settings, "external_ki_y", 0.0);
    obs_data_set_default_double(settings, "external_kd_y", 30.0);
    obs_data_set_default_double(settings, "external_predict_x", 2.0);
    obs_data_set_default_double(settings, "external_predict_y", 0.0);
    obs_data_set_default_double(settings, "external_rate_x", 0.15);
    obs_data_set_default_double(settings, "external_rate_y", 0.1);
    obs_data_set_default_int(settings, "external_ki_mode", 1);
    obs_data_set_default_double(settings, "external_kp_limit", 9900.0);
    obs_data_set_default_double(settings, "external_ki_limit", 9900.0);
    obs_data_set_default_double(settings, "external_kd_limit", 9900.0);
    obs_data_set_default_double(settings, "external_output_limit", 0.0);
    obs_data_set_default_double(settings, "external_ki_rate", 0.005);
    obs_data_set_default_double(settings, "external_ki_deadband", 0.5);
    obs_data_set_default_double(settings, "delay_latency_ms", 12.0);
    obs_data_set_default_double(settings, "delay_ppc_x", 0.55);
    obs_data_set_default_double(settings, "delay_ppc_y", 0.55);
    obs_data_set_default_double(settings, "delay_response_alpha", 1.0);
    obs_data_set_default_double(settings, "delay_compensation_strength", 1.0);
    obs_data_set_default_double(settings, "delay_soft_start_rate", 1.0);
    // IMM 默认值已在 5 配置循环 imm_*_%d 中设置
    // 自适应PID控制器默认值（全局）
    obs_data_set_default_double(settings, "adaptive_pid_kp", 1.0);
    // 目标评分权重/速度前馈/速度增益调度/人形轨迹默认值
    obs_data_set_default_double(settings, "target_score_weight_dist", 0.6);
    obs_data_set_default_double(settings, "target_score_weight_conf", 0.4);
    obs_data_set_default_double(settings, "target_score_weight_class", 0.3);
    obs_data_set_default_string(settings, "target_class_priority_text", "");
    obs_data_set_default_double(settings, "velocity_feedforward", 0.0);
    obs_data_set_default_bool(settings, "adaptive_speed_schedule_enabled", false);
    obs_data_set_default_double(settings, "adaptive_speed_lo_speed", 60.0);
    obs_data_set_default_double(settings, "adaptive_speed_hi_speed", 180.0);
    obs_data_set_default_double(settings, "adaptive_speed_scale_lo_kp", 0.7);
    obs_data_set_default_double(settings, "adaptive_speed_scale_lo_kd", 0.7);
    obs_data_set_default_double(settings, "adaptive_speed_scale_hi_kp", 1.6);
    obs_data_set_default_double(settings, "adaptive_speed_scale_hi_kd", 1.4);
    obs_data_set_default_bool(settings, "enable_human_trajectory", false);
    obs_data_set_default_string(settings, "trajectory_model_path", "");
    obs_data_set_default_int(settings, "trajectory_points", 25);
    obs_data_set_default_double(settings, "adaptive_pid_ki", 0.1);
    obs_data_set_default_double(settings, "adaptive_pid_kd", 0.05);
    obs_data_set_default_double(settings, "adaptive_pid_dead_zone", 0.3);
    obs_data_set_default_double(settings, "adaptive_pid_integral_limit", 100.0);
    obs_data_set_default_double(settings, "adaptive_pid_integral_deadzone", 1.0);
    obs_data_set_default_double(settings, "adaptive_pid_integral_gain_threshold", 50.0);
    obs_data_set_default_double(settings, "adaptive_pid_integral_gain_rate", 0.015);
    obs_data_set_default_double(settings, "adaptive_pid_output_limit", 10.0);
    obs_data_set_default_double(settings, "incremental_side_comp_denom", 1.0);
    obs_data_set_default_double(settings, "incremental_input_alpha", 0.3);
    obs_data_set_default_double(settings, "incremental_d_alpha", 0.2);
    obs_data_set_default_double(settings, "incremental_output_alpha", 0.4);

    // 准星检测参数默认值
    obs_data_set_default_bool(settings, "crosshair_enabled", false);
    obs_data_set_default_int(settings, "crosshair_h_min", 0);
    obs_data_set_default_int(settings, "crosshair_h_max", 180);
    obs_data_set_default_int(settings, "crosshair_s_min", 100);
    obs_data_set_default_int(settings, "crosshair_s_max", 255);
    obs_data_set_default_int(settings, "crosshair_v_min", 100);
    obs_data_set_default_int(settings, "crosshair_v_max", 255);
    obs_data_set_default_int(settings, "crosshair_manual_r", 0);
    obs_data_set_default_int(settings, "crosshair_manual_g", 255);
    obs_data_set_default_int(settings, "crosshair_manual_b", 0);
    obs_data_set_default_int(settings, "crosshair_h_tolerance", 10);
    obs_data_set_default_int(settings, "crosshair_s_tolerance", 40);
    obs_data_set_default_int(settings, "crosshair_v_tolerance", 40);
    obs_data_set_default_int(settings, "crosshair_morph_kernel", 3);
    obs_data_set_default_int(settings, "crosshair_erode_iter", 0);
    obs_data_set_default_int(settings, "crosshair_dilate_iter", 1);
    obs_data_set_default_int(settings, "crosshair_grid_rows", 4);
    obs_data_set_default_int(settings, "crosshair_grid_cols", 4);
    obs_data_set_default_double(settings, "crosshair_quantile_threshold", 0.01);
    obs_data_set_default_string(settings, "crosshair_template_path", "");
    obs_data_set_default_double(settings, "crosshair_match_threshold", 0.6);
    obs_data_set_default_int(settings, "crosshair_min_area", 10);
    obs_data_set_default_int(settings, "crosshair_max_area", 50000);
    obs_data_set_default_bool(settings, "crosshair_shape_filter_enabled", false);
    obs_data_set_default_int(settings, "crosshair_shape_type", 0);
    obs_data_set_default_double(settings, "crosshair_min_fill_ratio", 0.05);
    obs_data_set_default_double(settings, "crosshair_max_fill_ratio", 0.8);
    obs_data_set_default_double(settings, "crosshair_min_aspect_ratio", 0.3);
    obs_data_set_default_double(settings, "crosshair_max_aspect_ratio", 3.0);
    obs_data_set_default_int(settings, "crosshair_detect_interval", 1);
    obs_data_set_default_int(settings, "crosshair_search_radius", 0);
    obs_data_set_default_bool(settings, "crosshair_color_isolation", false);
    obs_data_set_default_bool(settings, "crosshair_debug_mask", false);
#endif
}

void yolo_detector_filter_update(void *data, obs_data_t *settings)
{
	obs_log(LOG_INFO, "YOLO detector filter updated");

	auto *ptr = static_cast<std::shared_ptr<yolo_detector_filter> *>(data);
	if (!ptr) {
		return;
	}

	std::shared_ptr<yolo_detector_filter> tf = *ptr;
	if (!tf) {
		return;
	}

	tf->isDisabled = true;

	std::string newModelPath = obs_data_get_string(settings, "model_path");
	std::string newInferenceBackend = obs_data_get_string(settings, "inference_backend");
	if (newInferenceBackend != "fydnn") newInferenceBackend = "onnxruntime";
	IYoloModel::Version newModelVersion = static_cast<IYoloModel::Version>(obs_data_get_int(settings, "model_version"));
	std::string newUseGPU = obs_data_get_string(settings, "use_gpu");
	uint32_t newNumThreads = (uint32_t)obs_data_get_int(settings, "num_threads");
	int newInputResolution = (int)obs_data_get_int(settings, "input_resolution");
	
	bool needModelUpdate = false;
	{
		std::lock_guard<std::mutex> lock(tf->yoloModelMutex);
		needModelUpdate = (newModelPath != tf->modelPath || newInferenceBackend != tf->inferenceBackend || newModelVersion != tf->modelVersion || newUseGPU != tf->useGPU || newNumThreads != tf->numThreads || newInputResolution != tf->inputResolution || !tf->yoloModel);
	}
	
	if (needModelUpdate) {
		tf->modelPath = newModelPath;
		tf->inferenceBackend = newInferenceBackend;
		tf->modelVersion = newModelVersion;
		tf->useGPU = newUseGPU;
		tf->numThreads = newNumThreads;
		tf->inputResolution = newInputResolution;
		
		if (!tf->modelPath.empty()) {
			try {
				obs_log(LOG_INFO, "[YOLO Filter] Loading new model: %s (backend: %s, device: %s)", tf->modelPath.c_str(), tf->inferenceBackend.c_str(), tf->useGPU.c_str());

				std::shared_ptr<IYoloModel> newYoloModel;
#ifdef _WIN32
				if (tf->inferenceBackend == "fydnn") {
					newYoloModel = std::make_shared<FydnnModel>(tf->modelVersion);
				} else
#endif
				newYoloModel = std::make_shared<ModelYOLO>(tf->modelVersion);

				newYoloModel->loadModel(tf->modelPath, tf->useGPU, (int)tf->numThreads, tf->inputResolution);

				obs_log(LOG_INFO, "[YOLO Filter] Model loaded successfully");

				std::lock_guard<std::mutex> lock(tf->yoloModelMutex);
				tf->yoloModel = std::move(newYoloModel);

			} catch (const std::exception& e) {
				obs_log(LOG_ERROR, "[YOLO Filter] Failed to load model: %s", e.what());
				std::lock_guard<std::mutex> lock(tf->yoloModelMutex);
				tf->yoloModel.reset();
			}
		} else {
			std::lock_guard<std::mutex> lock(tf->yoloModelMutex);
			tf->yoloModel.reset();
		}
	}
	
	tf->confidenceThreshold = (float)obs_data_get_double(settings, "confidence_threshold");
	
#ifdef _WIN32
		tf->useGpuTextureInference = obs_data_get_bool(settings, "use_gpu_texture_inference");
		if (tf->inferenceBackend == "fydnn" && tf->useGpuTextureInference) {
			obs_log(LOG_WARNING, "[YOLO Filter] fydnn backend uses Vulkan host staging; GPU texture inference disabled for this model");
			tf->useGpuTextureInference = false;
		}
		// GPU纹理推理支持CUDA、TensorRT和DML设备
		if (tf->useGpuTextureInference && tf->useGPU != "cuda" && tf->useGPU != "tensorrt" && tf->useGPU != "dml") {
			obs_log(LOG_WARNING, "[YOLO Filter] GPU纹理推理需要CUDA、TensorRT或DML设备，已禁用");
			tf->useGpuTextureInference = false;
		}
		if (tf->useGpuTextureInference) {
			// Safe path for all EPs: render-thread CPU letterbox → float CHW → ORT EP.
			// D3D11 cudaGraphics interop is disabled (causes DXGI device-removed / TDR).
			tf->dmlPreprocessor.initialize();
			if (tf->useGPU == "cuda" || tf->useGPU == "tensorrt") {
				obs_log(LOG_INFO, "[YOLO Filter] GPU纹理推理: float-buffer 路径 (device=%s, 无D3D11 interop)",
					tf->useGPU.c_str());
			} else if (tf->useGPU == "dml") {
				obs_log(LOG_INFO, "[YOLO Filter] GPU纹理推理: DML float-buffer 路径");
			}
		} else {
			tf->dmlReadyIdx.store(-1, std::memory_order_release);
		}
#endif
	tf->nmsThreshold = (float)obs_data_get_double(settings, "nms_threshold");
	tf->targetClassId = (int)obs_data_get_int(settings, "target_class");
	tf->inferenceIntervalFrames = (int)obs_data_get_int(settings, "inference_interval_frames");
	
	{
		std::lock_guard<std::mutex> lock(tf->yoloModelMutex);
		if (tf->yoloModel) {
			tf->yoloModel->setConfidenceThreshold(tf->confidenceThreshold);
			tf->yoloModel->setNMSThreshold(tf->nmsThreshold);

			// 检查是否有多个目标类别设置
			std::string targetClassesText = obs_data_get_string(settings, "target_classes_text");
			if (!targetClassesText.empty()) {
				// 解析逗号分隔的类别ID 或 类别名（模型 metadata names）
				std::vector<int> selectedClasses;
				std::vector<std::string> classNames = tf->yoloModel->getClassNames();
				const auto trimItem = [](std::string s) {
					const char *ws = " \t\r\n";
					size_t b = s.find_first_not_of(ws);
					if (b == std::string::npos) return std::string();
					size_t e = s.find_last_not_of(ws);
					return s.substr(b, e - b + 1);
				};
				std::stringstream ss(targetClassesText);
				std::string item;
				while (std::getline(ss, item, ',')) {
					item = trimItem(item);
					if (item.empty())
						continue;
					int classId = -1;
					try {
						classId = std::stoi(item);
					} catch (...) {
						// 按名称匹配模型内嵌类别名
						for (size_t ci = 0; ci < classNames.size(); ++ci) {
							if (classNames[ci] == item) {
								classId = static_cast<int>(ci);
								break;
							}
						}
					}
					if (classId >= 0) {
						selectedClasses.push_back(classId);
						obs_log(LOG_INFO, "[YOLO Filter] target class '%s' -> id %d",
								item.c_str(), classId);
					}
				}
				if (!selectedClasses.empty()) {
					tf->yoloModel->setTargetClasses(selectedClasses);
					tf->targetClasses = selectedClasses;
					// 解析各类别优先级(与 targetClasses 同序)。格式: "1.0,2.0,0.5"
					// 数量不足时剩余类别用 1.0(同等); 留空则全为 1.0。
					tf->targetClassPriority.assign(selectedClasses.size(), 1.0f);
					std::string prioText = obs_data_get_string(settings, "target_class_priority_text");
					if (!prioText.empty()) {
						std::stringstream ps(prioText);
						std::string pitem;
						size_t idx = 0;
						while (std::getline(ps, pitem, ',') && idx < tf->targetClassPriority.size()) {
							try {
								tf->targetClassPriority[idx] = std::max(0.0f, std::stof(pitem));
							} catch (...) {
								// 无效数字保持 1.0
							}
							++idx;
						}
					}
				} else {
					tf->yoloModel->setTargetClass(tf->targetClassId);
					tf->targetClasses.clear();
					tf->targetClassPriority.clear();
				}
			} else {
				// 使用单个目标类别
				tf->yoloModel->setTargetClass(tf->targetClassId);
				tf->targetClasses.clear();
			}
		}
	}
	
	// 推理状态 - 只有当设置中明确存在时才更新，避免参数调整时重置
	if (obs_data_has_user_value(settings, "is_inferencing")) {
		tf->isInferencing = obs_data_get_bool(settings, "is_inferencing");
	}
	
	bool showDetectionResults = obs_data_get_bool(settings, "show_detection_results");
	tf->showDetectionResults = showDetectionResults;
	tf->showBBox = showDetectionResults;
	tf->showLabel = showDetectionResults;
	tf->showConfidence = showDetectionResults;
	tf->bboxLineWidth = (int)obs_data_get_int(settings, "bbox_line_width");
	tf->bboxColor = (uint32_t)obs_data_get_int(settings, "bbox_color");
	
	tf->showFOV = obs_data_get_bool(settings, "show_fov");
	int newFovRadius = (int)obs_data_get_int(settings, "fov_radius");
	bool fovRadiusChanged = (newFovRadius != tf->fovRadius);
	tf->fovRadius = newFovRadius;
	
	// 如果FOV半径改变且不在过渡中，更新当前FOV半径
	if (fovRadiusChanged && !tf->isFovTransitioning) {
		tf->currentFovRadius = static_cast<float>(tf->fovRadius);
	}
	
	tf->showFOVCircle = obs_data_get_bool(settings, "show_fov_circle");
	tf->showFOVCross = obs_data_get_bool(settings, "show_fov_cross");
	tf->fovCrossLineScale = (int)obs_data_get_int(settings, "fov_cross_line_scale");
	tf->fovCrossLineThickness = (int)obs_data_get_int(settings, "fov_cross_line_thickness");
	tf->fovCircleThickness = (int)obs_data_get_int(settings, "fov_circle_thickness");
	tf->fovColor = (uint32_t)obs_data_get_int(settings, "fov_color");

	// 第二个FOV设置
	tf->useDynamicFOV = obs_data_get_bool(settings, "use_dynamic_fov");
	tf->showFOV2 = obs_data_get_bool(settings, "show_fov2");
	// 确保第二个FOV的半径不超过第一个FOV的半径
	int requestedFOV2 = (int)obs_data_get_int(settings, "fov_radius2");
	tf->fovRadius2 = std::min(requestedFOV2, tf->fovRadius);
	tf->fovColor2 = (uint32_t)obs_data_get_int(settings, "fov_color2");
	
	// 动态FOV参数
	tf->dynamicFovShrinkPercent = (float)obs_data_get_int(settings, "dynamic_fov_shrink_percent") / 100.0f;
	tf->dynamicFovTransitionTime = (float)obs_data_get_int(settings, "dynamic_fov_transition_time");

	// KalmanFilter 追踪参数
	bool newUseKalmanTracker = obs_data_get_bool(settings, "use_kalman_tracker");
	int newKalmanGenerateThreshold = (int)obs_data_get_int(settings, "kalman_generate_threshold");
	int newKalmanTerminateCount = (int)obs_data_get_int(settings, "kalman_terminate_count");
	tf->showKalmanPredictions = obs_data_get_bool(settings, "show_kalman_predictions");
	tf->kalmanPredictionFrames = (int)obs_data_get_int(settings, "kalman_prediction_frames");
	tf->showKalmanTrajectories = obs_data_get_bool(settings, "show_kalman_trajectories");
	
	if (tf->useKalmanTracker != newUseKalmanTracker || 
	    tf->kalmanGenerateThreshold != newKalmanGenerateThreshold ||
	    tf->kalmanTerminateCount != newKalmanTerminateCount) {
		tf->useKalmanTracker = newUseKalmanTracker;
		tf->kalmanGenerateThreshold = newKalmanGenerateThreshold;
		tf->kalmanTerminateCount = newKalmanTerminateCount;
		if (tf->useKalmanTracker) {
			tf->kalmanTracker.init(tf->kalmanGenerateThreshold, tf->kalmanTerminateCount);
		} else {
			tf->kalmanTracker.reset();
		}
	}

	// 神经网络轨迹生成器参数（全局设置，应用到所有配置）
	for (int i = 0; i < yolo_detector_filter::MAX_CONFIGS; i++) {
		tf->mouseConfigs[i].enableNeuralPath = obs_data_get_bool(settings, "enable_neural_path");
		tf->mouseConfigs[i].neuralPathPoints = (int)obs_data_get_int(settings, "neural_path_points");
		tf->mouseConfigs[i].neuralMouseStepSize = obs_data_get_double(settings, "neural_mouse_step_size");
		tf->mouseConfigs[i].neuralTargetRadius = (int)obs_data_get_int(settings, "neural_target_radius");
		tf->mouseConfigs[i].neuralConsumePerFrame = (int)obs_data_get_int(settings, "neural_consume_per_frame");
		tf->mouseConfigs[i].enableNeuralPathDebug = obs_data_get_bool(settings, "enable_neural_path_debug");
	}
	
	// 日志：神经网络配置读取结果
	static int configReadCount = 0;
	configReadCount++;
	if ((configReadCount <= 3 || tf->mouseConfigs[0].enableNeuralPath) && tf->mouseConfigs[0].enableNeuralPathDebug) {
		obs_log(LOG_INFO, "[NeuralPath-Config] READ: enableNeuralPath=%d, neuralPathPoints=%d, neuralMouseStepSize=%.1f, neuralTargetRadius=%d, debug=%d",
				tf->mouseConfigs[0].enableNeuralPath ? 1 : 0,
				tf->mouseConfigs[0].neuralPathPoints,
				tf->mouseConfigs[0].neuralMouseStepSize,
				tf->mouseConfigs[0].neuralTargetRadius,
				tf->mouseConfigs[0].enableNeuralPathDebug ? 1 : 0);
	}

	tf->labelFontScale = (float)obs_data_get_double(settings, "label_font_scale");

	tf->useRegion = obs_data_get_bool(settings, "use_region");
	tf->regionX = (int)obs_data_get_int(settings, "region_x");
	tf->regionY = (int)obs_data_get_int(settings, "region_y");
	tf->regionWidth = (int)obs_data_get_int(settings, "region_width");
	tf->regionHeight = (int)obs_data_get_int(settings, "region_height");

	tf->exportCoordinates = obs_data_get_bool(settings, "export_coordinates");
	tf->coordinateOutputPath = obs_data_get_string(settings, "coordinate_output_path");

#ifdef _WIN32
	bool newShowFloatingWindow = obs_data_get_bool(settings, "show_floating_window");
	int newFloatingWindowWidth = (int)obs_data_get_int(settings, "floating_window_width");
	int newFloatingWindowHeight = (int)obs_data_get_int(settings, "floating_window_height");
	bool newShowPidDebugWindow = obs_data_get_bool(settings, "show_pid_debug_window");

	if (newShowFloatingWindow != tf->showFloatingWindow || 
	    newFloatingWindowWidth != tf->floatingWindowWidth || 
	    newFloatingWindowHeight != tf->floatingWindowHeight) {
		tf->showFloatingWindow = newShowFloatingWindow;
		tf->floatingWindowWidth = newFloatingWindowWidth;
		tf->floatingWindowHeight = newFloatingWindowHeight;

		if (tf->showFloatingWindow) {
			createFloatingWindow(tf.get());
		} else {
			destroyFloatingWindow(tf.get());
		}
	}

	if (newShowPidDebugWindow != tf->showPidDebugWindow) {
		tf->showPidDebugWindow = newShowPidDebugWindow;
		if (tf->showPidDebugWindow) {
			createPidDebugWindow(tf.get());
		} else {
			destroyPidDebugWindow(tf.get());
		}
	}

	tf->showTrackIdInFloatingWindow = obs_data_get_bool(settings, "show_track_id_in_floating_window");

	tf->currentConfigIndex = (int)obs_data_get_int(settings, "mouse_config_select");

	for (int i = 0; i < 5; i++) {
		char propName[64];

		snprintf(propName, sizeof(propName), "enable_config_%d", i);
		tf->mouseConfigs[i].enabled = obs_data_get_bool(settings, propName);

		snprintf(propName, sizeof(propName), "hotkey_%d", i);
		tf->mouseConfigs[i].hotkey = (int)obs_data_get_int(settings, propName);


		snprintf(propName, sizeof(propName), "controller_type_%d", i);
		tf->mouseConfigs[i].controllerType = (int)obs_data_get_int(settings, propName);

		snprintf(propName, sizeof(propName), "logi_driver_type_%d", i);
		tf->mouseConfigs[i].logiDriverType = (int)obs_data_get_int(settings, propName);

		snprintf(propName, sizeof(propName), "makcu_port_%d", i);
		tf->mouseConfigs[i].makcuPort = obs_data_get_string(settings, propName);

		snprintf(propName, sizeof(propName), "makcu_baud_rate_%d", i);
		tf->mouseConfigs[i].makcuBaudRate = (int)obs_data_get_int(settings, propName);

		// 高级PID(AdvancedPID)专属参数。UI 滑块存在但读取曾整段缺失,
		// 导致怎么调都没反应 —— 一直用构造函数里的默认值。
		// 注意增益量级: AiModPID 的 Kp 默认 25, 这里的 P 默认 0.6, 差 40 倍。
		// 两个算法的滑块范围虽都已放宽到 0~10, 但切算法后仍需重新适配手感。
		snprintf(propName, sizeof(propName), "p_min_%d", i);
		tf->mouseConfigs[i].pMin = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "p_max_%d", i);
		tf->mouseConfigs[i].pMax = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "p_slope_%d", i);
		tf->mouseConfigs[i].pSlope = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "d_%d", i);
		tf->mouseConfigs[i].d = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "i_%d", i);
		tf->mouseConfigs[i].i = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "derivative_filter_alpha_%d", i);
		tf->mouseConfigs[i].derivativeFilterAlpha = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "adaptive_p_gain_rate_%d", i);
		tf->mouseConfigs[i].adaptivePGainRate = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "d_term_scale_%d", i);
		tf->mouseConfigs[i].dTermScale = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "integral_limit_%d", i);
		tf->mouseConfigs[i].integralLimit = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "integral_rate_%d", i);
		tf->mouseConfigs[i].integralRate = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "p_gain_ramp_initial_scale_%d", i);
		tf->mouseConfigs[i].pGainRampInitialScale = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "p_gain_ramp_duration_%d", i);
		tf->mouseConfigs[i].pGainRampDuration = (float)obs_data_get_double(settings, propName);

		snprintf(propName, sizeof(propName), "target_y_offset_%d", i);
		tf->mouseConfigs[i].targetYOffset = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "max_pixel_move_%d", i);
		tf->mouseConfigs[i].maxPixelMove = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "dead_zone_pixels_%d", i);
		tf->mouseConfigs[i].deadZonePixels = (float)obs_data_get_double(settings, propName);

		snprintf(propName, sizeof(propName), "screen_offset_x_%d", i);
		tf->mouseConfigs[i].screenOffsetX = (int)obs_data_get_int(settings, propName);
		snprintf(propName, sizeof(propName), "screen_offset_y_%d", i);
		tf->mouseConfigs[i].screenOffsetY = (int)obs_data_get_int(settings, propName);
		snprintf(propName, sizeof(propName), "screen_width_%d", i);
		tf->mouseConfigs[i].screenWidth = (int)obs_data_get_int(settings, propName);
		snprintf(propName, sizeof(propName), "screen_height_%d", i);
		tf->mouseConfigs[i].screenHeight = (int)obs_data_get_int(settings, propName);

		snprintf(propName, sizeof(propName), "enable_y_axis_unlock_%d", i);
		tf->mouseConfigs[i].enableYAxisUnlock = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "y_axis_unlock_delay_%d", i);
		tf->mouseConfigs[i].yAxisUnlockDelay = (int)obs_data_get_int(settings, propName);

		snprintf(propName, sizeof(propName), "auto_trigger_group_%d", i);
		tf->mouseConfigs[i].enableAutoTrigger = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "trigger_radius_%d", i);
		tf->mouseConfigs[i].triggerRadius = (int)obs_data_get_int(settings, propName);
		snprintf(propName, sizeof(propName), "trigger_cooldown_%d", i);
		tf->mouseConfigs[i].triggerCooldown = (int)obs_data_get_int(settings, propName);
		snprintf(propName, sizeof(propName), "trigger_fire_delay_%d", i);
		tf->mouseConfigs[i].triggerFireDelay = (int)obs_data_get_int(settings, propName);
		snprintf(propName, sizeof(propName), "trigger_fire_duration_%d", i);
		tf->mouseConfigs[i].triggerFireDuration = (int)obs_data_get_int(settings, propName);
		snprintf(propName, sizeof(propName), "trigger_interval_%d", i);
		tf->mouseConfigs[i].triggerInterval = (int)obs_data_get_int(settings, propName);
		snprintf(propName, sizeof(propName), "enable_trigger_delay_random_%d", i);
		tf->mouseConfigs[i].enableTriggerDelayRandom = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "trigger_delay_random_min_%d", i);
		tf->mouseConfigs[i].triggerDelayRandomMin = (int)obs_data_get_int(settings, propName);
		snprintf(propName, sizeof(propName), "trigger_delay_random_max_%d", i);
		tf->mouseConfigs[i].triggerDelayRandomMax = (int)obs_data_get_int(settings, propName);
		snprintf(propName, sizeof(propName), "enable_trigger_duration_random_%d", i);
		tf->mouseConfigs[i].enableTriggerDurationRandom = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "trigger_duration_random_min_%d", i);
		tf->mouseConfigs[i].triggerDurationRandomMin = (int)obs_data_get_int(settings, propName);
		snprintf(propName, sizeof(propName), "trigger_duration_random_max_%d", i);
		tf->mouseConfigs[i].triggerDurationRandomMax = (int)obs_data_get_int(settings, propName);
		snprintf(propName, sizeof(propName), "trigger_move_compensation_%d", i);
		tf->mouseConfigs[i].triggerMoveCompensation = (int)obs_data_get_int(settings, propName);

		// 积分参数更新
		snprintf(propName, sizeof(propName), "prediction_weight_x_%d", i);
		tf->mouseConfigs[i].predictionWeightX = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "prediction_weight_y_%d", i);
		tf->mouseConfigs[i].predictionWeightY = (float)obs_data_get_double(settings, propName);

		// 读取持续自瞄和后坐力控制配置
		snprintf(propName, sizeof(propName), "continuous_aim_%d", i);
		tf->mouseConfigs[i].continuousAimEnabled = obs_data_get_bool(settings, propName);
		tf->mouseConfigs[i].enableNeuralPath = obs_data_get_bool(settings, "enable_neural_path");
		tf->mouseConfigs[i].neuralMouseStepSize = obs_data_get_double(settings, "neural_mouse_step_size");
		tf->mouseConfigs[i].enableNeuralPathDebug = obs_data_get_bool(settings, "enable_neural_path_debug");
		// ↓ 以下每一项都必须先 snprintf 更新 propName。
		//   历史 bug: 这一段曾连续 15 行沿用上面的 "continuous_aim_%d" 键名,
		//   导致 enabled / autoTrigger / makcuPort 等全部被 continuous_aim 的值覆盖
		//   —— 表现为"勾了启用此配置却仍不生效"、"没开自动扳机却持续开火"。
		snprintf(propName, sizeof(propName), "enable_config_%d", i);
		tf->mouseConfigs[i].enabled = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "makcu_port_%d", i);
		tf->mouseConfigs[i].makcuPort = obs_data_get_string(settings, propName);
		snprintf(propName, sizeof(propName), "enable_y_axis_unlock_%d", i);
		tf->mouseConfigs[i].enableYAxisUnlock = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "auto_trigger_group_%d", i);
		tf->mouseConfigs[i].enableAutoTrigger = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "enable_trigger_delay_random_%d", i);
		tf->mouseConfigs[i].enableTriggerDelayRandom = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "enable_trigger_duration_random_%d", i);
		tf->mouseConfigs[i].enableTriggerDurationRandom = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "recoil_group_%d", i);
		tf->mouseConfigs[i].autoRecoilControlEnabled = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "derivative_predictor_group_%d", i);
		tf->mouseConfigs[i].useDerivativePredictor = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "smith_predictor_group_%d", i);
		tf->mouseConfigs[i].smithPredictorEnabled = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "smith_auto_tau_%d", i);
		tf->mouseConfigs[i].smithAutoTau = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "imm_enabled_%d", i);
		tf->mouseConfigs[i].immFilterEnabled = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "vb_filter_group_%d", i);
		tf->mouseConfigs[i].useVbFilter = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "use_one_euro_filter_%d", i);
		tf->mouseConfigs[i].useOneEuroFilter = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "bezier_movement_group_%d", i);
		tf->mouseConfigs[i].enableBezierMovement = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "ghost_tracker_group_%d", i);
		tf->mouseConfigs[i].enableGhostTracker = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "recoil_group_%d", i);
		tf->mouseConfigs[i].autoRecoilControlEnabled = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "recoil_strength_%d", i);
		tf->mouseConfigs[i].recoilStrength = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "recoil_speed_%d", i);
		tf->mouseConfigs[i].recoilSpeed = (int)obs_data_get_int(settings, propName);
		snprintf(propName, sizeof(propName), "recoil_pid_gain_scale_%d", i);
		tf->mouseConfigs[i].recoilPidGainScale = (float)obs_data_get_double(settings, propName);
		// DerivativePredictor参数
		snprintf(propName, sizeof(propName), "derivative_predictor_group_%d", i);
		tf->mouseConfigs[i].useDerivativePredictor = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "prediction_weight_x_%d", i);
		tf->mouseConfigs[i].predictionWeightX = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "prediction_weight_y_%d", i);
		tf->mouseConfigs[i].predictionWeightY = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "max_prediction_time_%d", i);
		tf->mouseConfigs[i].maxPredictionTime = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "mouse_latency_ms_%d", i);
		tf->mouseConfigs[i].mouseLatencyMs = (float)obs_data_get_int(settings, propName);
		snprintf(propName, sizeof(propName), "max_prediction_pixels_%d", i);
		tf->mouseConfigs[i].maxPredictionPixels = (float)obs_data_get_int(settings, propName);
		// Smith预估器参数
		snprintf(propName, sizeof(propName), "smith_predictor_group_%d", i);
		tf->mouseConfigs[i].smithPredictorEnabled = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "smith_model_gain_%d", i);
		tf->mouseConfigs[i].smithModelGain = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "smith_model_tau_%d", i);
		tf->mouseConfigs[i].smithModelTau = (float)obs_data_get_double(settings, propName);
snprintf(propName, sizeof(propName), "smith_auto_tau_%d", i);
tf->mouseConfigs[i].smithAutoTau = obs_data_get_bool(settings, propName);
		// IMM交互多模型滤波器参数
		snprintf(propName, sizeof(propName), "imm_filter_group_%d", i);
		tf->mouseConfigs[i].immFilterEnabled = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "imm_process_noise_pos_%d", i);
		tf->mouseConfigs[i].immProcessNoisePos = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "imm_process_noise_vel_%d", i);
		tf->mouseConfigs[i].immProcessNoiseVel = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "imm_process_noise_acc_%d", i);
		tf->mouseConfigs[i].immProcessNoiseAcc = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "imm_process_noise_turn_%d", i);
		tf->mouseConfigs[i].immProcessNoiseTurn = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "imm_measurement_noise_x_%d", i);
		tf->mouseConfigs[i].immMeasurementNoiseX = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "imm_measurement_noise_y_%d", i);
		tf->mouseConfigs[i].immMeasurementNoiseY = (float)obs_data_get_double(settings, propName);
		tf->mouseConfigs[i].immActiveModels = 3;
		// 变分贝叶斯鲁棒滤波器参数
		snprintf(propName, sizeof(propName), "vb_filter_group_%d", i);
		tf->mouseConfigs[i].useVbFilter = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "vb_process_noise_pos_%d", i);
		tf->mouseConfigs[i].vbProcessNoisePos = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "vb_process_noise_vel_%d", i);
		tf->mouseConfigs[i].vbProcessNoiseVel = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "vb_measurement_noise_x_%d", i);
		tf->mouseConfigs[i].vbMeasurementNoiseX = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "vb_measurement_noise_y_%d", i);
		tf->mouseConfigs[i].vbMeasurementNoiseY = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "vb_nu0_%d", i);
		tf->mouseConfigs[i].vbNu0 = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "vb_rho_%d", i);
		tf->mouseConfigs[i].vbRho = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "vb_iterations_%d", i);
		tf->mouseConfigs[i].vbIterations = (int)obs_data_get_int(settings, propName);
		snprintf(propName, sizeof(propName), "vb_outlier_gate_%d", i);
		tf->mouseConfigs[i].vbOutlierGate = (float)obs_data_get_double(settings, propName);
		// OneEuro 误差滤波
		snprintf(propName, sizeof(propName), "use_one_euro_filter_%d", i);
		tf->mouseConfigs[i].useOneEuroFilter = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "one_euro_min_cutoff_%d", i);
		tf->mouseConfigs[i].oneEuroMinCutoff = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "one_euro_beta_%d", i);
		tf->mouseConfigs[i].oneEuroBeta = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "one_euro_d_cutoff_%d", i);
		tf->mouseConfigs[i].oneEuroDCutoff = (float)obs_data_get_double(settings, propName);
		// 贝塞尔曲线移动参数
		snprintf(propName, sizeof(propName), "bezier_movement_group_%d", i);
		tf->mouseConfigs[i].enableBezierMovement = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "bezier_curvature_%d", i);
		tf->mouseConfigs[i].bezierCurvature = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "bezier_randomness_%d", i);
		tf->mouseConfigs[i].bezierRandomness = (float)obs_data_get_double(settings, propName);
		
		// GhostTracker曲线轨迹参数
		snprintf(propName, sizeof(propName), "ghost_tracker_group_%d", i);
		tf->mouseConfigs[i].enableGhostTracker = obs_data_get_bool(settings, propName);
		snprintf(propName, sizeof(propName), "ghost_curvature_%d", i);
		tf->mouseConfigs[i].ghostCurvature = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "ghost_noise_intensity_%d", i);
		tf->mouseConfigs[i].ghostNoiseIntensity = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "ghost_vertical_snap_%d", i);
		tf->mouseConfigs[i].ghostVerticalSnapRatio = (float)obs_data_get_double(settings, propName);
		snprintf(propName, sizeof(propName), "ghost_noise_freq_%d", i);
		tf->mouseConfigs[i].ghostNoiseFreq = (float)obs_data_get_double(settings, propName);
	}

	tf->targetSwitchDelayMs = (int)obs_data_get_int(settings, "target_switch_delay");
	tf->targetSwitchTolerance = (float)obs_data_get_double(settings, "target_switch_tolerance");

	// 读取全局算法类型参数（旧配置 2/3/4 = 已删除算法，收敛到自适应PID）
	int algoGlobal = (int)obs_data_get_int(settings, "algorithm_type_global");
	// 旧值迁移: 精简前是 0=Advanced 1=External 2=Adaptive 3=AiMod, 现在只有 0=Advanced 1=AiMod。
	//
	// ⚠ 关键: 新枚举里 1 已经是 AiModPID, 不能把旧值 1(External) 也映射到 1,
	//   更不能让它 fallthrough 到默认分支 —— 那会把用户选的 AiMod 劫持成 AdvancedPID,
	//   表现为"切到 AiMod 后行为仍是高级PID, 调 AiMod 参数完全无效"。
	// 正确做法: 旧 3(AiMod) → 新 1; 其余(含旧 0/1/2) → 新 0。
	switch (algoGlobal) {
		case 10: algoGlobal = 10; break;  // 云台视觉伺服 (DelayCompensator)
		case 3:  algoGlobal = 1; break;   // 旧 AiMod → 新 AiMod
		case 1:  algoGlobal = 1; break;   // 已是新枚举的 AiMod, 原样保留
		default: algoGlobal = 0; break;   // 旧 0/2(Advanced/Adaptive) 与越界 → Advanced
	}
	tf->algorithmTypeGlobal = algoGlobal;

	// 专业PID参数
	tf->externalKpX = (float)obs_data_get_double(settings, "external_kp_x");
	tf->externalKiX = (float)obs_data_get_double(settings, "external_ki_x");
	tf->externalKdX = (float)obs_data_get_double(settings, "external_kd_x");
	tf->externalKpY = (float)obs_data_get_double(settings, "external_kp_y");
	tf->externalKiY = (float)obs_data_get_double(settings, "external_ki_y");
	tf->externalKdY = (float)obs_data_get_double(settings, "external_kd_y");
	tf->externalPredictX = (float)obs_data_get_double(settings, "external_predict_x");
	tf->externalPredictY = (float)obs_data_get_double(settings, "external_predict_y");
	tf->externalRateX = (float)obs_data_get_double(settings, "external_rate_x");
	tf->externalRateY = (float)obs_data_get_double(settings, "external_rate_y");
	tf->externalKiMode = (float)obs_data_get_int(settings, "external_ki_mode");
	tf->externalKpLimit = (float)obs_data_get_double(settings, "external_kp_limit");
	tf->externalKiLimit = (float)obs_data_get_double(settings, "external_ki_limit");
	tf->externalKdLimit = (float)obs_data_get_double(settings, "external_kd_limit");
	tf->externalOutputLimit = (float)obs_data_get_double(settings, "external_output_limit");
	tf->externalKiRate = (float)obs_data_get_double(settings, "external_ki_rate");
	tf->externalKiDeadband = (float)obs_data_get_double(settings, "external_ki_deadband");

	// 云台视觉伺服 (DelayCompensator) 参数
	tf->delayLatencyMs = (float)obs_data_get_double(settings, "delay_latency_ms");
	tf->delayPixelsPerCountX = (float)obs_data_get_double(settings, "delay_ppc_x");
	tf->delayPixelsPerCountY = (float)obs_data_get_double(settings, "delay_ppc_y");
	tf->delayResponseAlpha = (float)obs_data_get_double(settings, "delay_response_alpha");
	tf->delayCompensationStrength = (float)obs_data_get_double(settings, "delay_compensation_strength");
	tf->delaySoftStartRate = (float)obs_data_get_double(settings, "delay_soft_start_rate");

	// ---- 限幅参数自愈 ----
	// AiMod 的 P/I/D 三项都经 atan2 压缩: out = atan2(v, 10000) * (10000 - limit)。
	// limit == 0 时整个 `if (limit != 0.0)` 分支被跳过 → 压缩失效,
	// 原始 P/D 动辄上千像素直接进卡尔曼, 表现为准星剧烈乱晃。
	// 独立版(YoloAim config/default.json + dist/config/user.json)三项均为 9900。
	// 旧版本插件曾把这三项随其他字段一起删除过, 导致已有配置里存的是 0。
	// 此处检测「限幅为 0 但用户确实在用 AiMod(kp 非 0)」的组合并回填 9900。
	if (tf->externalKpX != 0.0f || tf->externalKpY != 0.0f) {
		bool needFix = false;
		if (tf->externalKpLimit == 0.0f) { tf->externalKpLimit = 9900.0f; needFix = true; }
		if (tf->externalKiLimit == 0.0f) { tf->externalKiLimit = 9900.0f; needFix = true; }
		if (tf->externalKdLimit == 0.0f) { tf->externalKdLimit = 9900.0f; needFix = true; }
		if (needFix) {
			obs_log(LOG_WARNING,
				"[AiMod] 限幅参数为 0(旧配置残留), 已自动回填 9900 —— "
				"否则 atan2 压缩失效会导致输出量级失控/准星乱晃。"
				"当前: kpL=%.1f kiL=%.1f kdL=%.1f",
				tf->externalKpLimit, tf->externalKiLimit, tf->externalKdLimit);
			// 回写 settings, 避免每次启动都触发一次
			obs_data_set_double(settings, "external_kp_limit", tf->externalKpLimit);
			obs_data_set_double(settings, "external_ki_limit", tf->externalKiLimit);
			obs_data_set_double(settings, "external_kd_limit", tf->externalKdLimit);
		}
	}

		// 自适应PID控制器参数（全局）
		tf->adaptivePidKp = (float)obs_data_get_double(settings, "adaptive_pid_kp");
		tf->adaptivePidKi = (float)obs_data_get_double(settings, "adaptive_pid_ki");
		tf->adaptivePidKd = (float)obs_data_get_double(settings, "adaptive_pid_kd");
		tf->adaptivePidDeadZone = (float)obs_data_get_double(settings, "adaptive_pid_dead_zone");
		tf->adaptivePidIntegralLimit = (float)obs_data_get_double(settings, "adaptive_pid_integral_limit");
		tf->adaptivePidIntegralDeadzone = (float)obs_data_get_double(settings, "adaptive_pid_integral_deadzone");
		tf->adaptivePidIntegralGainThreshold = (float)obs_data_get_double(settings, "adaptive_pid_integral_gain_threshold");
		tf->adaptivePidIntegralGainRate = (float)obs_data_get_double(settings, "adaptive_pid_integral_gain_rate");
		tf->adaptivePidOutputLimit = (float)obs_data_get_double(settings, "adaptive_pid_output_limit");
		// 目标评分权重 / 速度前馈 / 速度增益调度 / 人形轨迹
		tf->targetScoreWeightDist = (float)obs_data_get_double(settings, "target_score_weight_dist");
		tf->targetScoreWeightConf = (float)obs_data_get_double(settings, "target_score_weight_conf");
		tf->targetScoreWeightClass = (float)obs_data_get_double(settings, "target_score_weight_class");
		tf->velocityFeedforward = (float)obs_data_get_double(settings, "velocity_feedforward");
		tf->adaptiveSpeedScheduleEnabled = obs_data_get_bool(settings, "adaptive_speed_schedule_enabled");
		tf->adaptiveSpeedLoSpeed = (float)obs_data_get_double(settings, "adaptive_speed_lo_speed");
		tf->adaptiveSpeedHiSpeed = (float)obs_data_get_double(settings, "adaptive_speed_hi_speed");
		tf->adaptiveSpeedScaleLoKp = (float)obs_data_get_double(settings, "adaptive_speed_scale_lo_kp");
		tf->adaptiveSpeedScaleLoKd = (float)obs_data_get_double(settings, "adaptive_speed_scale_lo_kd");
		tf->adaptiveSpeedScaleHiKp = (float)obs_data_get_double(settings, "adaptive_speed_scale_hi_kp");
		tf->adaptiveSpeedScaleHiKd = (float)obs_data_get_double(settings, "adaptive_speed_scale_hi_kd");
		tf->enableHumanTrajectory = obs_data_get_bool(settings, "enable_human_trajectory");
		tf->trajectoryModelPath = obs_data_get_string(settings, "trajectory_model_path");
		tf->trajectoryPoints = (int)obs_data_get_int(settings, "trajectory_points");

		bool hasEnabledConfig = false;
	for (int i = 0; i < 5; i++) {
		if (tf->mouseConfigs[i].enabled) {
			hasEnabledConfig = true;
			break;
		}
	}

	if (!tf->mouseController && hasEnabledConfig) {
		tf->mouseController = MouseControllerFactory::createController(ControllerType::WindowsAPI, "", 0);
		setupPidDataCallback(tf.get());
		obs_log(LOG_INFO, "Created mouse controller for multi-config mode");
	}

	tf->configName = obs_data_get_string(settings, "config_name");
	tf->configList = obs_data_get_string(settings, "config_list");
	tf->iouThreshold = (float)obs_data_get_double(settings, "iou_threshold");
	tf->maxLostFrames = (int)obs_data_get_int(settings, "max_lost_frames");
	
	// 多指标融合追踪权重
	tf->trackingWeightIou = (float)obs_data_get_double(settings, "tracking_weight_iou");
	tf->trackingWeightCenter = (float)obs_data_get_double(settings, "tracking_weight_center");
	tf->trackingWeightAspect = (float)obs_data_get_double(settings, "tracking_weight_aspect");
	tf->trackingWeightArea = (float)obs_data_get_double(settings, "tracking_weight_area");
	
	// 重识别参数
	tf->maxReidentifyFrames = (int)obs_data_get_int(settings, "max_reidentify_frames");
	tf->reidentifyCenterThreshold = (float)obs_data_get_double(settings, "reidentify_center_threshold");
	tf->detectionSmoothingEnabled = obs_data_get_bool(settings, "detection_smoothing_enabled");
	tf->detectionSmoothingAlpha = (float)obs_data_get_double(settings, "detection_smoothing_alpha");

	// 准星检测参数读取
	{
		CrosshairDetectorConfig& chCfg = tf->crosshairConfig;
		bool wasPickingColor = chCfg.pickingColor;  // 保留运行时吸管取色状态
		chCfg.enabled = obs_data_get_bool(settings, "crosshair_enabled");
		chCfg.hMin = (int)obs_data_get_int(settings, "crosshair_h_min");
		chCfg.hMax = (int)obs_data_get_int(settings, "crosshair_h_max");
		chCfg.sMin = (int)obs_data_get_int(settings, "crosshair_s_min");
		chCfg.sMax = (int)obs_data_get_int(settings, "crosshair_s_max");
		chCfg.vMin = (int)obs_data_get_int(settings, "crosshair_v_min");
		chCfg.vMax = (int)obs_data_get_int(settings, "crosshair_v_max");
		chCfg.hTolerance = (int)obs_data_get_int(settings, "crosshair_h_tolerance");
		chCfg.sTolerance = (int)obs_data_get_int(settings, "crosshair_s_tolerance");
		chCfg.vTolerance = (int)obs_data_get_int(settings, "crosshair_v_tolerance");
		chCfg.morphKernelSize = (int)obs_data_get_int(settings, "crosshair_morph_kernel");
		chCfg.erodeIterations = (int)obs_data_get_int(settings, "crosshair_erode_iter");
		chCfg.dilateIterations = (int)obs_data_get_int(settings, "crosshair_dilate_iter");
		chCfg.gridRows = (int)obs_data_get_int(settings, "crosshair_grid_rows");
		chCfg.gridCols = (int)obs_data_get_int(settings, "crosshair_grid_cols");
		chCfg.quantileThreshold = (float)obs_data_get_double(settings, "crosshair_quantile_threshold");
		std::string newTemplatePath = obs_data_get_string(settings, "crosshair_template_path");
		chCfg.templateImagePath = newTemplatePath;
		chCfg.matchThreshold = (float)obs_data_get_double(settings, "crosshair_match_threshold");
		chCfg.minArea = (int)obs_data_get_int(settings, "crosshair_min_area");
		chCfg.maxArea = (int)obs_data_get_int(settings, "crosshair_max_area");
		chCfg.shapeFilterEnabled = obs_data_get_bool(settings, "crosshair_shape_filter_enabled");
		chCfg.shapeType = (int)obs_data_get_int(settings, "crosshair_shape_type");
		chCfg.minFillRatio = (float)obs_data_get_double(settings, "crosshair_min_fill_ratio");
		chCfg.maxFillRatio = (float)obs_data_get_double(settings, "crosshair_max_fill_ratio");
		chCfg.minAspectRatio = (float)obs_data_get_double(settings, "crosshair_min_aspect_ratio");
		chCfg.maxAspectRatio = (float)obs_data_get_double(settings, "crosshair_max_aspect_ratio");
		chCfg.detectEveryNFrames = (int)obs_data_get_int(settings, "crosshair_detect_interval");
		chCfg.searchRadius = (int)obs_data_get_int(settings, "crosshair_search_radius");
		chCfg.colorIsolationView = obs_data_get_bool(settings, "crosshair_color_isolation");
		chCfg.showDebugMask = obs_data_get_bool(settings, "crosshair_debug_mask");

		// 如果模板路径改变，加载新模板
		tf->crosshairDetector.updateConfig(chCfg);
		if (!newTemplatePath.empty()) {
			tf->crosshairDetector.loadTemplate(newTemplatePath);
		}

		// 吸管取色处理
		if (chCfg.pickingColor || wasPickingColor) {
			chCfg.pickingColor = false;
			// 重新更新config，确保pickingColor为false
			tf->crosshairDetector.updateConfig(chCfg);
			// 取色将在video_tick中执行（需要当前帧数据）
			tf->crosshairNeedsPick = true;
		}
	}

#endif

	// UDP 直收通道设置 (变更时启停接收线程)
	tf->udpEnabled = obs_data_get_bool(settings, "udp_enabled");
	tf->udpPort = (int)obs_data_get_int(settings, "udp_port");
	startUdpReceiver(tf.get());

	tf->ndiEnabled = obs_data_get_bool(settings, "ndi_enabled");
	tf->ndiSourceName = obs_data_get_string(settings, "ndi_source_name");
	startNdiReceiver(tf.get());

	tf->isDisabled = false;
}

static bool delayCalibrationButton(obs_properties_t *props, obs_property_t *property, void *data)
{
	UNUSED_PARAMETER(props);
	UNUSED_PARAMETER(property);
	auto *ptr = static_cast<std::shared_ptr<yolo_detector_filter> *>(data);
	if (!ptr || !*ptr) {
		return true;
	}
	std::shared_ptr<yolo_detector_filter> tf = *ptr;
	if (!tf->mouseController) {
		obs_log(LOG_WARNING, "[YOLO Filter] Delay calibration: controller not ready");
		return true;
	}
	tf->delayCalibToggleRequested.store(true, std::memory_order_release);
	obs_log(LOG_INFO, "[YOLO Filter] Delay calibration %s requested",
		tf->delayCalibActive.load(std::memory_order_acquire) ? "stop" : "start");
	return true;
}

static bool autoCenterRegion(obs_properties_t *props, obs_property_t *property, void *data)
{
	UNUSED_PARAMETER(props);
	UNUSED_PARAMETER(property);
	auto *ptr = static_cast<std::shared_ptr<yolo_detector_filter> *>(data);
	if (!ptr || !*ptr) {
		return true;
	}
	std::shared_ptr<yolo_detector_filter> tf = *ptr;
	if (!tf->source) {
		return true;
	}

	int sw = 0;
	int sh = 0;
#ifdef _WIN32
	sw = GetSystemMetrics(SM_CXSCREEN);
	sh = GetSystemMetrics(SM_CYSCREEN);
#endif
	if (sw <= 0 || sh <= 0) {
		sw = (int)obs_source_get_base_width(tf->source);
		sh = (int)obs_source_get_base_height(tf->source);
	}
	if (sw <= 0 || sh <= 0) {
		return true;
	}

	obs_data_t *settings = obs_source_get_settings(tf->source);
	if (!settings) {
		return true;
	}
	int rw = (int)obs_data_get_int(settings, "region_width");
	int rh = (int)obs_data_get_int(settings, "region_height");
	if (rw <= 0) {
		rw = tf->regionWidth;
	}
	if (rh <= 0) {
		rh = tf->regionHeight;
	}
	int x = (sw - rw) / 2;
	int y = (sh - rh) / 2;
	if (x < 0) {
		x = 0;
	}
	if (y < 0) {
		y = 0;
	}
	if (x > sw - rw) {
		x = (sw > rw) ? (sw - rw) : 0;
	}
	if (y > sh - rh) {
		y = (sh > rh) ? (sh - rh) : 0;
	}
	obs_data_set_int(settings, "region_x", x);
	obs_data_set_int(settings, "region_y", y);
	obs_source_update(tf->source, settings);
	obs_data_release(settings);

	tf->regionX = x;
	tf->regionY = y;
	obs_log(LOG_INFO, "[YOLO Detector] Auto center region: screen %dx%d region %dx%d -> x=%d y=%d", sw, sh, rw, rh, x, y);
	return true;
}

static bool toggleInference(obs_properties_t *props, obs_property_t *property, void *data)
{
	auto *ptr = static_cast<std::shared_ptr<yolo_detector_filter> *>(data);
	if (!ptr) {
		return true;
	}

	std::shared_ptr<yolo_detector_filter> tf = *ptr;
	if (!tf) {
		return true;
	}

	tf->isInferencing = !tf->isInferencing;
	obs_log(LOG_INFO, "[YOLO Detector] Inference %s, isInferencing=%d", 
		tf->isInferencing ? "enabled" : "disabled",
		(int)tf->isInferencing);

	obs_property_t *statusText = obs_properties_get(props, "inference_status");
	if (statusText) {
		obs_property_set_description(statusText, tf->isInferencing ? obs_module_text("InferenceRunning") : obs_module_text("InferenceStopped"));
	}

	return true;
}

static bool refreshStats(obs_properties_t *props, obs_property_t *property, void *data)
{
	auto *ptr = static_cast<std::shared_ptr<yolo_detector_filter> *>(data);
	if (!ptr) {
		return true;
	}

	std::shared_ptr<yolo_detector_filter> tf = *ptr;
	if (!tf) {
		return true;
	}

	// 更新平均推理时间
	obs_property_t *inferenceTimeText = obs_properties_get(props, "avg_inference_time");
	if (inferenceTimeText) {
		char timeStr[128];
		snprintf(timeStr, sizeof(timeStr), "%s: %.2f ms", obs_module_text("AvgInferenceTime"), tf->avgInferenceTimeMs);
		obs_property_set_description(inferenceTimeText, timeStr);
	}

	// 更新检测到的物体数量
	obs_property_t *detectedObjectsText = obs_properties_get(props, "detected_objects");
	if (detectedObjectsText) {
		size_t count = 0;
		{
			std::lock_guard<std::mutex> lock(tf->detectionsMutex);
			count = tf->detections.size();
		}
		char countStr[128];
		snprintf(countStr, sizeof(countStr), "%s: %zu", obs_module_text("DetectedObjects"), count);
		obs_property_set_description(detectedObjectsText, countStr);
	}

	return true;
}

static bool testMAKCUConnection(obs_properties_t *props, obs_property_t *property, void *data)
{
    auto *ptr = static_cast<std::shared_ptr<yolo_detector_filter> *>(data);
    if (!ptr) {
        return true;
    }

    std::shared_ptr<yolo_detector_filter> tf = *ptr;
    if (!tf) {
        return true;
    }

    const int cfg = tf->currentConfigIndex;
    const std::string port = tf->mouseConfigs[cfg].makcuPort;
    const int baudRate = tf->mouseConfigs[cfg].makcuBaudRate;

    if (port.empty()) {
showMessageBox("未设置串口号。\n\n"
            "请在「MAKCU 串口」里选择或填写端口号(如 COM3)。\n"
            "可以点「测试连接」旁的下拉箭头查看系统检测到的设备。", "MAKCU 连接测试", MB_OK | MB_ICONWARNING);
        return true;
    }

    // 若正式控制器已经占用了这个串口, 复用它的连接做测试, 避免抢占导致两边都异常。
    MAKCUMouseController::MoveTestResult res;
    bool reused = false;
    if (tf->mouseController) {
        // 基类未暴露 isConnected, 先 dynamic_cast 到 MAKCU 再查
        auto *mak = dynamic_cast<MAKCUMouseController*>(tf->mouseController.get());
        if (mak && mak->getControllerType() == ControllerType::MAKCU && mak->isConnected()) {
            res = mak->runMoveTest();
            reused = true;
        }
    }

    if (!reused) {
        // 未占用: 新建一个临时控制器(析构时自动断开)
        MAKCUMouseController tempController(port, baudRate);
        res = tempController.runMoveTest();
    }

    // ---- 组装结果 ----
    std::string msg;
    if (!res.connected) {
        // 失败时给出可操作的排查方向
        std::string avail;
        auto ports = MAKCUMouseController::listAvailablePorts();
        for (size_t i = 0; i < ports.size(); ++i) {
            if (i) avail += ", ";
            avail += ports[i];
        }
        msg = "无法连接到 " + res.port + "\n\n";
        msg += "端口被占用? 关闭其他占用串口的软件后重试。\n";
        msg += "波特率不匹配? 试试 115200 / 4000000。\n";
        if (avail.empty()) {
            msg += "\n系统未检测到任何 MAKCU 设备, 请检查 USB 连接与供电。";
        } else {
            msg += "\n系统检测到的设备: " + avail;
        }
showMessageBox(msg, "MAKCU 连接测试", MB_OK | MB_ICONERROR);
        return true;
    }

    // 已连接
    const int rate = res.okFrames * 100 / (res.sentFrames > 0 ? res.sentFrames : 1);
    msg = "已连接到 " + res.port + "  @  " + std::to_string(res.baudRate) + " bps\n";
    if (!res.version.empty()) {
        msg += "固件版本: " + res.version + "\n";
    }
    if (res.vid || res.pid) {
        char idb[64];
        snprintf(idb, sizeof(idb), "VID:PID = %04X:%04X  %s\n",
                 res.vid, res.pid, res.description.c_str());
        msg += idb;
    }
    msg += "\n移动测试: " + std::to_string(res.okFrames) + "/" +
           std::to_string(res.sentFrames) + " 帧成功 (" + std::to_string(rate) + "%)\n";
    if (reused) {
        msg += "(复用当前活动的连接)\n";
    }
    msg += "\n如果光标没动, 说明指令已发出但硬件未执行 ——\n"
           "检查 MAKCU 是否上电、接线是否松动、固件是否支持 4Mbps 高速模式。";

    const UINT icon = (res.versionOk && rate >= 90) ? MB_ICONINFORMATION : MB_ICONWARNING;
    showMessageBox(msg, "MAKCU 连接测试", MB_OK | icon);
    return true;
}

static bool saveConfigCallback(obs_properties_t *props, obs_property_t *property, void *data)
{
    auto *ptr = static_cast<std::shared_ptr<yolo_detector_filter> *>(data);
    if (!ptr) {
        return true;
    }

    std::shared_ptr<yolo_detector_filter> tf = *ptr;
    if (!tf) {
        return true;
    }

    obs_data_t *settings = obs_source_get_settings(tf->source);
    if (!settings) {
        return true;
    }

    char szFile[MAX_PATH] = {0};
    
    OPENFILENAMEA ofn = {};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = NULL;
    ofn.lpstrFile = szFile;
    ofn.nMaxFile = MAX_PATH;
    ofn.lpstrFilter = "JSON Files (*.json)\0*.json\0All Files (*.*)\0*.*\0";
    ofn.nFilterIndex = 1;
    ofn.lpstrDefExt = "json";
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST;
    
    if (!GetSaveFileNameA(&ofn)) {
        obs_data_release(settings);
        return true;
    }
    
    std::string filePath = szFile;
    FILE* f = fopen(filePath.c_str(), "w");
    if (!f) {
        obs_data_release(settings);
showMessageBox("无法打开文件进行写入！", "错误", MB_OK | MB_ICONERROR);
        return true;
    }
    
    fprintf(f, "{\n");
    fprintf(f, "  \"configs\": [\n");
    
    for (int i = 0; i < 5; i++) {
        char propName[64];
        
        fprintf(f, "    {\n");
        
        snprintf(propName, sizeof(propName), "enable_config_%d", i);
        fprintf(f, "      \"enabled\": %s,\n", obs_data_get_bool(settings, propName) ? "true" : "false");
        
        snprintf(propName, sizeof(propName), "hotkey_%d", i);
        fprintf(f, "      \"hotkey\": %d,\n", (int)obs_data_get_int(settings, propName));
        
        snprintf(propName, sizeof(propName), "controller_type_%d", i);
        fprintf(f, "      \"controllerType\": %d,\n", (int)obs_data_get_int(settings, propName));

        snprintf(propName, sizeof(propName), "logi_driver_type_%d", i);
        fprintf(f, "      \"logiDriverType\": %d,\n", (int)obs_data_get_int(settings, propName));

        snprintf(propName, sizeof(propName), "makcu_port_%d", i);
        fprintf(f, "      \"makcuPort\": \"%s\",\n", obs_data_get_string(settings, propName));
        
        snprintf(propName, sizeof(propName), "makcu_baud_rate_%d", i);
        fprintf(f, "      \"makcuBaudRate\": %d,\n", (int)obs_data_get_int(settings, propName));
        
        snprintf(propName, sizeof(propName), "aim_smoothing_x_%d", i);
        fprintf(f, "      \"aimSmoothingX\": %.4f,\n", obs_data_get_double(settings, propName));
        
        snprintf(propName, sizeof(propName), "aim_smoothing_y_%d", i);
        fprintf(f, "      \"aimSmoothingY\": %.4f,\n", obs_data_get_double(settings, propName));
        
        snprintf(propName, sizeof(propName), "max_pixel_move_%d", i);
        fprintf(f, "      \"maxPixelMove\": %.4f,\n", obs_data_get_double(settings, propName));
        
        snprintf(propName, sizeof(propName), "dead_zone_pixels_%d", i);
        fprintf(f, "      \"deadZonePixels\": %.4f,\n", obs_data_get_double(settings, propName));
        
        snprintf(propName, sizeof(propName), "target_y_offset_%d", i);
        fprintf(f, "      \"targetYOffset\": %.4f,\n", obs_data_get_double(settings, propName));
        
        snprintf(propName, sizeof(propName), "screen_offset_x_%d", i);
        fprintf(f, "      \"screenOffsetX\": %d,\n", (int)obs_data_get_int(settings, propName));
        
        snprintf(propName, sizeof(propName), "screen_offset_y_%d", i);
        fprintf(f, "      \"screenOffsetY\": %d,\n", (int)obs_data_get_int(settings, propName));
        
        snprintf(propName, sizeof(propName), "screen_width_%d", i);
        fprintf(f, "      \"screenWidth\": %d,\n", (int)obs_data_get_int(settings, propName));
        
        snprintf(propName, sizeof(propName), "screen_height_%d", i);
        fprintf(f, "      \"screenHeight\": %d,\n", (int)obs_data_get_int(settings, propName));
        
        snprintf(propName, sizeof(propName), "enable_y_axis_unlock_%d", i);
        fprintf(f, "      \"enableYAxisUnlock\": %s,\n", obs_data_get_bool(settings, propName) ? "true" : "false");
        
        snprintf(propName, sizeof(propName), "y_axis_unlock_delay_%d", i);
        fprintf(f, "      \"yAxisUnlockDelay\": %d,\n", (int)obs_data_get_int(settings, propName));
        
        snprintf(propName, sizeof(propName), "auto_trigger_group_%d", i);
        fprintf(f, "      \"enableAutoTrigger\": %s,\n", obs_data_get_bool(settings, propName) ? "true" : "false");
        
        snprintf(propName, sizeof(propName), "trigger_radius_%d", i);
        fprintf(f, "      \"triggerRadius\": %d,\n", (int)obs_data_get_int(settings, propName));
        
        snprintf(propName, sizeof(propName), "trigger_cooldown_%d", i);
        fprintf(f, "      \"triggerCooldown\": %d,\n", (int)obs_data_get_int(settings, propName));
        
        snprintf(propName, sizeof(propName), "trigger_fire_delay_%d", i);
        fprintf(f, "      \"triggerFireDelay\": %d,\n", (int)obs_data_get_int(settings, propName));
        
        snprintf(propName, sizeof(propName), "trigger_fire_duration_%d", i);
        fprintf(f, "      \"triggerFireDuration\": %d,\n", (int)obs_data_get_int(settings, propName));
        
        snprintf(propName, sizeof(propName), "trigger_interval_%d", i);
        fprintf(f, "      \"triggerInterval\": %d,\n", (int)obs_data_get_int(settings, propName));
        
        snprintf(propName, sizeof(propName), "trigger_delay_random_min_%d", i);
        fprintf(f, "      \"triggerDelayRandomMin\": %d,\n", (int)obs_data_get_int(settings, propName));
        
        snprintf(propName, sizeof(propName), "trigger_delay_random_max_%d", i);
        fprintf(f, "      \"triggerDelayRandomMax\": %d,\n", (int)obs_data_get_int(settings, propName));
        
        snprintf(propName, sizeof(propName), "trigger_duration_random_min_%d", i);
        fprintf(f, "      \"triggerDurationRandomMin\": %d,\n", (int)obs_data_get_int(settings, propName));
        
        snprintf(propName, sizeof(propName), "trigger_duration_random_max_%d", i);
        fprintf(f, "      \"triggerDurationRandomMax\": %d,\n", (int)obs_data_get_int(settings, propName));
        
        snprintf(propName, sizeof(propName), "trigger_move_compensation_%d", i);
        fprintf(f, "      \"triggerMoveCompensation\": %d\n", (int)obs_data_get_int(settings, propName));
        
        fprintf(f, "    }%s\n", (i < 4) ? "," : "");
    }
    
    fprintf(f, "  ]\n");
    fprintf(f, "}\n");
    fclose(f);
    obs_data_release(settings);
    
showMessageBox("配置已保存到:\n" + filePath, "成功", MB_OK | MB_ICONINFORMATION);

    return true;
}

static bool loadConfigCallback(obs_properties_t *props, obs_property_t *property, void *data)
{
    auto *ptr = static_cast<std::shared_ptr<yolo_detector_filter> *>(data);
    if (!ptr) {
        return true;
    }

    std::shared_ptr<yolo_detector_filter> tf = *ptr;
    if (!tf) {
        return true;
    }

    char szFile[MAX_PATH] = {0};
    
    OPENFILENAMEA ofn = {};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = NULL;
    ofn.lpstrFile = szFile;
    ofn.nMaxFile = MAX_PATH;
    ofn.lpstrFilter = "JSON Files (*.json)\0*.json\0All Files (*.*)\0*.*\0";
    ofn.nFilterIndex = 1;
    ofn.lpstrDefExt = "json";
    ofn.Flags = OFN_PATHMUSTEXIST | OFN_FILEMUSTEXIST;
    
    if (!GetOpenFileNameA(&ofn)) {
        return true;
    }
    
    std::string filePath = szFile;
    FILE* f = fopen(filePath.c_str(), "r");
    if (!f) {
showMessageBox("无法打开文件！", "错误", MB_OK | MB_ICONERROR);
        return true;
    }
    
    fseek(f, 0, SEEK_END);
    long fileSize = ftell(f);
    fseek(f, 0, SEEK_SET);
    
    std::string content(fileSize, '\0');
    fread(&content[0], 1, fileSize, f);
    fclose(f);
    
    obs_data_t *settings = obs_source_get_settings(tf->source);
    if (!settings) {
        return true;
    }
    
    auto findValueInConfig = [&content](int configIndex, const char* key, std::string& outValue) -> bool {
        char configStartKey[32];
        snprintf(configStartKey, sizeof(configStartKey), "\"configs\": [");
        size_t configsPos = content.find(configStartKey);
        if (configsPos == std::string::npos) return false;
        
        size_t searchStart = configsPos + strlen(configStartKey);
        for (int c = 0; c <= configIndex; c++) {
            char braceKey[8];
            snprintf(braceKey, sizeof(braceKey), "{");
            size_t bracePos = content.find(braceKey, searchStart);
            if (bracePos == std::string::npos) return false;
            
            if (c == configIndex) {
                size_t braceEnd = content.find("}", bracePos);
                if (braceEnd == std::string::npos) return false;
                
                std::string configBlock = content.substr(bracePos, braceEnd - bracePos);
                char searchKey[64];
                snprintf(searchKey, sizeof(searchKey), "\"%s\":", key);
                size_t keyPos = configBlock.find(searchKey);
                if (keyPos == std::string::npos) return false;
                
                size_t valueStart = keyPos + strlen(searchKey);
                while (valueStart < configBlock.size() && (configBlock[valueStart] == ' ' || configBlock[valueStart] == '\n' || configBlock[valueStart] == '\r')) {
                    valueStart++;
                }
                
                if (valueStart >= configBlock.size()) return false;
                
                if (configBlock[valueStart] == '"') {
                    valueStart++;
                    size_t valueEnd = configBlock.find('"', valueStart);
                    if (valueEnd == std::string::npos) return false;
                    outValue = configBlock.substr(valueStart, valueEnd - valueStart);
                } else {
                    size_t valueEnd = valueStart;
                    while (valueEnd < configBlock.size() && configBlock[valueEnd] != ',' && configBlock[valueEnd] != '\n' && configBlock[valueEnd] != '\r' && configBlock[valueEnd] != '}') {
                        valueEnd++;
                    }
                    outValue = configBlock.substr(valueStart, valueEnd - valueStart);
                    while (!outValue.empty() && (outValue.back() == ' ' || outValue.back() == '\n' || outValue.back() == '\r')) {
                        outValue.pop_back();
                    }
                }
                return true;
            }
            searchStart = content.find("}", bracePos);
            if (searchStart == std::string::npos) return false;
            searchStart++;
        }
        return false;
    };

    for (int i = 0; i < 5; i++) {
        char propName[64];
        std::string val;
        
        snprintf(propName, sizeof(propName), "enable_config_%d", i);
        if (findValueInConfig(i, "enabled", val)) {
            obs_data_set_bool(settings, propName, val.find("true") != std::string::npos);
        }
        
        snprintf(propName, sizeof(propName), "hotkey_%d", i);
        if (findValueInConfig(i, "hotkey", val)) {
            obs_data_set_int(settings, propName, atoi(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "controller_type_%d", i);
        if (findValueInConfig(i, "controllerType", val)) {
            obs_data_set_int(settings, propName, atoi(val.c_str()));
        }

        snprintf(propName, sizeof(propName), "logi_driver_type_%d", i);
        if (findValueInConfig(i, "logiDriverType", val)) {
            obs_data_set_int(settings, propName, atoi(val.c_str()));
        }

        snprintf(propName, sizeof(propName), "makcu_port_%d", i);
        if (findValueInConfig(i, "makcuPort", val)) {
            obs_data_set_string(settings, propName, val.c_str());
        }
        
        snprintf(propName, sizeof(propName), "makcu_baud_rate_%d", i);
        if (findValueInConfig(i, "makcuBaudRate", val)) {
            obs_data_set_int(settings, propName, atoi(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "aim_smoothing_x_%d", i);
        if (findValueInConfig(i, "aimSmoothingX", val)) {
            obs_data_set_double(settings, propName, atof(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "aim_smoothing_y_%d", i);
        if (findValueInConfig(i, "aimSmoothingY", val)) {
            obs_data_set_double(settings, propName, atof(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "max_pixel_move_%d", i);
        if (findValueInConfig(i, "maxPixelMove", val)) {
            obs_data_set_double(settings, propName, atof(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "dead_zone_pixels_%d", i);
        if (findValueInConfig(i, "deadZonePixels", val)) {
            obs_data_set_double(settings, propName, atof(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "target_y_offset_%d", i);
        if (findValueInConfig(i, "targetYOffset", val)) {
            obs_data_set_double(settings, propName, atof(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "screen_offset_x_%d", i);
        if (findValueInConfig(i, "screenOffsetX", val)) {
            obs_data_set_int(settings, propName, atoi(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "screen_offset_y_%d", i);
        if (findValueInConfig(i, "screenOffsetY", val)) {
            obs_data_set_int(settings, propName, atoi(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "screen_width_%d", i);
        if (findValueInConfig(i, "screenWidth", val)) {
            obs_data_set_int(settings, propName, atoi(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "screen_height_%d", i);
        if (findValueInConfig(i, "screenHeight", val)) {
            obs_data_set_int(settings, propName, atoi(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "enable_y_axis_unlock_%d", i);
        if (findValueInConfig(i, "enableYAxisUnlock", val)) {
            obs_data_set_bool(settings, propName, val.find("true") != std::string::npos);
        }
        
        snprintf(propName, sizeof(propName), "y_axis_unlock_delay_%d", i);
        if (findValueInConfig(i, "yAxisUnlockDelay", val)) {
            obs_data_set_int(settings, propName, atoi(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "auto_trigger_group_%d", i);
        if (findValueInConfig(i, "enableAutoTrigger", val)) {
            obs_data_set_bool(settings, propName, val.find("true") != std::string::npos);
        }
        
        snprintf(propName, sizeof(propName), "trigger_radius_%d", i);
        if (findValueInConfig(i, "triggerRadius", val)) {
            obs_data_set_int(settings, propName, atoi(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "trigger_cooldown_%d", i);
        if (findValueInConfig(i, "triggerCooldown", val)) {
            obs_data_set_int(settings, propName, atoi(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "trigger_fire_delay_%d", i);
        if (findValueInConfig(i, "triggerFireDelay", val)) {
            obs_data_set_int(settings, propName, atoi(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "trigger_fire_duration_%d", i);
        if (findValueInConfig(i, "triggerFireDuration", val)) {
            obs_data_set_int(settings, propName, atoi(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "trigger_interval_%d", i);
        if (findValueInConfig(i, "triggerInterval", val)) {
            obs_data_set_int(settings, propName, atoi(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "trigger_delay_random_min_%d", i);
        if (findValueInConfig(i, "triggerDelayRandomMin", val)) {
            obs_data_set_int(settings, propName, atoi(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "trigger_delay_random_max_%d", i);
        if (findValueInConfig(i, "triggerDelayRandomMax", val)) {
            obs_data_set_int(settings, propName, atoi(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "trigger_duration_random_min_%d", i);
        if (findValueInConfig(i, "triggerDurationRandomMin", val)) {
            obs_data_set_int(settings, propName, atoi(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "trigger_duration_random_max_%d", i);
        if (findValueInConfig(i, "triggerDurationRandomMax", val)) {
            obs_data_set_int(settings, propName, atoi(val.c_str()));
        }
        
        snprintf(propName, sizeof(propName), "trigger_move_compensation_%d", i);
        if (findValueInConfig(i, "triggerMoveCompensation", val)) {
            obs_data_set_int(settings, propName, atoi(val.c_str()));
        }
    }
    
    obs_data_release(settings);
showMessageBox("配置已从:\n" + filePath + "\n加载", "成功", MB_OK | MB_ICONINFORMATION);

    return true;
}



#ifdef _WIN32
static yolo_detector_filter *g_floatingWindowFilter = nullptr;

static LRESULT CALLBACK FloatingWindowProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam)
{
	yolo_detector_filter *filter = g_floatingWindowFilter;

	switch (msg) {
	case WM_CREATE: {
		CREATESTRUCT *cs = (CREATESTRUCT *)lParam;
		SetWindowLongPtr(hwnd, GWLP_USERDATA, (LONG_PTR)cs->lpCreateParams);
		break;
	}
	case WM_PAINT: {
		PAINTSTRUCT ps;
		HDC hdc = BeginPaint(hwnd, &ps);
		if (filter) {
			std::lock_guard<std::mutex> lock(filter->floatingWindowMutex);
			if (!filter->floatingWindowFrame.empty()) {
				// 实现双缓冲
				HDC memDC = CreateCompatibleDC(hdc);
				HBITMAP memBitmap = CreateCompatibleBitmap(hdc, filter->floatingWindowFrame.cols, filter->floatingWindowFrame.rows);
				HBITMAP oldBitmap = (HBITMAP)SelectObject(memDC, memBitmap);
				
				// 在内存DC中绘制
				BITMAPINFO bmi = {};
				bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
				bmi.bmiHeader.biWidth = filter->floatingWindowFrame.cols;
				bmi.bmiHeader.biHeight = -filter->floatingWindowFrame.rows;
				bmi.bmiHeader.biPlanes = 1;
				bmi.bmiHeader.biBitCount = 32;
				bmi.bmiHeader.biCompression = BI_RGB;
				SetDIBitsToDevice(memDC, 0, 0, filter->floatingWindowFrame.cols, filter->floatingWindowFrame.rows,
					0, 0, 0, filter->floatingWindowFrame.rows, filter->floatingWindowFrame.data, &bmi, DIB_RGB_COLORS);
				
				// 一次性复制到窗口DC
				BitBlt(hdc, 0, 0, filter->floatingWindowFrame.cols, filter->floatingWindowFrame.rows,
					memDC, 0, 0, SRCCOPY);
				
				// 清理资源
				SelectObject(memDC, oldBitmap);
				DeleteObject(memBitmap);
				DeleteDC(memDC);
			}
		}
		EndPaint(hwnd, &ps);
		break;
	}
	case WM_LBUTTONDOWN: {
		if (filter) {
			filter->floatingWindowDragging = true;
			POINT pt;
			GetCursorPos(&pt);
			RECT rect;
			GetWindowRect(hwnd, &rect);
			filter->floatingWindowDragOffset.x = pt.x - rect.left;
			filter->floatingWindowDragOffset.y = pt.y - rect.top;
			SetCapture(hwnd);
		}
		break;
	}
	case WM_LBUTTONUP: {
		if (filter) {
			filter->floatingWindowDragging = false;
			ReleaseCapture();
		}
		break;
	}
	case WM_MOUSEMOVE: {
		if (filter && filter->floatingWindowDragging) {
			POINT pt;
			GetCursorPos(&pt);
			SetWindowPos(hwnd, NULL, pt.x - filter->floatingWindowDragOffset.x, pt.y - filter->floatingWindowDragOffset.y,
				0, 0, SWP_NOSIZE | SWP_NOZORDER);
		}
		break;
	}
	case WM_CLOSE: {
			if (filter) {
				filter->showFloatingWindow = false;
				destroyFloatingWindow(filter);
				// 保存悬浮窗关闭状态
				obs_data_t *settings = obs_source_get_settings(filter->source);
				if (settings) {
					obs_data_set_bool(settings, "show_floating_window", false);
					obs_data_release(settings);
				}
			}
			break;
		}
	case WM_DESTROY:
		PostQuitMessage(0);
		break;
	default:
		return DefWindowProc(hwnd, msg, wParam, lParam);
	}
	return 0;
}

static void createFloatingWindow(yolo_detector_filter *filter)
{
	if (filter->floatingWindowHandle) {
		return;
	}

	g_floatingWindowFilter = filter;

	WNDCLASS wc = {};
	wc.lpfnWndProc = FloatingWindowProc;
	wc.hInstance = GetModuleHandle(NULL);
	wc.lpszClassName = L"YOLODetectorFloatingWindow";
	wc.hCursor = LoadCursor(NULL, IDC_ARROW);
	wc.hbrBackground = (HBRUSH)GetStockObject(BLACK_BRUSH);

	RegisterClass(&wc);

	int x = GetSystemMetrics(SM_CXSCREEN) / 2 - filter->floatingWindowWidth / 2;
	int y = GetSystemMetrics(SM_CYSCREEN) / 2 - filter->floatingWindowHeight / 2;

	filter->floatingWindowHandle = CreateWindowEx(
		WS_EX_TOPMOST | WS_EX_TOOLWINDOW,
		L"YOLODetectorFloatingWindow",
		L"YOLO Detector",
		WS_POPUP | WS_VISIBLE | WS_CLIPSIBLINGS | WS_CLIPCHILDREN,
		x, y,
		filter->floatingWindowWidth, filter->floatingWindowHeight,
		NULL, NULL, GetModuleHandle(NULL), filter
	);

	filter->floatingWindowX = x;
	filter->floatingWindowY = y;
	filter->floatingWindowDragging = false;

	obs_log(LOG_INFO, "[YOLO Detector] Floating window created");
}

static void destroyFloatingWindow(yolo_detector_filter *filter)
{
	if (filter->floatingWindowHandle) {
		DestroyWindow(filter->floatingWindowHandle);
		filter->floatingWindowHandle = nullptr;
		g_floatingWindowFilter = nullptr;
		obs_log(LOG_INFO, "[YOLO Detector] Floating window destroyed");
	}
}

static void updateFloatingWindowFrame(yolo_detector_filter *filter, const cv::Mat &frame)
{
	std::lock_guard<std::mutex> lock(filter->floatingWindowMutex);
	frame.copyTo(filter->floatingWindowFrame);

#ifdef _WIN32
	int frameWidth = filter->floatingWindowFrame.cols;
	int frameHeight = filter->floatingWindowFrame.rows;

	// 检测框和trackId已在主渲染中绘制，这里不再重复绘制

	// 在底部绘制统计信息面板（透明背景）
	{
		int frameWidth = filter->floatingWindowFrame.cols;
		int frameHeight = filter->floatingWindowFrame.rows;
		int panelHeight = 50;
		int panelY = frameHeight - panelHeight;
		
		// 绘制统计信息（无背景，透明显示）
		int textY = panelY + 15;
		int lineHeight = 15;
		double fontScale = 0.4;
		int thickness = 1;
		cv::Scalar textColor(255, 255, 255);
		cv::Scalar shadowColor(0, 0, 0);
		
		// 第一行：FPS和推理时间 (UDP 直收模式下显示实际解码帧率)
		char buf[256];
		double displayFps = filter->currentFps;
		if (filter->udpEnabled && filter->udpReceiver && filter->udpReceiver->isRunning())
			displayFps = filter->udpReceiver->fps();
		// 检测年龄(采集→消费)是目标位置真实滞后量，Smith 自动τ/延迟补偿的依据
		snprintf(buf, sizeof(buf), "FPS: %.1f | InfFPS: %.1f | Infer: %.1fms | Age: %lldms | Dets: %zu",
			displayFps, filter->inferenceFps, filter->avgInferenceTimeMs,
			(long long)filter->lastDetectionAgeMs, filter->detections.size());
		// 绘制阴影提高可读性
		cv::putText(filter->floatingWindowFrame, buf, 
			cv::Point(11, textY + 1), cv::FONT_HERSHEY_SIMPLEX, fontScale, shadowColor, thickness + 1);
		cv::putText(filter->floatingWindowFrame, buf, 
			cv::Point(10, textY), cv::FONT_HERSHEY_SIMPLEX, fontScale, textColor, thickness);
		
		// 第二行：帧统计
		textY += lineHeight;
		snprintf(buf, sizeof(buf), "Submitted: %llu | Inferred: %llu | Consumed: %llu",
			(unsigned long long)filter->framesSubmitted.load(),
			(unsigned long long)filter->framesInferred.load(),
			(unsigned long long)filter->framesConsumed.load());
		cv::putText(filter->floatingWindowFrame, buf, 
			cv::Point(11, textY + 1), cv::FONT_HERSHEY_SIMPLEX, fontScale, shadowColor, thickness + 1);
		cv::putText(filter->floatingWindowFrame, buf, 
			cv::Point(10, textY), cv::FONT_HERSHEY_SIMPLEX, fontScale, textColor, thickness);
		
		// 第三行：丢帧统计（如果有）
		int dropped = filter->framesDropped.load();
		if (dropped > 0) {
			textY += lineHeight;
			snprintf(buf, sizeof(buf), "Dropped: %d", dropped);
			cv::putText(filter->floatingWindowFrame, buf, 
				cv::Point(11, textY + 1), cv::FONT_HERSHEY_SIMPLEX, fontScale, shadowColor, thickness + 1);
			cv::putText(filter->floatingWindowFrame, buf, 
				cv::Point(10, textY), cv::FONT_HERSHEY_SIMPLEX, fontScale, cv::Scalar(0, 100, 255), thickness);
		}
	}

#endif
}

// UDP 直收模式: 把最新 detections 叠加到浮窗帧上 (浮窗画面来自 UDP, 不进 OBS 场景)。
// 在 video_tick (OBS 线程) 调用; 与接收线程 updateFloatingWindowFrame 同享 mutex。
#ifdef _WIN32
void drawDetectionsOnFloatingFrame(yolo_detector_filter *filter)
{
	std::vector<Detection> detectionsCopy;
	{
		std::lock_guard<std::mutex> lock(filter->detectionsMutex);
		if (filter->detections.empty()) {
			return;
		}
		detectionsCopy = filter->detections;
	}

	std::lock_guard<std::mutex> lock(filter->floatingWindowMutex);
	if (filter->floatingWindowFrame.empty()) {
		return;
	}

	const int frameWidth = filter->floatingWindowFrame.cols;
	const int frameHeight = filter->floatingWindowFrame.rows;
	int lineWidth = filter->bboxLineWidth > 0 ? std::max(1, filter->bboxLineWidth) : 2;
	float r = ((filter->bboxColor >> 16) & 0xFF) / 255.0f;
	float g = ((filter->bboxColor >> 8) & 0xFF) / 255.0f;
	float b = (filter->bboxColor & 0xFF) / 255.0f;
	cv::Scalar bboxColor(b * 255, g * 255, r * 255, 255);

	for (const auto &det : detectionsCopy) {
		int x = static_cast<int>(det.x * frameWidth);
		int y = static_cast<int>(det.y * frameHeight);
		int w = static_cast<int>(det.width * frameWidth);
		int h = static_cast<int>(det.height * frameHeight);
		cv::rectangle(filter->floatingWindowFrame, cv::Point(x, y),
			      cv::Point(x + w, y + h), bboxColor, lineWidth);
		if (filter->showTrackIdInFloatingWindow) {
			std::string idText = "ID:" + std::to_string(det.trackId);
			cv::putText(filter->floatingWindowFrame, idText, cv::Point(x + 4, y + 18),
				    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 1);
		}
		if (filter->showLabel || filter->showConfidence) {
			char labelText[64];
			snprintf(labelText, sizeof(labelText), "%d: %.2f",
				 det.classId, det.confidence);
			cv::putText(filter->floatingWindowFrame, labelText, cv::Point(x + 4, y + 34),
				    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
		}
	}
}
#endif

// ============================================================
// PID 调试面板 - 增强版绘制函数
// 6 区域布局: 目标速度 | 误差 | P/I/D分项 | 总输出 | 积分+占比 | 控制模式
// ============================================================

// 绘制单条曲线（复用工具函数）
static void drawSingleCurve(cv::Mat &canvas,
                             int baseY, int topMargin, int bottomMargin,
                             int width,
                             const std::deque<yolo_detector_filter::PidDataPoint> &history,
                             std::function<float(const yolo_detector_filter::PidDataPoint&)> getValue,
                             float maxValue,
                             const cv::Scalar &color,
                             int thickness = 2)
{
    if (history.empty() || maxValue < 1e-6f) return;

    int usableHeight = bottomMargin - topMargin - 6;
    float scale = usableHeight / maxValue;

    std::vector<cv::Point> points;
    int x = 0;
    int step = std::max(1, width / static_cast<int>(history.size()));

    for (const auto &data : history) {
        float value = getValue(data);
        int y = baseY - static_cast<int>(value * scale);
        y = std::clamp(y, topMargin + 3, bottomMargin - 3);
        points.push_back(cv::Point(x, y));
        x += step;
        if (x >= width) break;
    }

    if (points.size() > 1) {
        cv::polylines(canvas, points, false, color, thickness);
    }
}

// 绘制区域标题
static void drawRegionLabel(cv::Mat &canvas, int regionIndex, int regionHeight, const char *text)
{
    int y = regionIndex * regionHeight + 14;
    cv::putText(canvas, text, cv::Point(5, y),
                cv::FONT_HERSHEY_SIMPLEX, 0.38, cv::Scalar(200, 200, 220), 1);
}

// 绘制区域分隔线（细线）
static void drawRegionSeparator(cv::Mat &canvas, int y, int width)
{
    cv::line(canvas, cv::Point(0, y), cv::Point(width, y), cv::Scalar(55, 55, 65), 1);
}

// 绘制零线（中线）
static void drawZeroLine(cv::Mat &canvas, int y, int width)
{
    cv::line(canvas, cv::Point(0, y), cv::Point(width, y), cv::Scalar(70, 70, 80), 1);
}

// ============================================================
// 核心: 积分仪表盘绘制（圆弧 + 颜色编码）
// ============================================================
static void drawIntegralGauge(cv::Mat &canvas, int cx, int cy, int radius,
                               float ratioX, float ratioY)
{
    // 取两轴中较大的积分占用率
    float ratio = std::max(ratioX, ratioY);

    // 背景圆环（暗灰）
    cv::ellipse(canvas, cv::Point(cx, cy), cv::Size(radius, radius),
                0, 180, 360, cv::Scalar(45, 45, 55), 4);

    // 根据比例选择颜色
    cv::Scalar gaugeColor;
    if (ratio > 0.85f) {
        // 危险区：红色闪烁效果用高亮红
        gaugeColor = cv::Scalar(20, 20, 240);   // BGR 红色
    } else if (ratio > 0.65f) {
        // 警告区：橙黄色
        gaugeColor = cv::Scalar(20, 180, 230);  // BGR 黄色
    } else {
        // 安全区：绿色
        gaugeColor = cv::Scalar(40, 210, 80);   // BGR 绿色
    }

    // 绘制进度弧线（从左到右的半圆，180°~0°）
    float angleEnd = 180.0f - ratio * 180.0f;
    if (ratio > 0.001f) {
        cv::ellipse(canvas, cv::Point(cx, cy), cv::Size(radius, radius),
                    0, angleEnd, 180, gaugeColor, 4);
    }

    // 中心百分比文字
    char buf[16];
    snprintf(buf, sizeof(buf), "%.0f%%", ratio * 100.0f);
    int fontBase = cv::getTextSize(buf, cv::FONT_HERSHEY_SIMPLEX, 0.42, 1, nullptr).height;

    // 文字阴影
    cv::putText(canvas, buf, cv::Point(cx + 1, cy + fontBase / 3 + 1),
                cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(15, 15, 15), 1);
    cv::putText(canvas, buf, cv::Point(cx, cy + fontBase / 3),
                cv::FONT_HERSHEY_SIMPLEX, 0.42, gaugeColor, 1);
}

// ============================================================
// 核心: P/I/D 占比条形图绘制
// ============================================================
static void drawPidBarChart(cv::Mat &canvas, int barX, int barY, int barWidth, int barHeight,
                            float pVal, float iVal, float dVal)
{
    float total = pVal + iVal + dVal;
    if (total < 0.01f) total = 1.0f;

    int pPx = static_cast<int>(barWidth * pVal / total);
    int iPxBg = pPx;
    int iPx = static_cast<int>(barWidth * iVal / total);
    int dPx = barWidth - pPx - iPx;

    // 背景
    cv::rectangle(canvas, cv::Rect(barX, barY, barWidth, barHeight),
                  cv::Scalar(38, 38, 48), -1);

    // P 段（红色）
    if (pPx > 0) {
        cv::rectangle(canvas, cv::Rect(barX, barY, pPx, barHeight),
                      cv::Scalar(90, 50, 55), -1);  // 暗红
    }
    // I 段（绿色）
    if (iPx > 0) {
        cv::rectangle(canvas, cv::Rect(barX + iPxBg, barY, iPx, barHeight),
                      cv::Scalar(45, 95, 55), -1);  // 暗绿
    }
    // D 段（蓝色）
    if (dPx > 0) {
        cv::rectangle(canvas, cv::Rect(barX + iPxBg + iPx, barY, dPx, barHeight),
                      cv::Scalar(50, 55, 95), -1);  // 暗蓝
    }

    // 边框
    cv::rectangle(canvas, cv::Rect(barX, barY, barWidth, barHeight),
                  cv::Scalar(100, 100, 110), 1);

    // 百分比标注
    char buf[64];
    int textY = barY + barHeight - 3;
    int pPct = static_cast<int>(pVal / total * 100.0f);
    int iPct = static_cast<int>(iVal / total * 100.0f);
    int dPct = static_cast<int>(dVal / total * 100.0f);

    // 在各段中心显示百分比（如果段足够宽）
    if (pPx > 22) {
        snprintf(buf, sizeof(buf), "P%d%%", pPct);
        cv::putText(canvas, buf, cv::Point(barX + pPx/2 - 12, textY),
                    cv::FONT_HERSHEY_SIMPLEX, 0.32, cv::Scalar(200, 120, 130), 1);
    }
    if (iPx > 22) {
        snprintf(buf, sizeof(buf), "I%d%%", iPct);
        cv::putText(canvas, buf, cv::Point(barX + iPxBg + iPx/2 - 12, textY),
                    cv::FONT_HERSHEY_SIMPLEX, 0.32, cv::Scalar(120, 220, 140), 1);
    }
    if (dPx > 22) {
        snprintf(buf, sizeof(buf), "D%d%%", dPct);
        cv::putText(canvas, buf, cv::Point(barX + iPxBg + iPx + dPx/2 - 12, textY),
                    cv::FONT_HERSHEY_SIMPLEX, 0.32, cv::Scalar(130, 140, 220), 1);
    }
}

// ============================================================
// 控制 mode → 字符串映射
// ============================================================
static const char* controlModeToString(int mode)
{
    switch (mode) {
        case 0: return "IDLE";
        case 1: return "TRACKING";
        case 2: return "LOCKED";
        case 3: return "I-SAT!";
        case 4: return "OSCILLATE";
        case 5: return "PREDICT";
        default: return "UNKNOWN";
    }
}

static cv::Scalar controlModeColor(int mode)
{
    switch (mode) {
        case 0: return cv::Scalar(120, 120, 130);      // IDLE: 灰色
        case 1: return cv::Scalar(255, 255, 255);       // TRACKING: 白色
        case 2: return cv::Scalar(60, 220, 110);        // LOCKED: 绿色
        case 3: return cv::Scalar(20, 20, 250);         // I-SAT: 红色
        case 4: return cv::Scalar(20, 200, 240);        // OSCILLATE: 黄色
        case 5: return cv::Scalar(200, 160, 255);       // PREDICT: 粉紫
        default: return cv::Scalar(150, 150, 150);
    }
}

// ============================================================
// 主绘制入口: drawPidDebugGraph (增强版 6 区域布局)
// ============================================================
static void drawPidDebugGraph(yolo_detector_filter *filter, cv::Mat &canvas)
{
    if (!filter || filter->pidHistory.empty()) {
        return;
    }

    std::lock_guard<std::mutex> lock(filter->pidHistoryMutex);

    int width = canvas.cols;
    int height = canvas.rows;
    const int NUM_REGIONS = 6;
    int regionH = height / NUM_REGIONS;

    // === 背景 ===
    canvas.setTo(cv::Scalar(25, 26, 33));

    // === 分隔线 ===
    for (int i = 1; i < NUM_REGIONS; ++i) {
        drawRegionSeparator(canvas, i * regionH, width);
    }

    // === 计算最大值用于自适应缩放 ===
    float maxVel = 500.0f;
    float maxErr = 100.0f;
    float maxComp = 50.0f;   // P/I/D 分项最大值
    float maxOut = 50.0f;
    float maxKp = 1.0f;

    for (const auto &data : filter->pidHistory) {
        maxVel = std::max(maxVel, std::max(std::abs(data.targetVelocityX), std::abs(data.targetVelocityY)));
        maxErr = std::max(maxErr, std::max(std::abs(data.errorX), std::abs(data.errorY)));
        maxOut = std::max(maxOut, std::max(std::abs(data.outputX), std::abs(data.outputY)));

        float pMag = std::max(std::abs(data.pTermX), std::abs(data.pTermY));
        float iMag = std::max(std::abs(data.iTermX), std::abs(data.iTermY));
        float dMag = std::max(std::abs(data.dTermX), std::abs(data.dTermY));
        maxComp = std::max(maxComp, std::max(pMag, std::max(iMag, dMag)));

        maxKp = std::max(maxKp, std::abs(data.currentKp));
    }

    // 保证非零下界
    maxVel = std::max(maxVel, 1.0f);
    maxErr = std::max(maxErr, 1.0f);
    maxComp = std::max(maxComp, 1.0f);
    maxOut = std::max(maxOut, 1.0f);
    maxKp = std::max(maxKp, 0.01f);

    // =====================================================================
    // 区域 0: 目标速度 Target Velocity X/Y
    // =====================================================================
    int r0Top = 0 * regionH;
    int r0Bot = 1 * regionH;
    int r0Mid = r0Top + regionH / 2;
    drawRegionLabel(canvas, 0, regionH, "Target Velocity");
    drawZeroLine(canvas, r0Mid, width);

    drawSingleCurve(canvas, r0Mid, r0Top, r0Bot, width, filter->pidHistory,
                    [](const yolo_detector_filter::PidDataPoint &d) { return d.targetVelocityX; },
                    maxVel, cv::Scalar(0, 0, 220), 2);  // X: 红

    drawSingleCurve(canvas, r0Mid, r0Top, r0Bot, width, filter->pidHistory,
                    [](const yolo_detector_filter::PidDataPoint &d) { return d.targetVelocityY; },
                    maxVel, cv::Scalar(0, 200, 0), 2);    // Y: 绿

    // =====================================================================
    // 区域 1: 误差 Error X/Y
    // =====================================================================
    int r1Top = 1 * regionH;
    int r1Bot = 2 * regionH;
    int r1Mid = r1Top + regionH / 2;
    drawRegionLabel(canvas, 1, regionH, "Error X/Y");
    drawZeroLine(canvas, r1Mid, width);

    drawSingleCurve(canvas, r1Mid, r1Top, r1Bot, width, filter->pidHistory,
                    [](const yolo_detector_filter::PidDataPoint &d) { return d.errorX; },
                    maxErr, cv::Scalar(0, 0, 220), 2);

    drawSingleCurve(canvas, r1Mid, r1Top, r1Bot, width, filter->pidHistory,
                    [](const yolo_detector_filter::PidDataPoint &d) { return d.errorY; },
                    maxErr, cv::Scalar(0, 200, 0), 2);

    // =====================================================================
    // 区域 2: P/I/D 分项输出（堆叠曲线图）★核心新增★
    // =====================================================================
    int r2Top = 2 * regionH;
    int r2Bot = 3 * regionH;
    int r2Mid = r2Top + regionH / 2;
    drawRegionLabel(canvas, 2, regionH, "PID Components (P=Red I=Green D=Blue)");
    drawZeroLine(canvas, r2Mid, width);

    // P项曲线（红色系）
    drawSingleCurve(canvas, r2Mid, r2Top, r2Bot, width, filter->pidHistory,
                    [](const yolo_detector_filter::PidDataPoint &d) { return d.pTermX; },
                    maxComp, cv::Scalar(100, 50, 55), 2);
    drawSingleCurve(canvas, r2Mid, r2Top, r2Bot, width, filter->pidHistory,
                    [](const yolo_detector_filter::PidDataPoint &d) { return d.pTermY; },
                    maxComp, cv::Scalar(140, 75, 80), 2);

    // I项曲线（绿色系）
    drawSingleCurve(canvas, r2Mid, r2Top, r2Bot, width, filter->pidHistory,
                    [](const yolo_detector_filter::PidDataPoint &d) { return d.iTermX; },
                    maxComp, cv::Scalar(50, 120, 55), 2);
    drawSingleCurve(canvas, r2Mid, r2Top, r2Bot, width, filter->pidHistory,
                    [](const yolo_detector_filter::PidDataPoint &d) { return d.iTermY; },
                    maxComp, cv::Scalar(70, 155, 75), 2);

    // D项曲线（蓝色系）
    drawSingleCurve(canvas, r2Mid, r2Top, r2Bot, width, filter->pidHistory,
                    [](const yolo_detector_filter::PidDataPoint &d) { return d.dTermX; },
                    maxComp, cv::Scalar(55, 60, 130), 2);
    drawSingleCurve(canvas, r2Mid, r2Top, r2Bot, width, filter->pidHistory,
                    [](const yolo_detector_filter::PidDataPoint &d) { return d.dTermY; },
                    maxComp, cv::Scalar(75, 80, 160), 2);

    // 图例
    cv::putText(canvas, "P", cv::Point(width - 18, r2Top + 13),
                cv::FONT_HERSHEY_SIMPLEX, 0.34, cv::Scalar(170, 90, 95), 1);
    cv::putText(canvas, "I", cv::Point(width - 36, r2Top + 13),
                cv::FONT_HERSHEY_SIMPLEX, 0.34, cv::Scalar(90, 190, 105), 1);
    cv::putText(canvas, "D", cv::Point(width - 54, r2Top + 13),
                cv::FONT_HERSHEY_SIMPLEX, 0.34, cv::Scalar(95, 100, 200), 1);

    // =====================================================================
    // 区域 3: 总输出 Output X/Y
    // =====================================================================
    int r3Top = 3 * regionH;
    int r3Bot = 4 * regionH;
    int r3Mid = r3Top + regionH / 2;
    drawRegionLabel(canvas, 3, regionH, "Total Output X/Y");
    drawZeroLine(canvas, r3Mid, width);

    drawSingleCurve(canvas, r3Mid, r3Top, r3Bot, width, filter->pidHistory,
                    [](const yolo_detector_filter::PidDataPoint &d) { return d.outputX; },
                    maxOut, cv::Scalar(0, 0, 220), 2);

    drawSingleCurve(canvas, r3Mid, r3Top, r3Bot, width, filter->pidHistory,
                    [](const yolo_detector_filter::PidDataPoint &d) { return d.outputY; },
                    maxOut, cv::Scalar(0, 200, 0), 2);

    // =====================================================================
    // 区域 4: 积分仪表盘 + P/I/D 占比条 ★核心新增★
    // =====================================================================
    int r4Top = 4 * regionH;
    drawRegionLabel(canvas, 4, regionH, "Integral Gauge & PID Ratio");

    if (!filter->pidHistory.empty()) {
        const auto &latest = filter->pidHistory.back();

        // --- 左侧: 积分仪表盘 ---
        int gaugeCX = 48;
        int gaugeCY = r4Top + regionH / 2;
        int gaugeR = std::min(regionH / 2 - 8, 28);
        drawIntegralGauge(canvas, gaugeCX, gaugeCY, gaugeR,
                          latest.integralRatioX, latest.integralRatioY);

        // 仪表盘下方标签
        char iBuf[24];
        snprintf(iBuf, sizeof(iBuf), "I-X:%.0f%% I-Y:%.0f%%",
                 latest.integralRatioX * 100.0f, latest.integralRatioY * 100.0f);
        cv::putText(canvas, iBuf, cv::Point(8, r4Top + regionH - 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.30, cv::Scalar(160, 165, 175), 1);

        // --- 右侧: P/I/D 占比条 ---
        int barX = 115;
        int barY = r4Top + regionH / 2 - 9;
        int barW = width - barX - 8;
        int barH = 18;

        float pAbs = std::abs(latest.pTermX) + std::abs(latest.pTermY);
        float iAbs = std::abs(latest.iTermX) + std::abs(latest.iTermY);
        float dAbs = std::abs(latest.dTermX) + std::abs(latest.dTermY);

        drawPidBarChart(canvas, barX, barY, barW, barH, pAbs, iAbs, dAbs);

        // 占比条下方文字
        char ratioBuf[48];
        snprintf(ratioBuf, sizeof(ratioBuf), "P:%.1f I:%.1f D:%.1f",
                 latest.pTermX + latest.pTermY,
                 latest.iTermX + latest.iTermY,
                 latest.dTermX + latest.dTermY);
        cv::putText(canvas, ratioBuf, cv::Point(barX, r4Top + regionH - 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.30, cv::Scalar(145, 150, 160), 1);
    }

    // =====================================================================
    // 区域 5: 控制模式 + 实时状态栏 ★核心新增★
    // =====================================================================
    int r5Top = 5 * regionH;
    int r5Bot = height;
    drawRegionLabel(canvas, 5, regionH, "Control Mode & Status");

    if (!filter->pidHistory.empty()) {
        const auto &latest = filter->pidHistory.back();

        // --- 第一行: 控制模式指示器 ---
        int modeY = r5Top + 22;
        const char *modeStr = controlModeToString(latest.controlMode);
        cv::Scalar modeCol = controlModeColor(latest.controlMode);

        // 模式名称（带背景框突出显示）
        int tw = cv::getTextSize(modeStr, cv::FONT_HERSHEY_SIMPLEX, 0.44, 1, nullptr).width;
        cv::rectangle(canvas, cv::Rect(5, modeY - 14, tw + 10, 18),
                      cv::Scalar(35, 36, 43), -1);
        cv::rectangle(canvas, cv::Rect(5, modeY - 14, tw + 10, 18),
                      modeCol, 1);
        cv::putText(canvas, modeStr, cv::Point(10, modeY),
                    cv::FONT_HERSHEY_SIMPLEX, 0.44, modeCol, 1);

        // 射击状态指示器
        int firingX = tw + 20;
        if (latest.isFiring) {
            cv::putText(canvas, "[FIRE]", cv::Point(firingX, modeY),
                        cv::FONT_HERSHEY_SIMPLEX, 0.40, cv::Scalar(20, 20, 240), 1);
        } else {
            cv::putText(canvas, "[IDLE]", cv::Point(firingX, modeY),
                        cv::FONT_HERSHEY_SIMPLEX, 0.40, cv::Scalar(100, 100, 110), 1);
        }

        // 算法类型
        const char *algoNames[] = {"AdvPID", "StdPID", "Chris"};
        // algorithmType 存储在 PidDataPoint 中但此处未直接使用，显示默认值
        cv::putText(canvas, algoNames[0],
                    cv::Point(firingX + 52, modeY),
                    cv::FONT_HERSHEY_SIMPLEX, 0.36, cv::Scalar(140, 140, 160), 1);

        // --- 第二行: 关键数值状态栏 ---
        int statY = r5Top + 43;
        char statBuf[160];
        snprintf(statBuf, sizeof(statBuf),
                 "eX:%.1f eY:%.1f | outX:%.1f outY:%.1f | Kp:%.3f Ki:%.4f Kd:%.4f",
                 latest.errorX, latest.errorY,
                 latest.outputX, latest.outputY,
                 latest.currentKp, latest.currentKi, latest.currentKd);
        cv::putText(canvas, statBuf, cv::Point(5, statY),
                    cv::FONT_HERSHEY_SIMPLEX, 0.33, cv::Scalar(185, 190, 200), 1);

        // --- 第三行: 积分数值详情 ---
        int detailY = r5Top + 62;
        char detailBuf[140];
        snprintf(detailBuf, sizeof(detailBuf),
                 "iAbsX:%.1f iAbsY:%.1f | iRatioX:%.0f%% iRatioY:%.0f%%",
                 latest.integralAbsX, latest.integralAbsY,
                 latest.integralRatioX * 100.0f, latest.integralRatioY * 100.0f);
        cv::putText(canvas, detailBuf, cv::Point(5, detailY),
                    cv::FONT_HERSHEY_SIMPLEX, 0.31, cv::Scalar(135, 140, 155), 1);
    }
}

static void renderFloatingWindow(yolo_detector_filter *filter)
{
	if (!filter->floatingWindowHandle || filter->floatingWindowFrame.empty()) {
		return;
	}
	InvalidateRect(filter->floatingWindowHandle, NULL, FALSE);
}

static void setupPidDataCallback(yolo_detector_filter *filter)
{
	if (!filter || !filter->mouseController) {
		return;
	}
	
	filter->mouseController->setPidDataCallback([filter](const PidDebugData &data) {
		std::lock_guard<std::mutex> lock(filter->pidHistoryMutex);

		yolo_detector_filter::PidDataPoint point;
		point.errorX = data.errorX;
		point.errorY = data.errorY;
		point.outputX = data.outputX;
		point.outputY = data.outputY;
		point.targetX = data.targetX;
		point.targetY = data.targetY;
		point.targetVelocityX = data.targetVelocityX;
		point.targetVelocityY = data.targetVelocityY;
		point.currentKp = data.currentKp;
		point.currentKi = data.currentKi;
		point.currentKd = data.currentKd;

		// 新增字段
		point.pTermX = data.pTermX;
		point.pTermY = data.pTermY;
		point.iTermX = data.iTermX;
		point.iTermY = data.iTermY;
		point.dTermX = data.dTermX;
		point.dTermY = data.dTermY;
		point.integralAbsX = data.integralAbsX;
		point.integralAbsY = data.integralAbsY;
		point.integralRatioX = data.integralRatioX;
		point.integralRatioY = data.integralRatioY;
		point.controlMode = data.controlMode;
		point.isFiring = data.isFiring;

		point.timestamp = std::chrono::steady_clock::now();
		
		filter->pidHistory.push_back(point);
		
		while (filter->pidHistory.size() > filter->PID_HISTORY_SIZE) {
			filter->pidHistory.pop_front();
		}
	});
}

static yolo_detector_filter *g_pidDebugWindowFilter = nullptr;

static LRESULT CALLBACK PidDebugWindowProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam)
{
	yolo_detector_filter *filter = g_pidDebugWindowFilter;

	switch (msg) {
	case WM_PAINT: {
		PAINTSTRUCT ps;
		HDC hdc = BeginPaint(hwnd, &ps);
		
		if (filter) {
			std::lock_guard<std::mutex> lock(filter->pidDebugWindowMutex);
			if (!filter->pidDebugWindowFrame.empty()) {
				BITMAPINFO bmi = {};
				bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
				bmi.bmiHeader.biWidth = filter->pidDebugWindowFrame.cols;
				bmi.bmiHeader.biHeight = -filter->pidDebugWindowFrame.rows;
				bmi.bmiHeader.biPlanes = 1;
				bmi.bmiHeader.biBitCount = 24;
				bmi.bmiHeader.biCompression = BI_RGB;
				SetDIBitsToDevice(hdc, 0, 0, filter->pidDebugWindowFrame.cols, filter->pidDebugWindowFrame.rows,
					0, 0, 0, filter->pidDebugWindowFrame.rows, filter->pidDebugWindowFrame.data, &bmi, DIB_RGB_COLORS);
			}
		}
		
		EndPaint(hwnd, &ps);
		break;
	}
	case WM_LBUTTONDOWN: {
		if (filter) {
			filter->pidDebugWindowDragging = true;
			POINT pt;
			GetCursorPos(&pt);
			filter->pidDebugWindowDragOffset.x = pt.x - filter->pidDebugWindowX;
			filter->pidDebugWindowDragOffset.y = pt.y - filter->pidDebugWindowY;
			SetCapture(hwnd);
		}
		break;
	}
	case WM_LBUTTONUP: {
		if (filter) {
			filter->pidDebugWindowDragging = false;
			ReleaseCapture();
		}
		break;
	}
	case WM_MOUSEMOVE: {
		if (filter && filter->pidDebugWindowDragging) {
			POINT pt;
			GetCursorPos(&pt);
			SetWindowPos(hwnd, NULL, pt.x - filter->pidDebugWindowDragOffset.x, pt.y - filter->pidDebugWindowDragOffset.y,
				0, 0, SWP_NOSIZE | SWP_NOZORDER);
			filter->pidDebugWindowX = pt.x - filter->pidDebugWindowDragOffset.x;
			filter->pidDebugWindowY = pt.y - filter->pidDebugWindowDragOffset.y;
		}
		break;
	}
	case WM_CLOSE: {
		if (filter) {
			filter->showPidDebugWindow = false;
			destroyPidDebugWindow(filter);
			obs_data_t *settings = obs_source_get_settings(filter->source);
			if (settings) {
				obs_data_set_bool(settings, "show_pid_debug_window", false);
				obs_data_release(settings);
			}
		}
		break;
	}
	case WM_DESTROY:
		PostQuitMessage(0);
		break;
	default:
		return DefWindowProc(hwnd, msg, wParam, lParam);
	}
	return 0;
}

static void createPidDebugWindow(yolo_detector_filter *filter)
{
	if (filter->pidDebugWindowHandle) {
		return;
	}

	g_pidDebugWindowFilter = filter;

	WNDCLASS wc = {};
	wc.lpfnWndProc = PidDebugWindowProc;
	wc.hInstance = GetModuleHandle(NULL);
	wc.lpszClassName = L"YOLODetectorPidDebugWindow";
	wc.hCursor = LoadCursor(NULL, IDC_ARROW);
	wc.hbrBackground = (HBRUSH)GetStockObject(BLACK_BRUSH);

	RegisterClass(&wc);

	int x = filter->pidDebugWindowX;
	int y = filter->pidDebugWindowY;
	if (x == 0 && y == 0) {
		x = GetSystemMetrics(SM_CXSCREEN) / 2 - filter->pidDebugWindowWidth / 2;
		y = GetSystemMetrics(SM_CYSCREEN) / 2 - filter->pidDebugWindowHeight / 2 + 100;
	}

	filter->pidDebugWindowHandle = CreateWindowEx(
		WS_EX_TOPMOST | WS_EX_TOOLWINDOW,
		L"YOLODetectorPidDebugWindow",
		L"PID Debug",
		WS_POPUP | WS_VISIBLE | WS_CLIPSIBLINGS | WS_CLIPCHILDREN,
		x, y,
		filter->pidDebugWindowWidth, filter->pidDebugWindowHeight,
		NULL, NULL, GetModuleHandle(NULL), filter
	);

	filter->pidDebugWindowX = x;
	filter->pidDebugWindowY = y;
	filter->pidDebugWindowDragging = false;

	obs_log(LOG_INFO, "[YOLO Detector] PID debug window created");
}

static void destroyPidDebugWindow(yolo_detector_filter *filter)
{
	if (filter->pidDebugWindowHandle) {
		DestroyWindow(filter->pidDebugWindowHandle);
		filter->pidDebugWindowHandle = nullptr;
		g_pidDebugWindowFilter = nullptr;
		obs_log(LOG_INFO, "[YOLO Detector] PID debug window destroyed");
	}
}

static void updatePidDebugWindow(yolo_detector_filter *filter)
{
	if (!filter->pidDebugWindowHandle) {
		return;
	}

	{
		std::lock_guard<std::mutex> lock(filter->pidDebugWindowMutex);
		filter->pidDebugWindowFrame.create(filter->pidDebugWindowHeight, filter->pidDebugWindowWidth, CV_8UC3);
		drawPidDebugGraph(filter, filter->pidDebugWindowFrame);
	}

	InvalidateRect(filter->pidDebugWindowHandle, NULL, FALSE);
}
#endif

// 线程池工作函数
void threadPoolWorker(yolo_detector_filter *filter)
{
	while (filter->threadPoolRunning) {
		std::function<void()> task;
		{
			std::unique_lock<std::mutex> lock(filter->taskQueueMutex);
			filter->taskCondition.wait(lock, [filter] { return !filter->threadPoolRunning || !filter->taskQueue.empty(); });
			if (!filter->threadPoolRunning && filter->taskQueue.empty()) {
				return;
			}
			task = std::move(filter->taskQueue.front());
			filter->taskQueue.pop();
		}
		task();
	}
}

// 提交任务到线程池
template<typename F>
void submitTask(yolo_detector_filter *filter, F &&task)
{
	std::unique_lock<std::mutex> lock(filter->taskQueueMutex);
	filter->taskQueue.push(std::function<void()>(std::forward<F>(task)));
	lock.unlock();
	filter->taskCondition.notify_one();
}

// 从内存池中获取图像缓冲区
cv::Mat getImageBuffer(yolo_detector_filter *filter, int rows, int cols, int type)
{
	std::lock_guard<std::mutex> lock(filter->bufferPoolMutex);
	
	yolo_detector_filter::ImageBufferKey key{rows, cols, type};
	auto it = filter->imageBufferPool.find(key);
	
	if (it != filter->imageBufferPool.end() && !it->second.empty()) {
		cv::Mat buffer = std::move(it->second.back());
		it->second.pop_back();
		return buffer;
	}
	
	// 如果没有合适的缓冲区，创建一个新的
	return cv::Mat(rows, cols, type);
}

// 释放图像缓冲区到内存池
void releaseImageBuffer(yolo_detector_filter *filter, cv::Mat &&buffer)
{
	if (buffer.empty()) {
		return;
	}
	
	std::lock_guard<std::mutex> lock(filter->bufferPoolMutex);
	
	yolo_detector_filter::ImageBufferKey key{buffer.rows, buffer.cols, buffer.type()};
	auto it = filter->imageBufferPool.find(key);
	
	if (it != filter->imageBufferPool.end()) {
		if (it->second.size() < filter->MAX_BUFFER_POOL_SIZE) {
			it->second.push_back(std::move(buffer));
		}
	} else {
		std::vector<cv::Mat> buffers;
		buffers.reserve(5);
		buffers.push_back(std::move(buffer));
		filter->imageBufferPool[key] = std::move(buffers);
	}
}

// 从内存池中获取检测结果缓冲区
std::vector<Detection> getDetectionBuffer(yolo_detector_filter *filter)
{
	std::lock_guard<std::mutex> lock(filter->bufferPoolMutex);
	
	if (!filter->detectionBufferPool.empty()) {
		std::vector<Detection> buffer = std::move(filter->detectionBufferPool.back());
		filter->detectionBufferPool.pop_back();
		buffer.clear(); // 清空缓冲区内容
		return buffer;
	}
	
	// 如果没有可用的缓冲区，创建一个新的
	return std::vector<Detection>();
}

// 释放检测结果缓冲区到内存池
void releaseDetectionBuffer(yolo_detector_filter *filter, std::vector<Detection> &&buffer)
{
	std::lock_guard<std::mutex> lock(filter->bufferPoolMutex);
	
	// 确保内存池不超过最大大小
	if (filter->detectionBufferPool.size() < filter->MAX_BUFFER_POOL_SIZE) {
		// 清空缓冲区内容，保留容量
		buffer.clear();
		filter->detectionBufferPool.push_back(std::move(buffer));
	}
}

// ============================================================================
// 四缓冲无锁帧提交 (公共): OBS 画面捕获 (video_render) 与 UDP 解码回调共用。
// Fill-then-publish: 锁内写帧, 再置 state=1 并 notify 推理线程。
// ============================================================================
bool publishFrameToInference(yolo_detector_filter *filter, const cv::Mat &frame,
			     int width, int height,
			     int frameCropX, int frameCropY,
			     int frameCropWidth, int frameCropHeight,
			     std::chrono::steady_clock::time_point captureTime)
{
	if (captureTime.time_since_epoch().count() == 0) {
		captureTime = std::chrono::steady_clock::now();
	}
	int currentWrite = filter->inputWriteIdx.load(std::memory_order_relaxed);
	bool submitted = false;

	// Prefer free slots; if none, overwrite oldest pending (state=1).
	int freeIdx = -1;
	int pendingIdx = -1;
	for (int i = 0; i < filter->BUFFER_COUNT; i++) {
		int checkIdx = (currentWrite + i) % filter->BUFFER_COUNT;
		uint8_t st = filter->bufferState[checkIdx].load(std::memory_order_acquire);
		if (st == 0 && freeIdx < 0) freeIdx = checkIdx;
		else if (st == 1 && pendingIdx < 0) pendingIdx = checkIdx;
	}
	int targetIdx = (freeIdx >= 0) ? freeIdx : pendingIdx;
	if (targetIdx >= 0) {
		if (freeIdx < 0) {
			// If overwriting pending, count as drop of old frame
			uint8_t exp = 1;
			if (!filter->bufferState[targetIdx].compare_exchange_strong(
				exp, 0, std::memory_order_acq_rel)) {
				targetIdx = -1; // lost race, skip this frame
			} else {
				filter->framesDropped.fetch_add(1, std::memory_order_relaxed);
			}
		} else {
			uint8_t exp = 0;
			if (!filter->bufferState[targetIdx].compare_exchange_strong(
				exp, 0, std::memory_order_acq_rel)) {
				// race: someone else grabbed it; leave for next frame
				targetIdx = -1;
			}
		}
	}
	if (targetIdx >= 0) {
		{
			std::lock_guard<std::mutex> lock(filter->inputFramesMutex);
			if (filter->inputFrames[targetIdx].rows != height ||
			    filter->inputFrames[targetIdx].cols != width) {
				filter->inputFrames[targetIdx] = cv::Mat(height, width, CV_8UC4);
			}
			frame.copyTo(filter->inputFrames[targetIdx]);
			filter->inputFrameWidths[targetIdx] = width;
			filter->inputFrameHeights[targetIdx] = height;
			filter->inputCropX[targetIdx] = frameCropX;
			filter->inputCropY[targetIdx] = frameCropY;
			filter->inputCropWidth[targetIdx] = frameCropWidth;
			filter->inputCropHeight[targetIdx] = frameCropHeight;
			// 采集时刻（steady ms）：推理结果消费时算检测年龄用
			filter->inputGrabbedMs[targetIdx] = std::chrono::duration_cast<std::chrono::milliseconds>(
				captureTime.time_since_epoch()).count();
			filter->inputCaptureTime[targetIdx] = captureTime;
		}
		// Publish only after data is fully written
		filter->bufferState[targetIdx].store(1, std::memory_order_release);
		filter->inputWriteIdx.store((targetIdx + 1) % filter->BUFFER_COUNT, std::memory_order_release);
		filter->framesSubmitted.fetch_add(1, std::memory_order_relaxed);
		filter->frameReadyCv.notify_one();
		submitted = true;
	}

	if (!submitted) {
		filter->framesDropped.fetch_add(1, std::memory_order_relaxed);
	}
	return submitted;
}

// ============================================================================
// UDP 直收通道启停 (滤镜设置变化时调用)。
// 解码回调运行在接收线程: 整帧 BGRA 直接进推理四缓冲, 顺带更新浮窗基础帧。
// ============================================================================
void startUdpReceiver(yolo_detector_filter *filter)
{
	bool want = filter->udpEnabled;
	bool running = filter->udpReceiver && filter->udpReceiver->isRunning();

	if (want && !running) {
		filter->udpReceiver = std::make_unique<UdpReceiver>();
		bool ok = filter->udpReceiver->start(filter->udpPort, [filter](const cv::Mat &bgra) {
			if (!filter->udpEnabled) {
				return; // 已停用, 丢弃残留帧
			}
			int w = bgra.cols;
			int h = bgra.rows;
			filter->udpFrameWidth = w;
			filter->udpFrameHeight = h;
#ifdef _WIN32
			if (filter->showFloatingWindow) {
				// 浮窗基础帧 (检测框由 video_tick 叠加绘制)
				updateFloatingWindowFrame(filter, bgra);
				// UDP 模式 video_render 提前 return, 需在此主动触发浮窗重绘
				renderFloatingWindow(filter);
			}
#endif
			// UDP 帧无 region 裁切概念: 全帧交给推理
			publishFrameToInference(filter, bgra, w, h, 0, 0, w, h);
		});
		if (!ok) {
			filter->udpReceiver.reset();
		}
	} else if (!want && running) {
		filter->udpReceiver->stop();
		filter->udpReceiver.reset();
	}
}

// ============================================================================
// NDI 直收通道启停 (滤镜设置变化时调用)。
// 与 UDP 完全同构: 接收线程把 BGRA 整帧推进推理四缓冲, 并更新浮窗基础帧。
// ============================================================================
void startNdiReceiver(yolo_detector_filter *filter)
{
	// UDP 优先: 两者同时开启时只跑 UDP, 避免两路画面抢同一个推理队列
	bool want = filter->ndiEnabled && !filter->udpEnabled;
	bool running = filter->ndiReceiver && filter->ndiReceiver->isRunning();

	if (want && !running) {
		// 源名变了要重连
		if (filter->ndiReceiver) {
			filter->ndiReceiver->stop();
			filter->ndiReceiver.reset();
		}
		filter->ndiReceiver = std::make_unique<NdiReceiver>();
		bool ok = filter->ndiReceiver->start(
			filter->ndiSourceName, [filter](const cv::Mat &bgra) {
				if (!filter->ndiEnabled || filter->udpEnabled) {
					return; // 已停用/被 UDP 接管, 丢弃残留帧
				}
				int w = bgra.cols;
				int h = bgra.rows;
				filter->ndiFrameWidth = w;
				filter->ndiFrameHeight = h;
#ifdef _WIN32
				if (filter->showFloatingWindow) {
					updateFloatingWindowFrame(filter, bgra);
					// NDI 模式 video_render 提前 return, 需主动触发浮窗重绘
					renderFloatingWindow(filter);
				}
#endif
				// NDI 帧无 region 裁切概念: 全帧交给推理
				publishFrameToInference(filter, bgra, w, h, 0, 0, w, h);
			});
		if (!ok) {
			obs_log(LOG_WARNING, "[NDI] 启动失败: %s",
				filter->ndiReceiver ? filter->ndiReceiver->lastError().c_str() : "未知原因");
		}
	} else if (!want && running) {
		filter->ndiReceiver->stop();
		filter->ndiReceiver.reset();
	}
}

#ifdef _WIN32
// Hand off a direct TensorRT result from the render thread to the inference
// thread. The payload is written under trtDirectMutex, then the sequence
// counter is bumped under inputFramesMutex so frameReadyCv{wait predicate}
// cannot miss the wakeup.
static void publishTrtDirectResult(yolo_detector_filter *filter,
                                   std::vector<Detection> &&detections,
                                   int fullWidth, int fullHeight,
                                   int cropX, int cropY, int cropWidth, int cropHeight,
                                   double totalMs,
                                   std::chrono::steady_clock::time_point captureTime)
{
	if (captureTime.time_since_epoch().count() == 0) {
		captureTime = std::chrono::steady_clock::now();
	}
	int64_t grabbedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
		captureTime.time_since_epoch()).count();
	{
		std::lock_guard<std::mutex> lk(filter->trtDirectMutex);
		auto &slot = filter->trtDirectLatest;
		slot.detections = std::move(detections);
		slot.fullWidth = fullWidth;
		slot.fullHeight = fullHeight;
		slot.cropX = cropX;
		slot.cropY = cropY;
		slot.cropWidth = cropWidth;
		slot.cropHeight = cropHeight;
		slot.grabbedMs = grabbedMs;
		slot.captureTime = captureTime;
		slot.totalMs = totalMs;
	}
	{
		std::lock_guard<std::mutex> lk(filter->inputFramesMutex);
		filter->trtDirectSeq.fetch_add(1, std::memory_order_release);
	}
	filter->frameReadyCv.notify_one();
}
#endif

void inferenceThreadWorker(yolo_detector_filter *filter)
{
	obs_log(LOG_INFO, "[YOLO Detector] Async inference thread started (4-buffer mode)");

// 默认正常优先级，避免与游戏抢 CPU（低 FPS 时 HIGHEST 更伤流畅度）
		#ifdef _WIN32
		SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
		#endif

int inferenceFrameCounter = 0;

		while (filter->inferenceRunning) {
			if (!filter->isInferencing) {
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
				continue;
			}

			std::vector<Detection> newDetections;
			int fullWidth = 0, fullHeight = 0;
			int cropX = 0, cropY = 0;
			int cropWidth = 0, cropHeight = 0;
			int64_t frameGrabbedMs = 0;   // 该帧采集时刻（检测年龄用）
			std::chrono::steady_clock::time_point frameCaptureTime{};
			auto inferenceStartTime = std::chrono::high_resolution_clock::now();

#ifdef _WIN32
			// Direct GPU texture path: the render thread already ran TensorRT on
			// the GPU texture and handed off the detections. Skip frame/model work.
			bool directPath = false;
			{
				const uint64_t seq = filter->trtDirectSeq.load(std::memory_order_acquire);
				const uint64_t consumed = filter->trtDirectConsumedSeq.load(std::memory_order_relaxed);
				if (seq != consumed) {
					std::lock_guard<std::mutex> lk(filter->trtDirectMutex);
					auto &slot = filter->trtDirectLatest;
					newDetections = std::move(slot.detections);
					fullWidth = slot.fullWidth;
					fullHeight = slot.fullHeight;
					cropX = slot.cropX;
					cropY = slot.cropY;
					cropWidth = slot.cropWidth;
					cropHeight = slot.cropHeight;
					frameGrabbedMs = slot.grabbedMs;
					frameCaptureTime = slot.captureTime;
					slot.detections.clear();
					filter->trtDirectConsumedSeq.store(seq, std::memory_order_release);
					directPath = true;
					filter->trtDirectFrames.fetch_add(1, std::memory_order_relaxed);
					inferenceStartTime = std::chrono::high_resolution_clock::now();
				}
			}
#endif
			if (!directPath) {
			// Re-read interval each loop so UI changes take effect without restart
			int inferenceInterval = filter->inferenceIntervalFrames <= 0
				? 1 : filter->inferenceIntervalFrames;

			// 帧间隔控制：不是每帧都推理
			inferenceFrameCounter++;
			if (inferenceFrameCounter < inferenceInterval) {
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
				continue;
			}
			inferenceFrameCounter = 0;

			// Prefer LATEST ready frame (scan newest-first) to cut lag under load
			int readIdx = -1;
			int startIdx = filter->inputWriteIdx.load(std::memory_order_acquire);
			
			for (int i = 0; i < filter->BUFFER_COUNT; i++) {
				// Walk backwards from write index: most recently published first
				int checkIdx = (startIdx - 1 - i + filter->BUFFER_COUNT * 2) % filter->BUFFER_COUNT;
				uint8_t expected = 1;  // 期望状态为"有数据待推理"
				
				if (filter->bufferState[checkIdx].compare_exchange_strong(
					expected, 2, std::memory_order_acq_rel)) {
					readIdx = checkIdx;
					filter->inputReadIdx.store(checkIdx, std::memory_order_release);
					// Drop any older pending slots so we don't process stale backlog
					for (int j = 0; j < filter->BUFFER_COUNT; j++) {
						if (j == checkIdx) continue;
						uint8_t exp = 1;
						if (filter->bufferState[j].compare_exchange_strong(
							exp, 0, std::memory_order_acq_rel)) {
							filter->framesDropped.fetch_add(1, std::memory_order_relaxed);
						}
					}
					break;
				}
			}
		
		if (readIdx == -1) {
			std::unique_lock<std::mutex> lk(filter->inputFramesMutex);
			filter->frameReadyCv.wait_for(lk, std::chrono::milliseconds(2), [&]() {
				if (!filter->inferenceRunning || !filter->isInferencing) return true;
				if (filter->trtDirectSeq.load(std::memory_order_acquire) !=
					filter->trtDirectConsumedSeq.load(std::memory_order_relaxed)) return true;
				for (int bi = 0; bi < filter->BUFFER_COUNT; ++bi) {
					if (filter->bufferState[bi].load(std::memory_order_acquire) == 1) return true;
				}
				return false;
			});
			continue;
		}


		// 读取帧：浅拷贝 Mat 头；slot 保持 state=2 直到推理完，避免每帧 8MB clone
		cv::Mat frame;
		{
			std::lock_guard<std::mutex> lock(filter->inputFramesMutex);
			frame = filter->inputFrames[readIdx];
			fullWidth = filter->inputFrameWidths[readIdx];
			fullHeight = filter->inputFrameHeights[readIdx];
			cropX = filter->inputCropX[readIdx];
			cropY = filter->inputCropY[readIdx];
			cropWidth = filter->inputCropWidth[readIdx];
			cropHeight = filter->inputCropHeight[readIdx];
			frameGrabbedMs = filter->inputGrabbedMs[readIdx];
			frameCaptureTime = filter->inputCaptureTime[readIdx];
		}

		// 安全检查：确保帧数据有效
		if (frame.empty() || fullWidth <= 0 || fullHeight <= 0) {
			filter->bufferState[readIdx].store(0, std::memory_order_release);
			continue;
		}

		if (cropWidth <= 0 || cropHeight <= 0) {
			cropWidth = fullWidth;
			cropHeight = fullHeight;
			cropX = 0;
			cropY = 0;
		}
		if (cropX < 0) cropX = 0;
		if (cropY < 0) cropY = 0;
		if (cropX + cropWidth > fullWidth) cropWidth = fullWidth - cropX;
		if (cropY + cropHeight > fullHeight) cropHeight = fullHeight - cropY;
		if (cropWidth <= 0 || cropHeight <= 0) {
			filter->bufferState[readIdx].store(0, std::memory_order_release);
			continue;
		}

		auto startTime = std::chrono::high_resolution_clock::now();
		inferenceStartTime = startTime;

		// 裁切：连续 ROI 直接用；非连续 copyTo 线程局部缓冲
		cv::Mat inferenceFrame;
		static thread_local cv::Mat cropBuf;
		if (cropX > 0 || cropY > 0 || cropWidth < fullWidth || cropHeight < fullHeight) {
			cv::Mat roi = frame(cv::Rect(cropX, cropY, cropWidth, cropHeight));
			if (roi.isContinuous()) inferenceFrame = roi;
			else { roi.copyTo(cropBuf); inferenceFrame = cropBuf; }
		} else {
			if (frame.isContinuous()) inferenceFrame = frame;
			else { frame.copyTo(cropBuf); inferenceFrame = cropBuf; }
			cropX = 0; cropY = 0; cropWidth = fullWidth; cropHeight = fullHeight;
		}

		// 短锁取模型快照，推理不持 yoloModelMutex
		std::shared_ptr<IYoloModel> modelSnap;
		{
			std::lock_guard<std::mutex> lock(filter->yoloModelMutex);
			modelSnap = filter->yoloModel;
		}
if (modelSnap) {
	#ifdef _WIN32
				bool gpuPathDone = false;

				// Float-buffer path (DML / CUDA / TensorRT). D3D11 interop disabled.
				if (filter->useGpuTextureInference && modelSnap->isDmlTextureSupported()) {
					int ridx = filter->dmlReadyIdx.exchange(-1, std::memory_order_acq_rel);
					if (ridx >= 0 && ridx < 2 && filter->dmlPreprocessedFrames[ridx].valid()) {
						DmlPreprocessedFrame& pre = filter->dmlPreprocessedFrames[ridx];
						try {
							newDetections = modelSnap->inferenceFromTextureDml(
								pre, pre.srcWidth, pre.srcHeight);
							gpuPathDone = true;
							filter->dmlDirectFrames.fetch_add(1, std::memory_order_relaxed);
							cropX = pre.cropX;
							cropY = pre.cropY;
							cropWidth = pre.srcWidth;
							cropHeight = pre.srcHeight;
							fullWidth = pre.fullWidth;
							fullHeight = pre.fullHeight;
						} catch (const std::exception& e) {
							obs_log(LOG_WARNING, "[YOLO Filter] Preprocessed inference failed: %s, fallback CPU", e.what());
							filter->dmlFallbackFrames.fetch_add(1, std::memory_order_relaxed);
						} catch (...) {
							obs_log(LOG_WARNING, "[YOLO Filter] Preprocessed inference unknown error, fallback CPU");
							filter->dmlFallbackFrames.fetch_add(1, std::memory_order_relaxed);
						}
					}
				}
				if (!gpuPathDone) {
					newDetections = modelSnap->inference(inferenceFrame);
				}
	#else
				newDetections = modelSnap->inference(inferenceFrame);
	#endif
			}

		// 推理完成后再释放输入 slot，渲染线程可覆写
		filter->bufferState[readIdx].store(0, std::memory_order_release);
			} // if (!directPath)

		// 记录推理时间
		auto endTime = std::chrono::high_resolution_clock::now();
		auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
			endTime - inferenceStartTime).count();

		// 坐标转换（如果有裁切区域且有检测结果）
		if (!newDetections.empty() && cropWidth > 0 && cropHeight > 0 && 
			(cropX > 0 || cropY > 0 || cropWidth < fullWidth || cropHeight < fullHeight)) {
			for (auto& det : newDetections) {
				float pixelX = det.x * cropWidth + cropX;
				float pixelY = det.y * cropHeight + cropY;
				float pixelW = det.width * cropWidth;
				float pixelH = det.height * cropHeight;
				float pixelCenterX = det.centerX * cropWidth + cropX;
				float pixelCenterY = det.centerY * cropHeight + cropY;
				
				det.x = pixelX / fullWidth;
				det.y = pixelY / fullHeight;
				det.width = pixelW / fullWidth;
				det.height = pixelH / fullHeight;
				det.centerX = pixelCenterX / fullWidth;
				det.centerY = pixelCenterY / fullHeight;
			}
		}

		// 处理目标追踪（如果有检测结果或已有追踪目标）
		if (!newDetections.empty() || !filter->trackedTargets.empty()) {
			static thread_local std::vector<Detection> trackedDetections;
			trackedDetections.clear();
			trackedDetections.reserve(newDetections.size() + filter->trackedTargets.size());
			{
				std::lock_guard<std::mutex> trackLock(filter->trackedTargetsMutex);
				
				// 使用 KalmanFilter 追踪
				if (filter->useKalmanTracker) {
					static thread_local std::vector<KalmanDetail::DetectionObject> kalmanDets;
					kalmanDets.clear();
					kalmanDets.reserve(newDetections.size());
					for (const auto& det : newDetections) {
						KalmanDetail::DetectionObject kdet;
						kdet.bbox.x = det.x;
						kdet.bbox.y = det.y;
						kdet.bbox.width = det.width;
						kdet.bbox.height = det.height;
						kdet.label = det.classId;
						kdet.prob = det.confidence;
						kdet.track_id = -1;
						kalmanDets.push_back(kdet);
					}
					
					// 获取预测位置（在 predict 内部已经调用了每个 track 的 predict）
					std::vector<KalmanDetail::DetectionObject> kalmanTracked = filter->kalmanTracker.predict(kalmanDets);
					
					// 保存预测位置用于渲染
					{
						std::lock_guard<std::mutex> predLock(filter->kalmanPredictionsMutex);
						filter->kalmanPredictions.clear();
						std::vector<KalmanDetail::DetectionObject> predictions = filter->kalmanTracker.getPredictions();
						for (const auto& pred : predictions) {
							yolo_detector_filter::KalmanPrediction kp;
							kp.x = pred.bbox.x;
							kp.y = pred.bbox.y;
							kp.width = pred.bbox.width;
							kp.height = pred.bbox.height;
							kp.trackId = pred.track_id;
							filter->kalmanPredictions.push_back(kp);
						}
					}
					
					// 保存多帧预测轨迹用于渲染
					{
						std::lock_guard<std::mutex> trajLock(filter->kalmanTrajectoriesMutex);
						filter->kalmanTrajectories = filter->kalmanTracker.getMultiFramePredictions(filter->kalmanPredictionFrames);
					}
					
					for (const auto& kt : kalmanTracked) {
						Detection det;
						det.x = kt.bbox.x;
						det.y = kt.bbox.y;
						det.width = kt.bbox.width;
						det.height = kt.bbox.height;
						det.centerX = det.x + det.width / 2.0f;
						det.centerY = det.y + det.height / 2.0f;
						det.classId = kt.label;
						det.confidence = kt.prob;
						det.trackId = kt.track_id;
						det.lostFrames = 0;
						trackedDetections.push_back(det);
					}
					
					filter->trackedTargets = trackedDetections;
				} else {
					// 原有追踪逻辑
					std::vector<Detection>& trackedTargets = filter->trackedTargets;
				
				if (trackedTargets.empty()) {
					for (auto& det : newDetections) {
						det.trackId = filter->nextTrackId++;
						det.lostFrames = 0;
						trackedDetections.push_back(det);
					}
				} else {
					int n = static_cast<int>(newDetections.size());
					int m = static_cast<int>(trackedTargets.size());
					
					static thread_local std::vector<std::vector<float>> costMatrix;
					if ((int)costMatrix.size() != n) costMatrix.resize(n);
					for (int ci = 0; ci < n; ++ci) {
						if ((int)costMatrix[ci].size() != m) costMatrix[ci].assign(m, 1.0f);
						else std::fill(costMatrix[ci].begin(), costMatrix[ci].end(), 1.0f);
					}
					
					for (int i = 0; i < n; ++i) {
						cv::Rect2f detBox(
							newDetections[i].x,
							newDetections[i].y,
							newDetections[i].width,
							newDetections[i].height
						);
						cv::Point2f detCenter(newDetections[i].centerX, newDetections[i].centerY);
						
						for (int j = 0; j < m; ++j) {
							cv::Rect2f trackBox(
								trackedTargets[j].x,
								trackedTargets[j].y,
								trackedTargets[j].width,
								trackedTargets[j].height
							);
							cv::Point2f trackCenter(trackedTargets[j].centerX, trackedTargets[j].centerY);
							
							costMatrix[i][j] = HungarianAlgorithm::calculateFusedDistance(
								detBox, trackBox, detCenter, trackCenter,
								filter->trackingWeightIou,
								filter->trackingWeightCenter,
								filter->trackingWeightAspect,
								filter->trackingWeightArea);
						}
					}
					
					std::vector<int> assignment = HungarianAlgorithm::solve(costMatrix);
					
					static thread_local std::vector<bool> detectionMatched;
					static thread_local std::vector<bool> trackMatched;
					detectionMatched.assign(n, false);
					trackMatched.assign(m, false);
					
					for (int i = 0; i < n; ++i) {
						int j = assignment[i];
						if (j >= 0 && j < m && costMatrix[i][j] < (1.0f - filter->iouThreshold)) {
							newDetections[i].trackId = trackedTargets[j].trackId;
							newDetections[i].lostFrames = 0;
							trackedDetections.push_back(newDetections[i]);
							detectionMatched[i] = true;
							trackMatched[j] = true;
						}
					}
					
				// 注:未匹配检测在此处不立即创建新ID —— 必须先让重识别尝试认领旧ID,
				// 否则下面 lostTargets 循环里的 detectionMatched[i]==false 条件永远不成立,
				// 重识别形同虚设。新ID统一在重识别之后分配(见下方注释块)。
				
				for (int j = 0; j < m; ++j) {
						if (!trackMatched[j]) {
							trackedTargets[j].lostFrames++;
							if (trackedTargets[j].lostFrames <= filter->maxLostFrames) {
								trackedDetections.push_back(trackedTargets[j]);
							} else {
								// 目标丢失超过阈值，添加到重识别缓冲区
								std::lock_guard<std::mutex> lostLock(filter->lostTargetsMutex);
								LostTarget lost;
								lost.trackId = trackedTargets[j].trackId;
								lost.x = trackedTargets[j].x;
								lost.y = trackedTargets[j].y;
								lost.width = trackedTargets[j].width;
								lost.height = trackedTargets[j].height;
								lost.centerX = trackedTargets[j].centerX;
								lost.centerY = trackedTargets[j].centerY;
								lost.lostFrames = 0;
								lost.lostTime = std::chrono::steady_clock::now();
								
								// 检查是否已存在相同trackId，更新而非添加
								bool found = false;
								for (auto& existing : filter->lostTargets) {
									if (existing.trackId == lost.trackId) {
										existing = lost;
										found = true;
										break;
									}
								}
								if (!found) {
									filter->lostTargets.push_back(lost);
								}
							}
						}
					}
					
					// 尝试重识别丢失目标
					{
						std::lock_guard<std::mutex> lostLock(filter->lostTargetsMutex);
						auto now = std::chrono::steady_clock::now();
						for (auto it = filter->lostTargets.begin(); it != filter->lostTargets.end(); ) {
							// 检查重识别时间是否超时
							auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - it->lostTime).count();
							if (elapsed > filter->maxReidentifyFrames * 33) {  // 约33ms每帧
								it = filter->lostTargets.erase(it);
								continue;
							}
							
							// 尝试与未匹配的检测进行重识别
							for (int i = 0; i < n; ++i) {
								if (detectionMatched[i]) continue;
								
								float dx = newDetections[i].centerX - it->centerX;
								float dy = newDetections[i].centerY - it->centerY;
								float centerDist = std::sqrt(dx * dx + dy * dy);
								
								// 中心点距离很近，认为是同一目标
								if (centerDist < filter->reidentifyCenterThreshold) {
									newDetections[i].trackId = it->trackId;
									newDetections[i].lostFrames = 0;
									trackedDetections.push_back(newDetections[i]);
									detectionMatched[i] = true;
									it = filter->lostTargets.erase(it);
									break;
								}
							}

							if (it != filter->lostTargets.end()) {
									++it;
							}
						}
					}

					// 重识别结束后,仍无 ID 的检测才是真正的新目标 —— 此时才分配新 ID。
					// (放在此处而非匹配之后,是为了让上面的重识别循环有机会先认领旧 ID;
					//  早期版本在这里就发 ID 且不置 detectionMatched,导致同一检测被 push 两次。)
					for (int i = 0; i < n; ++i) {
							if (!detectionMatched[i]) {
									newDetections[i].trackId = filter->nextTrackId++;
									newDetections[i].lostFrames = 0;
									trackedDetections.push_back(newDetections[i]);
									detectionMatched[i] = true;
							}
					}
				}
				}  // end of else (原有追踪逻辑)
				
				filter->trackedTargets = trackedDetections;
			}
		}

// 写入共享指针（替代四缓冲区）
			{
				auto result = std::make_shared<yolo_detector_filter::InferenceResult>();
				{
					std::lock_guard<std::mutex> trackLock(filter->trackedTargetsMutex);
					result->detections = filter->trackedTargets;
					result->trackedTargets = filter->trackedTargets;
				}
				result->frameWidth = fullWidth;
				result->frameHeight = fullHeight;
				result->cropX = cropX;
				result->cropY = cropY;
				const auto nowSteady = std::chrono::steady_clock::now();
				result->timestampMs = std::chrono::duration_cast<std::chrono::milliseconds>(
					nowSteady.time_since_epoch()).count();
				result->grabbedMs = frameGrabbedMs;
				result->captureTime = frameCaptureTime;
				result->generation = filter->resultGeneration_.fetch_add(1, std::memory_order_relaxed) + 1;
				
				std::lock_guard<std::mutex> resultLock(filter->inferenceResultMutex_);
				filter->inferenceResultPtr_ = result;
			}

			// 更新统计信息
			filter->inferenceCount++;
			filter->avgInferenceTimeMs = (filter->avgInferenceTimeMs * (filter->inferenceCount - 1) + duration) / filter->inferenceCount;
			filter->framesInferred.fetch_add(1, std::memory_order_relaxed);

			// 更新最后有结果的时刻（steady_clock ms for age gate）
			filter->lastResultTimestamp.store(std::chrono::duration_cast<std::chrono::milliseconds>(
				std::chrono::steady_clock::now().time_since_epoch()).count(), std::memory_order_relaxed);

		// 导出坐标（如果有检测结果）
		if (filter->exportCoordinates && !newDetections.empty()) {
			exportCoordinatesToFile(filter, fullWidth, fullHeight);
		}
	}

	obs_log(LOG_INFO, "[YOLO Detector] Async inference thread stopped");
}

static void renderDetectionBoxes(yolo_detector_filter *filter, uint32_t frameWidth, uint32_t frameHeight)
{
	std::lock_guard<std::mutex> lock(filter->detectionsMutex);

	if (filter->detections.empty()) {
		return;
	}

	gs_effect_t *solid = filter->solidEffect;
	gs_technique_t *tech = gs_effect_get_technique(solid, "Solid");
	gs_eparam_t *colorParam = gs_effect_get_param_by_name(solid, "color");

	struct vec4 color;
	float r = ((filter->bboxColor >> 16) & 0xFF) / 255.0f;
	float g = ((filter->bboxColor >> 8) & 0xFF) / 255.0f;
	float b = (filter->bboxColor & 0xFF) / 255.0f;
	float a = ((filter->bboxColor >> 24) & 0xFF) / 255.0f;
	vec4_set(&color, r, g, b, a);

	gs_technique_begin(tech);
	gs_technique_begin_pass(tech, 0);
	gs_effect_set_vec4(colorParam, &color);

	for (const auto& det : filter->detections) {
		float x = det.x * frameWidth;
		float y = det.y * frameHeight;
		float w = det.width * frameWidth;
		float h = det.height * frameHeight;

		// 使用 GS_LINESTRIP 绘制闭合矩形（5个顶点）
		gs_render_start(true);
		gs_vertex2f(x, y);         // 左上
		gs_vertex2f(x + w, y);     // 右上
		gs_vertex2f(x + w, y + h); // 右下
		gs_vertex2f(x, y + h);     // 左下
		gs_vertex2f(x, y);         // 回到左上，闭合
		gs_render_stop(GS_LINESTRIP);
	}

	gs_technique_end_pass(tech);
	gs_technique_end(tech);
}

static void renderKalmanPredictions(yolo_detector_filter *filter, uint32_t frameWidth, uint32_t frameHeight)
{
	if (!filter->useKalmanTracker || !filter->showKalmanPredictions) {
		return;
	}

	std::lock_guard<std::mutex> lock(filter->kalmanPredictionsMutex);

	if (filter->kalmanPredictions.empty()) {
		return;
	}

	gs_effect_t *solid = filter->solidEffect;
	gs_technique_t *tech = gs_effect_get_technique(solid, "Solid");
	gs_eparam_t *colorParam = gs_effect_get_param_by_name(solid, "color");

	// 使用青色绘制预测框
	struct vec4 color;
	float r = ((filter->kalmanPredictionColor >> 16) & 0xFF) / 255.0f;
	float g = ((filter->kalmanPredictionColor >> 8) & 0xFF) / 255.0f;
	float b = (filter->kalmanPredictionColor & 0xFF) / 255.0f;
	float a = ((filter->kalmanPredictionColor >> 24) & 0xFF) / 255.0f;
	vec4_set(&color, r, g, b, a);

	gs_technique_begin(tech);
	gs_technique_begin_pass(tech, 0);
	gs_effect_set_vec4(colorParam, &color);

	for (const auto& pred : filter->kalmanPredictions) {
		float x = pred.x * frameWidth;
		float y = pred.y * frameHeight;
		float w = pred.width * frameWidth;
		float h = pred.height * frameHeight;

		// 使用虚线样式绘制预测框
		float dashLength = 8.0f;
		float gapLength = 4.0f;

		// 上边
		gs_render_start(true);
		for (float px = x; px < x + w; px += dashLength + gapLength) {
			float endX = std::min(px + dashLength, x + w);
			gs_vertex2f(px, y);
			gs_vertex2f(endX, y);
		}
		gs_render_stop(GS_LINES);

		// 下边
		gs_render_start(true);
		for (float px = x; px < x + w; px += dashLength + gapLength) {
			float endX = std::min(px + dashLength, x + w);
			gs_vertex2f(px, y + h);
			gs_vertex2f(endX, y + h);
		}
		gs_render_stop(GS_LINES);

		// 左边
		gs_render_start(true);
		for (float py = y; py < y + h; py += dashLength + gapLength) {
			float endY = std::min(py + dashLength, y + h);
			gs_vertex2f(x, py);
			gs_vertex2f(x, endY);
		}
		gs_render_stop(GS_LINES);

		// 右边
		gs_render_start(true);
		for (float py = y; py < y + h; py += dashLength + gapLength) {
			float endY = std::min(py + dashLength, y + h);
			gs_vertex2f(x + w, py);
			gs_vertex2f(x + w, endY);
		}
		gs_render_stop(GS_LINES);
	}

	gs_technique_end_pass(tech);
	gs_technique_end(tech);
}

static void renderKalmanTrajectories(yolo_detector_filter *filter, uint32_t frameWidth, uint32_t frameHeight)
{
	if (!filter->useKalmanTracker || !filter->showKalmanTrajectories) {
		return;
	}

	std::lock_guard<std::mutex> lock(filter->kalmanTrajectoriesMutex);

	if (filter->kalmanTrajectories.empty()) {
		return;
	}

	gs_effect_t *solid = filter->solidEffect;
	gs_technique_t *tech = gs_effect_get_technique(solid, "Solid");
	gs_eparam_t *colorParam = gs_effect_get_param_by_name(solid, "color");

	// 使用黄色绘制预测轨迹
	struct vec4 color;
	float r = ((filter->kalmanTrajectoryColor >> 16) & 0xFF) / 255.0f;
	float g = ((filter->kalmanTrajectoryColor >> 8) & 0xFF) / 255.0f;
	float b = (filter->kalmanTrajectoryColor & 0xFF) / 255.0f;
	float a = ((filter->kalmanTrajectoryColor >> 24) & 0xFF) / 255.0f;
	vec4_set(&color, r, g, b, a);

	gs_technique_begin(tech);
	gs_technique_begin_pass(tech, 0);
	gs_effect_set_vec4(colorParam, &color);

	for (const auto& trajectory : filter->kalmanTrajectories) {
		if (trajectory.size() < 2) continue;

		gs_render_start(true);
		for (size_t i = 0; i < trajectory.size() - 1; ++i) {
			float x1 = trajectory[i].first * frameWidth;
			float y1 = trajectory[i].second * frameHeight;
			float x2 = trajectory[i + 1].first * frameWidth;
			float y2 = trajectory[i + 1].second * frameHeight;

			gs_vertex2f(x1, y1);
			gs_vertex2f(x2, y2);
		}
		gs_render_stop(GS_LINES);

		// 在预测点位置绘制小圆点
		for (size_t i = 1; i < trajectory.size(); ++i) {
			float cx = trajectory[i].first * frameWidth;
			float cy = trajectory[i].second * frameHeight;
			float radius = 3.0f;

			gs_render_start(true);
			for (int a = 0; a < 16; ++a) {
				float angle1 = (a / 16.0f) * 2.0f * 3.14159f;
				float angle2 = ((a + 1) / 16.0f) * 2.0f * 3.14159f;
				gs_vertex2f(cx + radius * cosf(angle1), cy + radius * sinf(angle1));
				gs_vertex2f(cx + radius * cosf(angle2), cy + radius * sinf(angle2));
			}
			gs_render_stop(GS_LINES);
		}
	}

	gs_technique_end_pass(tech);
	gs_technique_end(tech);
}

static void renderFOV(yolo_detector_filter *filter, uint32_t frameWidth, uint32_t frameHeight)
{
	if (!filter->showFOV) {
		return;
	}

	gs_effect_t *solid = filter->solidEffect;
	gs_technique_t *tech = gs_effect_get_technique(solid, "Solid");
	gs_eparam_t *colorParam = gs_effect_get_param_by_name(solid, "color");

	float centerX = frameWidth / 2.0f;
	float centerY = frameHeight / 2.0f;
	float radius = filter->useDynamicFOV ? filter->currentFovRadius : static_cast<float>(filter->fovRadius);
	float crossLineLength = static_cast<float>(filter->fovCrossLineScale);

	struct vec4 color;
	float r = ((filter->fovColor >> 16) & 0xFF) / 255.0f;
	float g = ((filter->fovColor >> 8) & 0xFF) / 255.0f;
	float b = (filter->fovColor & 0xFF) / 255.0f;
	float a = ((filter->fovColor >> 24) & 0xFF) / 255.0f;
	vec4_set(&color, r, g, b, a);

	gs_technique_begin(tech);
	gs_technique_begin_pass(tech, 0);
	gs_effect_set_vec4(colorParam, &color);

	// 渲染十字线
	if (filter->showFOVCross) {
		gs_render_start(true);
		gs_vertex2f(centerX - crossLineLength, centerY);
		gs_vertex2f(centerX + crossLineLength, centerY);
		gs_vertex2f(centerX, centerY - crossLineLength);
		gs_vertex2f(centerX, centerY + crossLineLength);
		gs_render_stop(GS_LINES);
	}

	// 渲染圆圈
	if (filter->showFOVCircle) {
		const int circleSegments = 64;
		gs_render_start(true);
		for (int i = 0; i <= circleSegments; ++i) {
			float angle = 2.0f * 3.1415926f * static_cast<float>(i) / static_cast<float>(circleSegments);
			float x = centerX + radius * cosf(angle);
			float y = centerY + radius * sinf(angle);
			gs_vertex2f(x, y);
		}
		gs_render_stop(GS_LINESTRIP);
	}

	gs_technique_end_pass(tech);
	gs_technique_end(tech);
}

static void renderRegion(yolo_detector_filter *filter, uint32_t frameWidth, uint32_t frameHeight)
{
	if (!filter->useRegion) {
		return;
	}

	gs_effect_t *solid = filter->solidEffect;
	gs_technique_t *tech = gs_effect_get_technique(solid, "Solid");
	gs_eparam_t *colorParam = gs_effect_get_param_by_name(solid, "color");

	// 计算区域边界（归一化坐标转像素坐标）
	float x = static_cast<float>(filter->regionX);
	float y = static_cast<float>(filter->regionY);
	float w = static_cast<float>(filter->regionWidth);
	float h = static_cast<float>(filter->regionHeight);

	// 使用黄色虚线
	struct vec4 color;
	vec4_set(&color, 1.0f, 1.0f, 0.0f, 1.0f); // 黄色

	gs_technique_begin(tech);
	gs_technique_begin_pass(tech, 0);
	gs_effect_set_vec4(colorParam, &color);

	// 绘制虚线矩形边框
	float dashLength = 10.0f; // 虚线段长度
	float gapLength = 5.0f;   // 间隔长度

	// 上边
	gs_render_start(true);
	for (float px = x; px < x + w; px += dashLength + gapLength) {
		float endX = std::min(px + dashLength, x + w);
		gs_vertex2f(px, y);
		gs_vertex2f(endX, y);
	}
	gs_render_stop(GS_LINES);

	// 下边
	gs_render_start(true);
	for (float px = x; px < x + w; px += dashLength + gapLength) {
		float endX = std::min(px + dashLength, x + w);
		gs_vertex2f(px, y + h);
		gs_vertex2f(endX, y + h);
	}
	gs_render_stop(GS_LINES);

	// 左边
	gs_render_start(true);
	for (float py = y; py < y + h; py += dashLength + gapLength) {
		float endY = std::min(py + dashLength, y + h);
		gs_vertex2f(x, py);
		gs_vertex2f(x, endY);
	}
	gs_render_stop(GS_LINES);

	// 右边
	gs_render_start(true);
	for (float py = y; py < y + h; py += dashLength + gapLength) {
		float endY = std::min(py + dashLength, y + h);
		gs_vertex2f(x + w, py);
		gs_vertex2f(x + w, endY);
	}
	gs_render_stop(GS_LINES);

	gs_technique_end_pass(tech);
	gs_technique_end(tech);
}

static void exportCoordinatesToFile(yolo_detector_filter *filter, uint32_t frameWidth, uint32_t frameHeight)
{
	if (filter->coordinateOutputPath.empty()) {
		return;
	}

	std::lock_guard<std::mutex> lock(filter->detectionsMutex);

	try {
		std::ofstream file(filter->coordinateOutputPath);
		if (!file.is_open()) {
			obs_log(LOG_ERROR, "[YOLO Filter] Failed to open coordinate file: %s", 
					filter->coordinateOutputPath.c_str());
			return;
		}

		auto now = std::chrono::system_clock::now();
		auto timestamp = std::chrono::duration_cast<std::chrono::milliseconds>(
			now.time_since_epoch()
		).count();

		file << "{\n";
		file << "  \"timestamp\": " << timestamp << ",\n";
		file << "  \"frame_width\": " << frameWidth << ",\n";
		file << "  \"frame_height\": " << frameHeight << ",\n";
		file << "  \"detections\": [\n";

		for (size_t i = 0; i < filter->detections.size(); ++i) {
			const auto& det = filter->detections[i];

			file << "    {\n";
			file << "      \"class_id\": " << det.classId << ",\n";
			file << "      \"class_name\": \"" << det.className << "\",\n";
			file << "      \"confidence\": " << det.confidence << ",\n";
			file << "      \"bbox\": {\n";
			file << "        \"x\": " << (det.x * frameWidth) << ",\n";
			file << "        \"y\": " << (det.y * frameHeight) << ",\n";
			file << "        \"width\": " << (det.width * frameWidth) << ",\n";
			file << "        \"height\": " << (det.height * frameHeight) << "\n";
			file << "      },\n";
			file << "      \"center\": {\n";
			file << "        \"x\": " << (det.centerX * frameWidth) << ",\n";
			file << "        \"y\": " << (det.centerY * frameHeight) << "\n";
			file << "      },\n";
			file << "      \"track_id\": " << det.trackId << "\n";
			file << "    }";

			if (i < filter->detections.size() - 1) {
				file << ",";
			}
			file << "\n";
		}

		file << "  ]\n";
		file << "}\n";

		file.close();

	} catch (const std::exception& e) {
		obs_log(LOG_ERROR, "[YOLO Filter] Error exporting coordinates: %s", e.what());
	}
}

void *yolo_detector_filter_create(obs_data_t *settings, obs_source_t *source)
{
	obs_log(LOG_INFO, "[YOLO Detector] Filter created");
	try {
		// Create the instance as a shared_ptr
		auto instance = std::make_shared<yolo_detector_filter>();

		instance->source = source;
		instance->texrender = gs_texrender_create(GS_BGRA, GS_ZS_NONE);
		instance->stagesurface = nullptr;

		instance->inferenceRunning = false;
		instance->frameCounter = 0;
		instance->inferenceFrameWidth = 0;
    instance->inferenceFrameHeight = 0;
    instance->cropOffsetX = 0;
    instance->cropOffsetY = 0;
    instance->totalFrames = 0;
		instance->inferenceCount = 0;
		instance->avgInferenceTimeMs = 0.0;
		instance->isInferencing = false;
		instance->lastFpsTime = std::chrono::high_resolution_clock::now();
		instance->fpsFrameCount = 0;
		instance->currentFps = 0.0;
		instance->nextTrackId = 0;
		instance->maxLostFrames = 10;
		instance->iouThreshold = 0.3f;
		instance->threadPoolRunning = true;

		obs_enter_graphics();
		instance->solidEffect = obs_get_base_effect(OBS_EFFECT_SOLID);
		obs_leave_graphics();

#ifdef _WIN32
		instance->showFloatingWindow = false;
		instance->floatingWindowWidth = 640;
		instance->floatingWindowHeight = 480;
		instance->floatingWindowX = 0;
		instance->floatingWindowY = 0;
		instance->floatingWindowDragging = false;
		instance->floatingWindowHandle = nullptr;

	instance->showPidDebugWindow = false;
	instance->pidDebugWindowHandle = nullptr;
	instance->pidDebugWindowWidth = 700;   // 增宽以容纳积分仪表盘+占比条
	instance->pidDebugWindowHeight = 540;  // 增高以适配 6 区域布局(每区 90px)
		instance->pidDebugWindowX = 0;
		instance->pidDebugWindowY = 0;
		instance->pidDebugWindowDragging = false;

		// 动态FOV参数初始化
		instance->fovRadius = 0;  // 初始化为0，确保第一次update时触发更新
		instance->dynamicFovShrinkPercent = 0.5f;
		instance->dynamicFovTransitionTime = 200.0f;
		instance->currentFovRadius = 100.0f;  // 将在update中设置正确值
		instance->isFovTransitioning = false;
		instance->fovTransitionStartRadius = 100.0f;
		instance->fovTransitionEndRadius = 100.0f;

		for (int i = 0; i < 5; i++) {
			instance->mouseConfigs[i] = yolo_detector_filter::MouseControlConfig();
		}
		instance->currentConfigIndex = 0;
		instance->mouseController = MouseControllerFactory::createController(ControllerType::WindowsAPI, "", 0);
		setupPidDataCallback(instance.get());

		instance->configName = "";
		instance->configList = "";

#ifdef _WIN32
		// GPU纹理推理初始化
		instance->useGpuTextureInference = false;
#endif
		
#endif

		// 强制关闭悬浮窗（每次启动OBS时）
		obs_data_set_bool(settings, "show_floating_window", false);
		obs_data_set_bool(settings, "show_pid_debug_window", false);

		// Create pointer to shared_ptr for the update call
		auto ptr = new std::shared_ptr<yolo_detector_filter>(instance);
		yolo_detector_filter_update(ptr, settings);

		// Start thread pool
		for (int i = 0; i < instance->THREAD_POOL_SIZE; ++i) {
			instance->threadPool.emplace_back(threadPoolWorker, instance.get());
		}

		// Start inference thread
		instance->inferenceRunning = true;
		instance->inferenceThread = std::thread(inferenceThreadWorker, instance.get());

		return ptr;
	} catch (const std::exception &e) {
		obs_log(LOG_ERROR, "[YOLO Detector] Failed to create filter: %s", e.what());
		return nullptr;
	}
}

void yolo_detector_filter_destroy(void *data)
{
	obs_log(LOG_INFO, "[YOLO Detector] Filter destroyed");

	auto *ptr = static_cast<std::shared_ptr<yolo_detector_filter> *>(data);
	if (!ptr) {
		return;
	}

	auto &tf = *ptr;
	if (!tf) {
		delete ptr;
		return;
	}

	// Mark as disabled to prevent further processing
	tf->isDisabled = true;

	// Stop UDP receiver first: 回调线程会并发提交帧, 必须先停再等推理线程
	if (tf->udpReceiver) {
		tf->udpReceiver->stop();
		tf->udpReceiver.reset();
	}

	// Stop inference thread
	tf->inferenceRunning = false;
	if (tf->inferenceThread.joinable()) {
		tf->inferenceThread.join();
	}

	// Stop thread pool
	tf->threadPoolRunning = false;
	tf->taskCondition.notify_all();
	for (auto& thread : tf->threadPool) {
		if (thread.joinable()) {
			thread.join();
		}
	}

#ifdef _WIN32
	// Destroy floating window
	destroyFloatingWindow(tf.get());
	
	// 保存悬浮窗关闭状态
	obs_data_t *settings = obs_source_get_settings(tf->source);
	if (settings) {
		obs_data_set_bool(settings, "show_floating_window", false);
		obs_data_release(settings);
	}
#endif

	// Clean up graphics resources
	obs_enter_graphics();
	if (tf->texrender) {
		gs_texrender_destroy(tf->texrender);
		tf->texrender = nullptr;
	}
	if (tf->stagesurface) {
		gs_stagesurface_destroy(tf->stagesurface);
		tf->stagesurface = nullptr;
	}
	obs_leave_graphics();

	delete ptr;
}

void yolo_detector_filter_activate(void *data)
{
	auto *ptr = static_cast<std::shared_ptr<yolo_detector_filter> *>(data);
	if (!ptr) {
		return;
	}

	std::shared_ptr<yolo_detector_filter> tf = *ptr;
	if (!tf) {
		return;
	}

	obs_log(LOG_INFO, "[YOLO Detector] Filter activated");
}

void yolo_detector_filter_deactivate(void *data)
{
	auto *ptr = static_cast<std::shared_ptr<yolo_detector_filter> *>(data);
	if (!ptr) {
		return;
	}

	std::shared_ptr<yolo_detector_filter> tf = *ptr;
	if (!tf) {
		return;
	}

	obs_log(LOG_INFO, "[YOLO Detector] Filter deactivated");
}

void yolo_detector_filter_video_tick(void *data, float seconds)
{
	UNUSED_PARAMETER(seconds);

	auto *ptr = static_cast<std::shared_ptr<yolo_detector_filter> *>(data);
	if (!ptr) {
		return;
	}

	std::shared_ptr<yolo_detector_filter> tf = *ptr;
	if (!tf || tf->isDisabled) {
		return;
	}

	if (!obs_source_enabled(tf->source)) {
		return;
	}

	tf->totalFrames++;
	tf->frameCounter++;
	tf->fpsFrameCount++;

	auto now = std::chrono::high_resolution_clock::now();
	auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - tf->lastFpsTime).count();
	if (elapsed >= 1000) {
		tf->currentFps = (double)tf->fpsFrameCount * 1000.0 / (double)elapsed;
		tf->fpsFrameCount = 0;
		// 推理吞吐：每秒实际完成的推理数（区别于画面接收帧率）
		int64_t inferredNow = tf->framesInferred.load(std::memory_order_relaxed);
		tf->inferenceFps = (double)(inferredNow - tf->lastInferredCount) * 1000.0 / (double)elapsed;
		tf->lastInferredCount = inferredNow;
		tf->lastFpsTime = now;
	}

// === 共享指针：消费推理结果（带 age gate + generation） ===
		std::shared_ptr<yolo_detector_filter::InferenceResult> inferenceResult;
		{
			std::lock_guard<std::mutex> resultLock(tf->inferenceResultMutex_);
			inferenceResult = tf->inferenceResultPtr_;
		}
		const int64_t nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(
			std::chrono::steady_clock::now().time_since_epoch()).count();
		bool resultValid = false;
		if (inferenceResult) {
			const int64_t ageMs = nowMs - inferenceResult->timestampMs;
			if (ageMs >= 0 && ageMs <= yolo_detector_filter::kMaxResultAgeMs) {
				resultValid = true;
				// 检测年龄 = 帧采集时刻 → 当前时刻（含排队+推理+帧间隔），
				// 比 avgInferenceTimeMs 更真实地反映目标位置滞后量
				if (inferenceResult->grabbedMs > 0)
					tf->lastDetectionAgeMs = nowMs - inferenceResult->grabbedMs;
				tf->lastConsumedCaptureTime_ = inferenceResult->captureTime;
				// Always refresh detections from the latest valid result (same gen is OK —
				// controller needs current boxes each tick). Age gate handles staleness.
				{
					std::lock_guard<std::mutex> detLock(tf->detectionsMutex);
					tf->detections = inferenceResult->detections;
				}
				{
					std::lock_guard<std::mutex> sizeLock(tf->inferenceFrameSizeMutex);
					tf->inferenceFrameWidth = inferenceResult->frameWidth;
					tf->inferenceFrameHeight = inferenceResult->frameHeight;
					tf->cropOffsetX = inferenceResult->cropX;
					tf->cropOffsetY = inferenceResult->cropY;
				}
				if (inferenceResult->generation != tf->lastConsumedGeneration_) {
					tf->lastConsumedGeneration_ = inferenceResult->generation;
					tf->framesConsumed.fetch_add(1, std::memory_order_relaxed);
				}
			} else {
				// Stale result: drop pointer so we don't keep steering on old targets
				std::lock_guard<std::mutex> resultLock(tf->inferenceResultMutex_);
				if (tf->inferenceResultPtr_ == inferenceResult) {
					tf->inferenceResultPtr_.reset();
				}
			}
		}
		if (!resultValid) {
			// 超过 age 或没有结果：清空检测，避免旧目标继续驱动鼠标
			int64_t lastTs = tf->lastResultTimestamp.load(std::memory_order_acquire);
			if ((lastTs == 0 || nowMs - lastTs > yolo_detector_filter::kMaxResultAgeMs)
				&& !tf->detections.empty()) {
				std::lock_guard<std::mutex> detLock(tf->detectionsMutex);
				tf->detections.clear();
			}
		}

#ifdef _WIN32
		// UDP 直收模式: 把最新检测框叠加到浮窗帧 (画面不进 OBS 场景)
		if (tf->udpEnabled && tf->udpReceiver && tf->udpReceiver->isRunning() &&
		    tf->showFloatingWindow && tf->showDetectionResults) {
			drawDetectionsOnFloatingFrame(tf.get());
			renderFloatingWindow(tf.get()); // 触发浮窗重绘显示检测框
		}
#endif

#ifdef _WIN32
	// === 准星检测：吸管取色 + HSV检测管线 ===
	if (tf->crosshairConfig.enabled) {
		cv::Mat& bgrFrame = tf->crosshairTickFrame;
		{
			std::lock_guard<std::mutex> lock(tf->crosshairFrameMutex);
			if (tf->crosshairFrameBuf.empty()) {
				bgrFrame.release();
			} else {
				tf->crosshairFrameBuf.copyTo(bgrFrame);
			}
		}

		// 吸管取色处理
		if (tf->crosshairNeedsPick && !bgrFrame.empty()) {
			bool picked = tf->crosshairDetector.pickColorFromCenter(
				bgrFrame,
				obs_source_get_base_width(tf->source),
				obs_source_get_base_height(tf->source),
				0, 0
			);
			if (picked) {
				CrosshairDetectorConfig& chCfg = tf->crosshairConfig;
				chCfg.colorPicked = true;
				chCfg.pickedH = tf->crosshairDetector.getConfig().pickedH;
				chCfg.pickedS = tf->crosshairDetector.getConfig().pickedS;
				chCfg.pickedV = tf->crosshairDetector.getConfig().pickedV;
				chCfg.hMin = tf->crosshairDetector.getConfig().hMin;
				chCfg.hMax = tf->crosshairDetector.getConfig().hMax;
				chCfg.sMin = tf->crosshairDetector.getConfig().sMin;
				chCfg.sMax = tf->crosshairDetector.getConfig().sMax;
				chCfg.vMin = tf->crosshairDetector.getConfig().vMin;
				chCfg.vMax = tf->crosshairDetector.getConfig().vMax;
				tf->crosshairDetector.updateConfig(chCfg);

				// 回写OBS settings，确保UI滑块更新且不被_update覆盖
				obs_data_t *pickSettings = obs_source_get_settings(tf->source);
				if (pickSettings) {
					obs_data_set_int(pickSettings, "crosshair_h_min", chCfg.hMin);
					obs_data_set_int(pickSettings, "crosshair_h_max", chCfg.hMax);
					obs_data_set_int(pickSettings, "crosshair_s_min", chCfg.sMin);
					obs_data_set_int(pickSettings, "crosshair_s_max", chCfg.sMax);
					obs_data_set_int(pickSettings, "crosshair_v_min", chCfg.vMin);
					obs_data_set_int(pickSettings, "crosshair_v_max", chCfg.vMax);

					// 更新取色结果显示（RGB + HSV + 搜索范围）
					char infoText[256];
					snprintf(infoText, sizeof(infoText),
						"RGB(%d,%d,%d) HSV(%d,%d,%d) H[%d~%d] S[%d~%d] V[%d~%d]",
						chCfg.pickedR, chCfg.pickedG, chCfg.pickedB,
						chCfg.pickedH, chCfg.pickedS, chCfg.pickedV,
						chCfg.hMin, chCfg.hMax, chCfg.sMin, chCfg.sMax, chCfg.vMin, chCfg.vMax);
					obs_data_set_string(pickSettings, "crosshair_color_info", infoText);

					obs_source_update(tf->source, pickSettings);
					obs_data_release(pickSettings);
				}

				obs_log(LOG_INFO, "[Crosshair] 吸管取色成功: RGB(%d,%d,%d) HSV(%d,%d,%d), 范围 H[%d-%d] S[%d-%d] V[%d-%d]",
					chCfg.pickedR, chCfg.pickedG, chCfg.pickedB,
					chCfg.pickedH, chCfg.pickedS, chCfg.pickedV,
					chCfg.hMin, chCfg.hMax, chCfg.sMin, chCfg.sMax, chCfg.vMin, chCfg.vMax);
			}
			tf->crosshairNeedsPick = false;
		}

		// 帧间隔控制由CrosshairDetector内部处理，这里每帧都调用detect
		if (!bgrFrame.empty()) {

			// 帧已经是中心裁切区域，在裁切帧上全覆盖检测
			// fovCenterX/Y=0.5, fovRadiusNorm=1.0 让detect覆盖整个裁切帧
			std::vector<Detection> crosshairDets = tf->crosshairDetector.detect(
				bgrFrame,
				bgrFrame.cols, bgrFrame.rows,
				0, 0,
				0.5f, 0.5f, 1.0f
			);


			// 准星检测结果：提取准星位置作为瞄准起点
			// detect返回的centerX/centerY是基于bgrFrame(裁切帧)的归一化坐标
			// 需要映射回完整帧像素坐标
			if (!crosshairDets.empty()) {
				const auto& chDet = crosshairDets[0];
				// 裁切帧内像素坐标
				int cropPxX = static_cast<int>(chDet.centerX * bgrFrame.cols);
				int cropPxY = static_cast<int>(chDet.centerY * bgrFrame.rows);
				// 映射到完整帧像素坐标
				// bgrFrame ???????? crosshairCropOffsetX/Y ????????
				tf->crosshairPixelX = static_cast<float>(cropPxX + tf->crosshairCropOffsetX);
				tf->crosshairPixelY = static_cast<float>(cropPxY + tf->crosshairCropOffsetY);
				tf->crosshairDetected = true;
			} else {
				tf->crosshairDetected = false;
				// 检测失败，重置跟踪状态，下一帧重新从中心搜索
				tf->crosshairDetector.resetTracking();
			}
		}
	}

	auto getActiveConfig = [&tf]() -> int {
		for (int i = 0; i < 5; i++) {
			if (tf->mouseConfigs[i].enabled) {
				// 持续自瞄模式：直接返回该配置
				if (tf->mouseConfigs[i].continuousAimEnabled) {
					return i;
				}
				// 热键模式：检查热键是否按下
				// MAKCU 配置: 走硬件上报按键 (双机场景主机按键经固件上报), 未创建则先创建;
				// 其他配置: 本机 GetAsyncKeyState (单机兼容).
				ControllerType cfgType = static_cast<ControllerType>(tf->mouseConfigs[i].controllerType);
				bool hotkeyDown = false;
				if (tf->mouseController &&
				    tf->mouseController->getControllerType() == cfgType) {
					hotkeyDown = tf->mouseController->isPhysicalButtonPressed(tf->mouseConfigs[i].hotkey);
				} else if (cfgType == ControllerType::MAKCU) {
					obs_log(LOG_INFO, "[YOLO Filter] getActiveConfig: MAKCU 配置#%d 预创建 (port=%s baud=%d hotkey=%d)",
						i, tf->mouseConfigs[i].makcuPort.c_str(),
						tf->mouseConfigs[i].makcuBaudRate, tf->mouseConfigs[i].hotkey);
					tf->mouseController = MouseControllerFactory::createController(
						cfgType, tf->mouseConfigs[i].makcuPort,
						tf->mouseConfigs[i].makcuBaudRate, tf->mouseConfigs[i].logiDriverType);
					setupPidDataCallback(tf.get());
					if (tf->mouseController &&
					    tf->mouseController->getControllerType() == cfgType) {
						hotkeyDown = tf->mouseController->isPhysicalButtonPressed(tf->mouseConfigs[i].hotkey);
					}
				} else {
					hotkeyDown = (GetAsyncKeyState(tf->mouseConfigs[i].hotkey) & 0x8000) != 0;
				}
				if (hotkeyDown) {
					return i;
				}
			}
		}
		return -1;
	};

	auto applyConfigToController = [&tf](int configIndex) {
		if (configIndex < 0 || configIndex >= 5) return;
		
		const auto& cfg = tf->mouseConfigs[configIndex];
		
		ControllerType newType = static_cast<ControllerType>(cfg.controllerType);
		if (!tf->mouseController || tf->mouseController->getControllerType() != newType) {
			tf->mouseController = MouseControllerFactory::createController(newType, cfg.makcuPort, cfg.makcuBaudRate, cfg.logiDriverType);
			setupPidDataCallback(tf.get());
		}

		MouseControllerConfig mcConfig;
		mcConfig.enableMouseControl = true;
		mcConfig.hotkeyVirtualKey = cfg.hotkey;
		mcConfig.fovRadiusPixels = tf->useDynamicFOV ? static_cast<int>(tf->currentFovRadius) : tf->fovRadius;
		mcConfig.maxPixelMove = cfg.maxPixelMove;
		mcConfig.deadZonePixels = cfg.deadZonePixels;
		mcConfig.sourceCanvasPosX = 0.0f;
		mcConfig.sourceCanvasPosY = 0.0f;
		mcConfig.sourceCanvasScaleX = 1.0f;
		mcConfig.sourceCanvasScaleY = 1.0f;
		mcConfig.sourceWidth = obs_source_get_base_width(tf->source);
		mcConfig.sourceHeight = obs_source_get_base_height(tf->source);
		mcConfig.screenOffsetX = cfg.screenOffsetX;
		mcConfig.screenOffsetY = cfg.screenOffsetY;
		mcConfig.screenWidth = cfg.screenWidth;
		mcConfig.screenHeight = cfg.screenHeight;
		mcConfig.targetYOffset = cfg.targetYOffset;
		mcConfig.controllerType = static_cast<ControllerType>(cfg.controllerType);
		mcConfig.makcuPort = cfg.makcuPort;
		mcConfig.makcuBaudRate = cfg.makcuBaudRate;
		mcConfig.logiDriverType = cfg.logiDriverType;
		mcConfig.yUnlockEnabled = cfg.enableYAxisUnlock;
		mcConfig.yUnlockDelayMs = cfg.yAxisUnlockDelay;
		mcConfig.autoTriggerEnabled = cfg.enableAutoTrigger;
		mcConfig.autoTriggerRadius = cfg.triggerRadius;
		mcConfig.autoTriggerCooldownMs = cfg.triggerCooldown;
		mcConfig.autoTriggerFireDelay = cfg.triggerFireDelay;
		mcConfig.autoTriggerFireDuration = cfg.triggerFireDuration;
		mcConfig.autoTriggerInterval = cfg.triggerInterval;
		mcConfig.autoTriggerDelayRandomEnabled = cfg.enableTriggerDelayRandom;
		mcConfig.autoTriggerDelayRandomMin = cfg.triggerDelayRandomMin;
		mcConfig.autoTriggerDelayRandomMax = cfg.triggerDelayRandomMax;
		mcConfig.autoTriggerDurationRandomEnabled = cfg.enableTriggerDurationRandom;
		mcConfig.autoTriggerDurationRandomMin = cfg.triggerDurationRandomMin;
		mcConfig.autoTriggerDurationRandomMax = cfg.triggerDurationRandomMax;
		mcConfig.autoTriggerMoveCompensation = cfg.triggerMoveCompensation;
		mcConfig.targetSwitchDelayMs = tf->targetSwitchDelayMs;
		mcConfig.targetSwitchTolerance = tf->targetSwitchTolerance;
		// 积分参数
		mcConfig.predictionWeightX = cfg.predictionWeightX;
		mcConfig.predictionWeightY = cfg.predictionWeightY;
		// 持续自瞄和自动压枪参数
		mcConfig.continuousAimEnabled = cfg.continuousAimEnabled;
		mcConfig.autoRecoilControlEnabled = cfg.autoRecoilControlEnabled;
		mcConfig.recoilStrength = cfg.recoilStrength;
		mcConfig.recoilSpeed = cfg.recoilSpeed;
		mcConfig.recoilPidGainScale = cfg.recoilPidGainScale;
		// DerivativePredictor参数
		mcConfig.useDerivativePredictor = cfg.useDerivativePredictor;
		mcConfig.predictionWeightX = cfg.predictionWeightX;
		mcConfig.predictionWeightY = cfg.predictionWeightY;
		mcConfig.maxPredictionTime = cfg.maxPredictionTime;
		// 延迟补偿与预测限幅
		mcConfig.mouseLatencyMs = cfg.mouseLatencyMs;
		mcConfig.maxPredictionPixels = cfg.maxPredictionPixels;
		// Smith预估器参数
		mcConfig.smithPredictorEnabled = cfg.smithPredictorEnabled;
		mcConfig.smithModelGain = cfg.smithModelGain;
		mcConfig.smithModelTau = cfg.smithModelTau;
		mcConfig.smithAutoTau = cfg.smithAutoTau;
		// 目标中心EMA平滑开关
		// IMM交互多模型滤波器参数
		mcConfig.immFilterEnabled = cfg.immFilterEnabled;
		mcConfig.immProcessNoisePos = cfg.immProcessNoisePos;
		mcConfig.immProcessNoiseVel = cfg.immProcessNoiseVel;
		mcConfig.immProcessNoiseAcc = cfg.immProcessNoiseAcc;
		mcConfig.immProcessNoiseTurn = cfg.immProcessNoiseTurn;
		mcConfig.immMeasurementNoiseX = cfg.immMeasurementNoiseX;
		mcConfig.immMeasurementNoiseY = cfg.immMeasurementNoiseY;
		mcConfig.immActiveModels = cfg.immActiveModels;
		// 变分贝叶斯鲁棒滤波器参数
		mcConfig.useVbFilter = cfg.useVbFilter;
		mcConfig.vbProcessNoisePos = cfg.vbProcessNoisePos;
		mcConfig.vbProcessNoiseVel = cfg.vbProcessNoiseVel;
		mcConfig.vbMeasurementNoiseX = cfg.vbMeasurementNoiseX;
		mcConfig.vbMeasurementNoiseY = cfg.vbMeasurementNoiseY;
		mcConfig.vbNu0 = cfg.vbNu0;
		mcConfig.vbRho = cfg.vbRho;
		mcConfig.vbIterations = cfg.vbIterations;
		mcConfig.vbOutlierGate = cfg.vbOutlierGate;
		// OneEuro 误差滤波
		mcConfig.useOneEuroFilter = cfg.useOneEuroFilter;
		mcConfig.oneEuroMinCutoff = cfg.oneEuroMinCutoff;
		mcConfig.oneEuroBeta = cfg.oneEuroBeta;
		mcConfig.oneEuroDCutoff = cfg.oneEuroDCutoff;
		// 自适应PID控制器参数（全局参数，从 tf-> 读取）
		mcConfig.pidPMin = cfg.pMin;
		mcConfig.pidPMax = cfg.pMax;
		mcConfig.pidPSlope = cfg.pSlope;
		mcConfig.pidD = cfg.d;
		mcConfig.pidI = cfg.i;
		mcConfig.derivativeFilterAlpha = cfg.derivativeFilterAlpha;
		mcConfig.adaptivePGainRate = cfg.adaptivePGainRate;
		mcConfig.dTermScale = cfg.dTermScale;
		mcConfig.integralLimit = cfg.integralLimit;
		mcConfig.integralRate = cfg.integralRate;
		mcConfig.pGainRampInitialScale = cfg.pGainRampInitialScale;
		mcConfig.pGainRampDuration = cfg.pGainRampDuration;
		mcConfig.adaptivePidKp = tf->adaptivePidKp;
		mcConfig.targetScoreWeightDist = tf->targetScoreWeightDist;
		mcConfig.targetScoreWeightConf = tf->targetScoreWeightConf;
		mcConfig.targetScoreWeightClass = tf->targetScoreWeightClass;
		// 控制器侧按 det.classId 直接索引 targetClassPriority, 而解析结果是
		// 按 targetClasses 的顺序 —— 这里重排成 classId 索引, 否则类别 0/2 填
		// "1.0, 2.0" 会被错当成 classId 1=1.0, classId 2=2.0。
		mcConfig.targetClassPriority.assign((size_t)(tf->targetClassId >= 0 ? tf->targetClassId : 0) + 1, 1.0f);
		{
			int maxClassId = -1;
			for (int cid : tf->targetClasses) {
				if (cid > maxClassId) maxClassId = cid;
			}
			if (tf->targetClassId > maxClassId) maxClassId = tf->targetClassId;
			if (maxClassId >= 0) {
				mcConfig.targetClassPriority.assign((size_t)maxClassId + 1, 1.0f);
				for (size_t i = 0; i < tf->targetClasses.size() && i < tf->targetClassPriority.size(); ++i) {
					mcConfig.targetClassPriority[(size_t)tf->targetClasses[i]] = tf->targetClassPriority[i];
				}
			}
		}
		mcConfig.velocityFeedforward = tf->velocityFeedforward;
		mcConfig.adaptiveSpeedScheduleEnabled = tf->adaptiveSpeedScheduleEnabled;
		mcConfig.adaptiveSpeedLoSpeed = tf->adaptiveSpeedLoSpeed;
		mcConfig.adaptiveSpeedHiSpeed = tf->adaptiveSpeedHiSpeed;
		mcConfig.adaptiveSpeedScaleLoKp = tf->adaptiveSpeedScaleLoKp;
		mcConfig.adaptiveSpeedScaleLoKd = tf->adaptiveSpeedScaleLoKd;
		mcConfig.adaptiveSpeedScaleHiKp = tf->adaptiveSpeedScaleHiKp;
		mcConfig.adaptiveSpeedScaleHiKd = tf->adaptiveSpeedScaleHiKd;
		mcConfig.enableHumanTrajectory = tf->enableHumanTrajectory;
		mcConfig.trajectoryModelPath = tf->trajectoryModelPath;
		mcConfig.trajectoryPoints = tf->trajectoryPoints;
		mcConfig.adaptivePidKi = tf->adaptivePidKi;
		mcConfig.adaptivePidKd = tf->adaptivePidKd;
		mcConfig.adaptivePidDeadZone = tf->adaptivePidDeadZone;
		mcConfig.adaptivePidIntegralLimit = tf->adaptivePidIntegralLimit;
		mcConfig.adaptivePidIntegralDeadzone = tf->adaptivePidIntegralDeadzone;
		mcConfig.adaptivePidIntegralGainThreshold = tf->adaptivePidIntegralGainThreshold;
		mcConfig.adaptivePidIntegralGainRate = tf->adaptivePidIntegralGainRate;
		mcConfig.adaptivePidOutputLimit = tf->adaptivePidOutputLimit;
		// 贝塞尔曲线移动参数
		mcConfig.enableBezierMovement = cfg.enableBezierMovement;
		mcConfig.bezierCurvature = cfg.bezierCurvature;
		mcConfig.bezierRandomness = cfg.bezierRandomness;
		// GhostTracker曲线轨迹参数
		mcConfig.enableGhostTracker = cfg.enableGhostTracker;
		mcConfig.ghostCurvature = cfg.ghostCurvature;
		mcConfig.ghostNoiseIntensity = cfg.ghostNoiseIntensity;
		mcConfig.ghostVerticalSnapRatio = cfg.ghostVerticalSnapRatio;
		mcConfig.ghostNoiseFreq = cfg.ghostNoiseFreq;
		// 算法选择（使用全局设置）0=AdvancedPID, 1=AiModPID, 10=DelayCompensator
		if (tf->algorithmTypeGlobal == 10) {
			mcConfig.algorithmType = AlgorithmType::DelayCompensator;
		} else if (tf->algorithmTypeGlobal == 1) {
			mcConfig.algorithmType = AlgorithmType::AiModPID;
		} else {
			mcConfig.algorithmType = AlgorithmType::AdvancedPID;
		}
		// 专业PID参数
		mcConfig.externalKpX = tf->externalKpX;
		mcConfig.externalKiX = tf->externalKiX;
		mcConfig.externalKdX = tf->externalKdX;
		mcConfig.externalKpY = tf->externalKpY;
		mcConfig.externalKiY = tf->externalKiY;
		mcConfig.externalKdY = tf->externalKdY;
		mcConfig.externalPredictX = tf->externalPredictX;
		mcConfig.externalPredictY = tf->externalPredictY;
		mcConfig.externalRateX = tf->externalRateX;
		mcConfig.externalRateY = tf->externalRateY;
		mcConfig.externalKiMode = tf->externalKiMode;
		mcConfig.externalKpLimit = tf->externalKpLimit;
		mcConfig.externalKiLimit = tf->externalKiLimit;
		mcConfig.externalKdLimit = tf->externalKdLimit;
		mcConfig.externalOutputLimit = tf->externalOutputLimit;
		mcConfig.externalKiRate = tf->externalKiRate;
		mcConfig.externalKiDeadband = tf->externalKiDeadband;
		// 云台视觉伺服 (DelayCompensator) 参数
		mcConfig.delayLatencyMs = tf->delayLatencyMs;
		mcConfig.delayPixelsPerCountX = tf->delayPixelsPerCountX;
		mcConfig.delayPixelsPerCountY = tf->delayPixelsPerCountY;
		mcConfig.delayResponseAlpha = tf->delayResponseAlpha;
		mcConfig.delayCompensationStrength = tf->delayCompensationStrength;
		mcConfig.delaySoftStartRate = tf->delaySoftStartRate;
		// 神经网络轨迹生成器参数
		mcConfig.enableNeuralPath = cfg.enableNeuralPath;
		mcConfig.neuralPathPoints = cfg.neuralPathPoints;
		mcConfig.neuralMouseStepSize = cfg.neuralMouseStepSize;
		mcConfig.neuralTargetRadius = cfg.neuralTargetRadius;
		mcConfig.neuralConsumePerFrame = cfg.neuralConsumePerFrame;
		mcConfig.enableNeuralPathDebug = cfg.enableNeuralPathDebug;
		// 时间相关移动参数（帧率补偿）
		mcConfig.enableTimeBasedMovement = cfg.enableTimeBasedMovement;
		mcConfig.targetFrameRate = cfg.targetFrameRate;
		
		static int syncCount = 0;
		syncCount++;
		if ((syncCount <= 3 || cfg.enableNeuralPath) && cfg.enableNeuralPathDebug) {
			obs_log(LOG_INFO, "[NeuralPath-Sync] PASS TO CONTROLLER: enableNeuralPath=%d, neuralPathPoints=%d, neuralMouseStepSize=%.1f, neuralTargetRadius=%d, debug=%d",
					mcConfig.enableNeuralPath ? 1 : 0,
					mcConfig.neuralPathPoints,
					mcConfig.neuralMouseStepSize,
					mcConfig.neuralTargetRadius,
					mcConfig.enableNeuralPathDebug ? 1 : 0);
		}
		
		tf->mouseController->updateConfig(mcConfig);
		tf->lastControllerConfigIndex_ = configIndex;
	};

	// 缓动函数 - ease-out cubic
	auto easeOutCubic = [](float t) -> float {
		return 1.0f - powf(1.0f - t, 3.0f);
	};

	// 更新FOV过渡
	auto updateFovTransition = [&tf, &easeOutCubic]() {
		if (!tf->isFovTransitioning) {
			return;
		}
		
		auto now = std::chrono::steady_clock::now();
		auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - tf->fovTransitionStartTime).count();
		float transitionTime = tf->dynamicFovTransitionTime;
		
		if (transitionTime <= 0.0f) {
			// 立即切换
			tf->currentFovRadius = tf->fovTransitionEndRadius;
			tf->isFovTransitioning = false;
			return;
		}
		
		float progress = static_cast<float>(elapsed) / transitionTime;
		if (progress >= 1.0f) {
			// 过渡完成
			tf->currentFovRadius = tf->fovTransitionEndRadius;
			tf->isFovTransitioning = false;
		} else {
			// 使用缓动函数计算当前半径
			float easedProgress = easeOutCubic(progress);
			tf->currentFovRadius = tf->fovTransitionStartRadius + 
				(tf->fovTransitionEndRadius - tf->fovTransitionStartRadius) * easedProgress;
		}
	};

	// 开始FOV过渡
	auto startFovTransition = [&tf](float targetRadius) {
		if (tf->currentFovRadius == targetRadius && !tf->isFovTransitioning) {
			return;  // 已经是目标半径，无需过渡
		}
		
		tf->fovTransitionStartRadius = tf->currentFovRadius;
		tf->fovTransitionEndRadius = targetRadius;
		tf->fovTransitionStartTime = std::chrono::steady_clock::now();
		tf->isFovTransitioning = true;
	};

	// 更新FOV过渡
	updateFovTransition();

	// ==== 云台视觉伺服 GmcProbe 标定同步 ====
	// 标定与两轴控制器同一线程（video_tick）；video_render 只负责把最新紧凑 BGR crop 放进中转槽。
	auto delayCalibFrameToController = [&tf]() {
		if (!tf->mouseController) {
			return;
		}
		if (tf->delayCalibToggleRequested.exchange(false, std::memory_order_acq_rel)) {
			obs_log(LOG_INFO,
				"[YOLO Filter] delay calibration toggle: configIndex=%d controllerType=%d",
				tf->currentConfigIndex >= 0 && tf->currentConfigIndex < 5 ? tf->currentConfigIndex : 0,
				tf->currentConfigIndex >= 0 && tf->currentConfigIndex < 5
					? tf->mouseConfigs[tf->currentConfigIndex].controllerType : -1);
			tf->mouseController->requestDelayCalibrationToggle();
		}
		if (!tf->delayCalibActive.load(std::memory_order_acquire) &&
		    !tf->mouseController->isDelayCalibrationActive()) {
			return;
		}
		cv::Mat frameCopy;
		std::chrono::steady_clock::time_point ct{};
		{
			std::lock_guard<std::mutex> lk(tf->delayCalibFrameMutex);
			if (tf->delayCalibFrameSeq == tf->delayCalibFrameSentSeq ||
			    tf->delayCalibFrameBgr.empty()) {
				return;
			}
			tf->delayCalibFrameBgr.copyTo(frameCopy);
			ct = tf->delayCalibCaptureTime;
			tf->delayCalibFrameSentSeq = tf->delayCalibFrameSeq;
		}
		tf->mouseController->setDelayCalibrationFrame(
			frameCopy.ptr<uint8_t>(), frameCopy.cols, frameCopy.rows, ct);
	};

	auto delayCalibAfterTick = [&tf]() {
		if (!tf->mouseController) {
			return;
		}
		tf->delayCalibActive.store(tf->mouseController->isDelayCalibrationActive(),
					   std::memory_order_release);
		double d = 0.0, gx = 0.0, gy = 0.0;
		if (tf->mouseController->takeDelayCalibrationWriteback(d, gx, gy)) {
			tf->delayLatencyMs = static_cast<float>(d);
			tf->delayPixelsPerCountX = static_cast<float>(gx);
			tf->delayPixelsPerCountY = static_cast<float>(gy);
			if (tf->source) {
				obs_data_t *s = obs_source_get_settings(tf->source);
				if (s) {
					obs_data_set_double(s, "delay_latency_ms", d);
					obs_data_set_double(s, "delay_ppc_x", gx);
					obs_data_set_double(s, "delay_ppc_y", gy);
					// 回填写入 OBS settings，保证 UI 滑块与下次加载都使用标定值
					obs_source_update(tf->source, s);
					obs_data_release(s);
				}
			}
			obs_log(LOG_INFO,
				"[YOLO Filter] GmcProbe writeback applied: latency=%.3fms ppcX=%.4f ppcY=%.4f",
				d, gx, gy);
		}
	};

	// 标定所用配置：优先 UI 当前“配置选择”(mouse_config_select)，而不是热键激活配置或上次应用配置。
	// 否则未按热键时会回落到配置 0（可能正是未连接的 MAKCU 串口），导致脉冲发不出去。
	auto delayCalibConfigIndex = [&tf]() -> int {
		int idx = tf->currentConfigIndex;
		if (idx < 0 || idx >= 5) {
			idx = tf->lastControllerConfigIndex_;
		}
		if (idx < 0 || idx >= 5) {
			idx = 0;
		}
		return idx;
	};

	// 动态FOV切换逻辑
	if (tf->useDynamicFOV) {
		std::vector<Detection> detectionsCopy;
		{
			std::lock_guard<std::mutex> lock(tf->detectionsMutex);
			detectionsCopy = tf->detections;
		}

		int activeConfig = getActiveConfig();
		float shrinkedRadius = static_cast<float>(tf->fovRadius) * tf->dynamicFovShrinkPercent;
		
		float centerX = 0.5f;
		float centerY = 0.5f;
		float currentFOVRadius = tf->currentFovRadius / static_cast<float>(obs_source_get_base_width(tf->source));
		
		bool hasTargetInCurrentFOV = false;
		for (const auto& det : detectionsCopy) {
			float dx = det.centerX - centerX;
			float dy = det.centerY - centerY;
			float distance = sqrtf(dx * dx + dy * dy);
			if (distance <= currentFOVRadius) {
				hasTargetInCurrentFOV = true;
				break;
			}
		}
		
		bool shouldShrinkFOV = (activeConfig >= 0) && hasTargetInCurrentFOV;
		
		if (!tf->isInFOV2Mode) {
			if (shouldShrinkFOV) {
				tf->isInFOV2Mode = true;
				startFovTransition(shrinkedRadius);
			}
		} else {
			if (!shouldShrinkFOV) {
				tf->isInFOV2Mode = false;
				startFovTransition(static_cast<float>(tf->fovRadius));
			}
		}

		// 更新鼠标控制器 - 无论是否在推理，只要有鼠标控制器就调用tick()确保能释放自动扳机
		if (tf->mouseController) {
			if (tf->isInferencing) {
				int activeConfig = getActiveConfig();
				if (activeConfig >= 0) {
					const bool delayCalibWanted =
						tf->delayCalibToggleRequested.load(std::memory_order_acquire) ||
						tf->delayCalibActive.load(std::memory_order_acquire) ||
						tf->mouseController->isDelayCalibrationActive();
					applyConfigToController(delayCalibWanted ? delayCalibConfigIndex() : activeConfig);
					int frameWidth = 0, frameHeight = 0, cropX = 0, cropY = 0;
					{
						std::lock_guard<std::mutex> lock(tf->inferenceFrameSizeMutex);
						frameWidth = tf->inferenceFrameWidth;
						frameHeight = tf->inferenceFrameHeight;
						cropX = tf->cropOffsetX;
						cropY = tf->cropOffsetY;
					}
					// 只在推理结果更新 (generation 变化) 或清空时同步检测,
					// 让 controller 感知真实检测新鲜度 (双机低检测帧率下输出衰减防振荡)
					{
						bool detsEmpty = detectionsCopy.empty();
						uint64_t curGen = tf->lastConsumedGeneration_;
						if (curGen != tf->lastControllerDetectionsGeneration_ ||
						    (detsEmpty && !tf->controllerDetectionsEmpty_)) {
							tf->lastControllerDetectionsGeneration_ = curGen;
							tf->controllerDetectionsEmpty_ = detsEmpty;
							tf->mouseController->setDetectionsWithFrameSize(detectionsCopy, frameWidth, frameHeight, cropX, cropY);
						}
					}
					// 检测年龄(采集→消费)才是目标位置真实滞后量；avgInferenceTimeMs 不含排队+帧间隔
					tf->mouseController->setInferenceTimeMs((float)tf->lastDetectionAgeMs);
					// 真实帧采集时间戳（曝光时间戳最佳可得值），供 DelayCompensator 使用
					tf->mouseController->setDetectionCaptureTime(tf->lastConsumedCaptureTime_);
					// 传递准星位置作为瞄准起点（后坐力补偿）
					if (tf->crosshairDetected) {
						tf->mouseController->setAimOrigin(tf->crosshairPixelX, tf->crosshairPixelY);
					} else {
						tf->mouseController->setAimOrigin(-1.0f, -1.0f);  // 无准星时用画面中心
					}
					delayCalibFrameToController();
					tf->mouseController->tick();
					delayCalibAfterTick();
				} else {
					const bool delayCalibWanted =
						tf->delayCalibToggleRequested.load(std::memory_order_acquire) ||
						tf->delayCalibActive.load(std::memory_order_acquire) ||
						tf->mouseController->isDelayCalibrationActive();
					if (delayCalibWanted) {
						applyConfigToController(delayCalibConfigIndex());
						delayCalibFrameToController();
						tf->mouseController->tick();
						delayCalibAfterTick();
					} else {
						MouseControllerConfig mcConfig;
						mcConfig.enableMouseControl = false;
						tf->mouseController->updateConfig(mcConfig);
						tf->mouseController->tick();
					}
				}
			} else {
				// 即使不在推理，也要确保自动扳机被释放
				const bool delayCalibWanted =
					tf->delayCalibToggleRequested.load(std::memory_order_acquire) ||
					tf->delayCalibActive.load(std::memory_order_acquire) ||
					tf->mouseController->isDelayCalibrationActive();
				if (delayCalibWanted) {
					applyConfigToController(delayCalibConfigIndex());
					delayCalibFrameToController();
					tf->mouseController->tick();
					delayCalibAfterTick();
				} else {
					MouseControllerConfig mcConfig;
					mcConfig.enableMouseControl = false;
					tf->mouseController->updateConfig(mcConfig);
					tf->mouseController->tick();
				}
			}
		}
	} else {
		// 不使用动态FOV，正常处理 - 无论是否在推理，只要有鼠标控制器就调用tick()确保能释放自动扳机
		if (tf->mouseController) {
			if (tf->isInferencing) {
				int activeConfig = getActiveConfig();
				if (activeConfig >= 0) {
					const bool delayCalibWanted =
						tf->delayCalibToggleRequested.load(std::memory_order_acquire) ||
						tf->delayCalibActive.load(std::memory_order_acquire) ||
						tf->mouseController->isDelayCalibrationActive();
					applyConfigToController(delayCalibWanted ? delayCalibConfigIndex() : activeConfig);
					std::vector<Detection> detectionsCopy;
					int frameWidth = 0, frameHeight = 0, cropX = 0, cropY = 0;
					{
						std::lock_guard<std::mutex> lock(tf->detectionsMutex);
						detectionsCopy = tf->detections;
					}
					{
						std::lock_guard<std::mutex> lock(tf->inferenceFrameSizeMutex);
						frameWidth = tf->inferenceFrameWidth;
						frameHeight = tf->inferenceFrameHeight;
						cropX = tf->cropOffsetX;
						cropY = tf->cropOffsetY;
					}
					// 只在推理结果更新 (generation 变化) 或清空时同步检测,
					// 让 controller 感知真实检测新鲜度 (双机低检测帧率下输出衰减防振荡)
					{
						bool detsEmpty = detectionsCopy.empty();
						uint64_t curGen = tf->lastConsumedGeneration_;
						if (curGen != tf->lastControllerDetectionsGeneration_ ||
						    (detsEmpty && !tf->controllerDetectionsEmpty_)) {
							tf->lastControllerDetectionsGeneration_ = curGen;
							tf->controllerDetectionsEmpty_ = detsEmpty;
							tf->mouseController->setDetectionsWithFrameSize(detectionsCopy, frameWidth, frameHeight, cropX, cropY);
						}
					}
					// 检测年龄(采集→消费)才是目标位置真实滞后量；avgInferenceTimeMs 不含排队+帧间隔
					tf->mouseController->setInferenceTimeMs((float)tf->lastDetectionAgeMs);
					// 真实帧采集时间戳（曝光时间戳最佳可得值），供 DelayCompensator 使用
					tf->mouseController->setDetectionCaptureTime(tf->lastConsumedCaptureTime_);
					// 传递准星位置作为瞄准起点（后坐力补偿）
					if (tf->crosshairDetected) {
						tf->mouseController->setAimOrigin(tf->crosshairPixelX, tf->crosshairPixelY);
					} else {
						tf->mouseController->setAimOrigin(-1.0f, -1.0f);  // 无准星时用画面中心
					}
					delayCalibFrameToController();
					tf->mouseController->tick();
					delayCalibAfterTick();
				} else {
					const bool delayCalibWanted =
						tf->delayCalibToggleRequested.load(std::memory_order_acquire) ||
						tf->delayCalibActive.load(std::memory_order_acquire) ||
						tf->mouseController->isDelayCalibrationActive();
					if (delayCalibWanted) {
						applyConfigToController(delayCalibConfigIndex());
						delayCalibFrameToController();
						tf->mouseController->tick();
						delayCalibAfterTick();
					} else {
						MouseControllerConfig mcConfig;
						mcConfig.enableMouseControl = false;
						tf->mouseController->updateConfig(mcConfig);
						tf->mouseController->tick();
					}
				}
			} else {
				// 即使不在推理，也要确保自动扳机被释放
				const bool delayCalibWanted =
					tf->delayCalibToggleRequested.load(std::memory_order_acquire) ||
					tf->delayCalibActive.load(std::memory_order_acquire) ||
					tf->mouseController->isDelayCalibrationActive();
				if (delayCalibWanted) {
					applyConfigToController(delayCalibConfigIndex());
					delayCalibFrameToController();
					tf->mouseController->tick();
					delayCalibAfterTick();
				} else {
					MouseControllerConfig mcConfig;
					mcConfig.enableMouseControl = false;
					tf->mouseController->updateConfig(mcConfig);
					tf->mouseController->tick();
				}
			}
		}
	}
#endif
}

void yolo_detector_filter_video_render(void *data, gs_effect_t *_effect)
{
	UNUSED_PARAMETER(_effect);

	auto *ptr = static_cast<std::shared_ptr<yolo_detector_filter> *>(data);
	if (!ptr) {
		return;
	}

	std::shared_ptr<yolo_detector_filter> tf = *ptr;
	if (!tf || tf->isDisabled) {
		if (tf && tf->source) {
			obs_source_skip_video_filter(tf->source);
		}
		return;
	}

	// UDP 直收模式: 画面由 UDP 解码回调注入推理队列 (绕过 OBS 渲染管线),
	// 这里跳过 OBS 场景输出, 不捕获 target 帧, 推理完全由 UDP 帧驱动。
	if (tf->udpEnabled && tf->udpReceiver && tf->udpReceiver->isRunning()) {
		if (tf->source) {
			obs_source_skip_video_filter(tf->source);
		}
		return;
	}

	// NDI 直收模式: 同上, 画面由 NDI 接收线程驱动。
	if (tf->ndiEnabled && tf->ndiReceiver && tf->ndiReceiver->isRunning()) {
		if (tf->source) {
			obs_source_skip_video_filter(tf->source);
		}
		return;
	}

	obs_source_t *target = obs_filter_get_target(tf->source);
	if (!target) {
		if (tf->source) {
			obs_source_skip_video_filter(tf->source);
		}
		return;
	}

	uint32_t width = obs_source_get_base_width(target);
	uint32_t height = obs_source_get_base_height(target);

	if (width == 0 || height == 0) {
		if (tf->source) {
			obs_source_skip_video_filter(tf->source);
		}
		return;
	}

		// Align capture with inference interval: skip stage/map on non-infer frames
		// when capture is only needed for inference (saves GPU→CPU cost under low FPS)
		bool needInferCapture = tf->isInferencing;
		if (needInferCapture) {
			int interval = tf->inferenceIntervalFrames <= 0 ? 1 : tf->inferenceIntervalFrames;
			int c = tf->renderCaptureCounter.fetch_add(1, std::memory_order_relaxed);
			if ((c % interval) != 0) {
				needInferCapture = false;
			}
		}
		bool needCapture = tf->showFloatingWindow || needInferCapture ||
				   tf->delayCalibActive.load(std::memory_order_acquire)
	#ifdef _WIN32
			|| tf->crosshairConfig.enabled
	#endif
			;

	// 捕获原始帧（用于推理、悬浮窗和标签显示）
	cv::Mat originalImage;
	int originalWidth = width;
	int originalHeight = height;
	int cropOffsetX = 0;
	int cropOffsetY = 0;
	
	if (needCapture) {
		obs_enter_graphics();
		gs_texrender_reset(tf->texrender);
		if (gs_texrender_begin(tf->texrender, width, height)) {
			struct vec4 background;
			vec4_zero(&background);
			gs_clear(GS_CLEAR_COLOR, &background, 0.0f, 0);
			gs_ortho(0.0f, (float)width, 0.0f, (float)height, -100.0f, 100.0f);
			gs_blend_state_push();
			gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
			// captureTime：OBS 滤镜层拿不到传感器曝光时间戳，这里取“采样源绘制开始”的
			// 单调时钟时刻（尽可能贴近采集，而不是推理完成或回读到内存的时刻）。
			const auto frameCaptureTime = std::chrono::steady_clock::now();
			obs_source_video_render(target);
			gs_blend_state_pop();
			gs_texrender_end(tf->texrender);

gs_texture_t *tex = gs_texrender_get_texture(tf->texrender);
				if (tex) {
					// 计算裁切区域信息（GPU 直通与 CPU 回读路径共用）
					int frameCropX = 0, frameCropY = 0;
					int frameCropWidth = static_cast<int>(width), frameCropHeight = static_cast<int>(height);
					if (tf->useRegion) {
						frameCropX = std::max(0, tf->regionX);
						frameCropY = std::max(0, tf->regionY);
						frameCropWidth = std::min(tf->regionWidth, static_cast<int>(width) - frameCropX);
						frameCropHeight = std::min(tf->regionHeight, static_cast<int>(height) - frameCropY);
						if (frameCropWidth <= 0 || frameCropHeight <= 0) {
							frameCropX = 0;
							frameCropY = 0;
							frameCropWidth = width;
							frameCropHeight = height;
						}
					}

					bool trtDirectDone = false;
#ifdef _WIN32
					// 直接 GPU 纹理推理：在 obs_enter_graphics 内对 texrender 的
					// ID3D11Texture2D 做 CUDA interop + TensorRT，零 CPU 读回。
					if (needInferCapture && tf->useGpuTextureInference) {
						std::shared_ptr<IYoloModel> modelSnap;
						{
							std::lock_guard<std::mutex> lk(tf->yoloModelMutex);
							modelSnap = tf->yoloModel;
						}
						if (modelSnap && modelSnap->isGpuTextureSupported()) {
							gs_flush();
							InferenceLatency lat;
							auto directDets = modelSnap->inferenceFromTexture(
								gs_texture_get_obj(tex),
								frameCropX, frameCropY, frameCropWidth, frameCropHeight,
								static_cast<int>(width), static_cast<int>(height), &lat);
							if (lat.isGpuPath) {
								publishTrtDirectResult(tf.get(), std::move(directDets),
									static_cast<int>(width), static_cast<int>(height),
									frameCropX, frameCropY, frameCropWidth, frameCropHeight,
									lat.totalMs, frameCaptureTime);
								trtDirectDone = true;
								if (!tf->trtDirectFirstLogged) {
									tf->trtDirectFirstLogged = true;
									obs_log(LOG_INFO,
										"[YOLO Filter] Direct TRT texture inference active: first frame total=%.3fms (gpu+preprocess)=%.3fms post=%.3fms crop=%dx%d",
										lat.totalMs, lat.inferenceMs, lat.postprocessMs,
										frameCropWidth, frameCropHeight);
								}
								tf->trtDirectLatencySamples.push_back(lat.totalMs);
								if (tf->trtDirectLatencySamples.size() >= 120) {
									auto v = tf->trtDirectLatencySamples;
									std::sort(v.begin(), v.end());
									double sum = 0.0;
									for (double x : v) sum += x;
									auto pct = [&](double p) {
										size_t idx = static_cast<size_t>(p * (v.size() - 1));
										return v[idx];
									};
									obs_log(LOG_INFO,
										"[YOLO Filter] Direct TRT texture infer %zu frames: avg=%.3fms p50=%.3f p95=%.3f p99=%.3f min=%.3f max=%.3f",
										v.size(), sum / static_cast<double>(v.size()),
										pct(0.50), pct(0.95), pct(0.99), v.front(), v.back());
									tf->trtDirectLatencySamples.clear();
								}
							} else {
								tf->trtDirectFailures.fetch_add(1, std::memory_order_relaxed);
								obs_log(LOG_WARNING,
									"[YOLO Filter] Direct GPU texture inference failed; falling back to frame path");
							}
						}
					}
#endif
					bool needCpuFrame = true;
#ifdef _WIN32
					needCpuFrame = !trtDirectDone || tf->showFloatingWindow || tf->crosshairConfig.enabled ||
						       tf->delayCalibActive.load(std::memory_order_acquire);
#endif
					if (needCpuFrame) {
					if (!tf->stagesurface || 
					    gs_stagesurface_get_width(tf->stagesurface) != width || 
					    gs_stagesurface_get_height(tf->stagesurface) != height) {
					if (tf->stagesurface) {
						gs_stagesurface_destroy(tf->stagesurface);
					}
					tf->stagesurface = gs_stagesurface_create(width, height, GS_BGRA);
				}
				if (tf->stagesurface) {
					gs_stage_texture(tf->stagesurface, tex);
					uint8_t *video_data;
					uint32_t linesize;
					if (gs_stagesurface_map(tf->stagesurface, &video_data, &linesize)) {
						// 直接使用映射数据，避免克隆
						cv::Mat temp(height, width, CV_8UC4, video_data, linesize);
// === 四缓冲区无锁帧提交 ===
							if (!trtDirectDone) {
							publishFrameToInference(tf.get(), temp, width, height,
									       frameCropX, frameCropY,
									       frameCropWidth, frameCropHeight,
									       frameCaptureTime);
							}
						
						// 只在悬浮窗开启时才克隆裁切后的区域
						if (tf->showFloatingWindow) {
							int cropWidth = tf->floatingWindowWidth;
							int cropHeight = tf->floatingWindowHeight;
							int centerX = temp.cols / 2;
							int centerY = temp.rows / 2;
							cropOffsetX = std::max(0, centerX - cropWidth / 2);
							cropOffsetY = std::max(0, centerY - cropHeight / 2);
							int actualCropWidth = std::min(cropWidth, temp.cols - cropOffsetX);
							int actualCropHeight = std::min(cropHeight, temp.rows - cropOffsetY);
							
							if (actualCropWidth > 0 && actualCropHeight > 0) {
								temp(cv::Rect(cropOffsetX, cropOffsetY, actualCropWidth, actualCropHeight)).copyTo(tf->floatingCaptureBuf);
								originalImage = tf->floatingCaptureBuf;
							}
						}

						// 准星检测帧捕获：只裁切中心区域（准星始终在屏幕中心附近），大幅减少处理面积
						if (tf->crosshairConfig.enabled) {
							// 搜索半径：配置值或自动（帧宽1/6）
							int searchRadius = tf->crosshairConfig.searchRadius > 0
								? tf->crosshairConfig.searchRadius
								: temp.cols / 6;
							int centerX = temp.cols / 2;
							int centerY = temp.rows / 2;
							int x0 = std::max(0, centerX - searchRadius);
							int y0 = std::max(0, centerY - searchRadius);
							int x1 = std::min(temp.cols, centerX + searchRadius);
							int y1 = std::min(temp.rows, centerY + searchRadius);

							std::lock_guard<std::mutex> chLock(tf->crosshairFrameMutex);
							cv::cvtColor(temp(cv::Rect(x0, y0, x1 - x0, y1 - y0)), tf->crosshairFrameBuf, cv::COLOR_BGRA2BGR);
							tf->crosshairCropOffsetX = x0;
							tf->crosshairCropOffsetY = y0;
						}
						// 云台视觉伺服 GmcProbe 标定帧：完整源画面（紧凑 3 通道 BGR），不使用检测裁剪区
						if (tf->delayCalibActive.load(std::memory_order_acquire)) {
							cv::Mat calibBgr;
							cv::cvtColor(temp, calibBgr, cv::COLOR_BGRA2BGR);
							std::lock_guard<std::mutex> lk(tf->delayCalibFrameMutex);
							tf->delayCalibFrameBgr = std::move(calibBgr);
							tf->delayCalibCaptureTime = frameCaptureTime;
							tf->delayCalibFrameSeq++;
						}
						
// GPU texture path: BGRA → letterbox float CHW (render thread), for DML/CUDA/TRT
									if (!trtDirectDone && tf->useGpuTextureInference && tf->yoloModel &&
									    tf->yoloModel->isDmlTextureSupported()) {
										int dstW = tf->yoloModel->getInputWidth();
										int dstH = tf->yoloModel->getInputHeight();
										if (dstW <= 0) dstW = (tf->inputResolution > 0) ? tf->inputResolution : 640;
										if (dstH <= 0) dstH = dstW;
										int dmlCropX = 0, dmlCropY = 0;
										int dmlCropW = static_cast<int>(width);
										int dmlCropH = static_cast<int>(height);
										if (tf->useRegion) {
											dmlCropX = std::max(0, tf->regionX);
											dmlCropY = std::max(0, tf->regionY);
											dmlCropW = std::min(tf->regionWidth, static_cast<int>(width) - dmlCropX);
											dmlCropH = std::min(tf->regionHeight, static_cast<int>(height) - dmlCropY);
											if (dmlCropW <= 0 || dmlCropH <= 0) {
												dmlCropX = 0; dmlCropY = 0;
												dmlCropW = static_cast<int>(width);
												dmlCropH = static_cast<int>(height);
											}
										}
										const uint8_t* srcPtr = video_data + dmlCropY * static_cast<int>(linesize) + dmlCropX * 4;
										int widx = tf->dmlWriteIdx.load(std::memory_order_relaxed) & 1;
										DmlPreprocessedFrame& tmpFrame = tf->dmlPreprocessedFrames[widx];
										if (tf->dmlPreprocessor.preprocessFromBgra(
											srcPtr, dmlCropW, dmlCropH,
											static_cast<int>(linesize), dstW, dstH, tmpFrame)) {
											tmpFrame.srcWidth = dmlCropW;
											tmpFrame.srcHeight = dmlCropH;
											tmpFrame.cropX = dmlCropX;
											tmpFrame.cropY = dmlCropY;
											tmpFrame.fullWidth = static_cast<int>(width);
											tmpFrame.fullHeight = static_cast<int>(height);
											tmpFrame.timestamp = std::chrono::duration_cast<std::chrono::milliseconds>(
												frameCaptureTime.time_since_epoch()).count();
											tf->dmlReadyIdx.store(widx, std::memory_order_release);
											tf->dmlWriteIdx.store(widx ^ 1, std::memory_order_relaxed);
										}
									}
						gs_stagesurface_unmap(tf->stagesurface);
					}
				}
					} // if (needCpuFrame)
			}
		}
		obs_leave_graphics();
	}

	// 开始滤镜处理 - 确保源画面绝对正常！
	if (!obs_source_process_filter_begin(tf->source, GS_RGBA, OBS_ALLOW_DIRECT_RENDERING)) {
		if (tf->source) {
			obs_source_skip_video_filter(tf->source);
		}
		return;
	}

	gs_blend_state_push();
	gs_reset_blend_state();

	// 渲染源画面
	obs_source_process_filter_end(tf->source, obs_get_base_effect(OBS_EFFECT_DEFAULT), width, height);

	// 在源画面上渲染检测框和FOV
	if (tf->showDetectionResults) {
		renderDetectionBoxes(tf.get(), width, height);
	}
	// 渲染卡尔曼预测位置（虚线青色框）
	renderKalmanPredictions(tf.get(), width, height);
	// 渲染卡尔曼多帧预测轨迹（黄色轨迹线）
	renderKalmanTrajectories(tf.get(), width, height);
	if (tf->showFOV) {
		renderFOV(tf.get(), width, height);
	}
	if (tf->useRegion) {
		renderRegion(tf.get(), width, height);
	}
#ifdef _WIN32
	// 渲染准星搜索半径（橙色圆圈）
	if (tf->crosshairConfig.enabled) {
		gs_effect_t *solid = tf->solidEffect;
		gs_technique_t *tech = gs_effect_get_technique(solid, "Solid");
		gs_eparam_t *colorParam = gs_effect_get_param_by_name(solid, "color");

		int searchRadius = tf->crosshairConfig.searchRadius > 0
			? tf->crosshairConfig.searchRadius
			: static_cast<int>(width) / 6;
		float cx = width / 2.0f;
		float cy = height / 2.0f;
		float r = static_cast<float>(searchRadius);

		struct vec4 color;
		vec4_set(&color, 1.0f, 0.5f, 0.0f, 0.8f); // 橙色

		gs_technique_begin(tech);
		gs_technique_begin_pass(tech, 0);
		gs_effect_set_vec4(colorParam, &color);

		// 渲染圆圈
		const int circleSegments = 64;
		gs_render_start(true);
		for (int i = 0; i <= circleSegments; ++i) {
			float angle = 2.0f * 3.1415926f * static_cast<float>(i) / static_cast<float>(circleSegments);
			float x = cx + r * cosf(angle);
			float y = cy + r * sinf(angle);
			gs_vertex2f(x, y);
		}
		gs_render_stop(GS_LINESTRIP);

		gs_technique_end_pass(tech);
		gs_technique_end(tech);
	}
#endif

	gs_blend_state_pop();

#ifdef _WIN32
	// 更新浮动窗口
	if (tf->showFloatingWindow && !originalImage.empty()) {
		// originalImage 已经是裁切后的区域，直接使用
		cv::Mat& croppedFrame = originalImage;

		size_t detectionCount = 0;
		std::vector<Detection> detectionsCopy;
		{
			std::lock_guard<std::mutex> lock(tf->detectionsMutex);
			detectionCount = tf->detections.size();
			detectionsCopy = tf->detections;
		}

		if (tf->showBBox) {
			int lineWidth = tf->bboxLineWidth;
			float r = ((tf->bboxColor >> 16) & 0xFF) / 255.0f;
			float g = ((tf->bboxColor >> 8) & 0xFF) / 255.0f;
			float b = (tf->bboxColor & 0xFF) / 255.0f;
			cv::Scalar bboxColor(b * 255, g * 255, r * 255, 255);

			for (const auto& det : detectionsCopy) {
				// 坐标转换：从原始帧坐标到裁切区域坐标
				int x = static_cast<int>(det.x * originalWidth) - cropOffsetX;
				int y = static_cast<int>(det.y * originalHeight) - cropOffsetY;
				int w = static_cast<int>(det.width * originalWidth);
				int h = static_cast<int>(det.height * originalHeight);
				
				if (x + w >= 0 && y + h >= 0 && x < croppedFrame.cols && y < croppedFrame.rows) {
					cv::rectangle(croppedFrame, 
						cv::Point(x, y), 
						cv::Point(x + w, y + h), 
						bboxColor, 
						lineWidth);
					
					// 绘制trackId
					if (tf->showTrackIdInFloatingWindow) {
						std::string idText = "ID:" + std::to_string(det.trackId);
						int baseline = 0;
						double fontScale = 0.5;
						int thickness = 1;
						cv::Size textSize = cv::getTextSize(idText, cv::FONT_HERSHEY_SIMPLEX, fontScale, thickness, &baseline);
						cv::Point textOrg(x, y - 5);
						if (textOrg.y < textSize.height) {
							textOrg.y = y + textSize.height + 5;
						}
						cv::putText(croppedFrame, idText, textOrg,
							cv::FONT_HERSHEY_SIMPLEX, fontScale, bboxColor, thickness);
					}
				}
			}
		}

		// 如果需要显示 FOV
		if (tf->showFOV) {
			// FOV中心在裁切区域的中心
			float fovCenterX = croppedFrame.cols / 2.0f;
			float fovCenterY = croppedFrame.rows / 2.0f;
			// 使用动态FOV半径（如果启用）
			float fovRadius = tf->useDynamicFOV ? tf->currentFovRadius : static_cast<float>(tf->fovRadius);
			float crossLineLength = static_cast<float>(tf->fovCrossLineScale);
			
			float r = ((tf->fovColor >> 16) & 0xFF) / 255.0f;
			float g = ((tf->fovColor >> 8) & 0xFF) / 255.0f;
			float b = (tf->fovColor & 0xFF) / 255.0f;
			cv::Scalar fovColor(b * 255, g * 255, r * 255, 255);

			if (tf->showFOVCross) {
				cv::line(croppedFrame, 
					cv::Point(static_cast<int>(fovCenterX - crossLineLength), static_cast<int>(fovCenterY)),
					cv::Point(static_cast<int>(fovCenterX + crossLineLength), static_cast<int>(fovCenterY)),
					fovColor, tf->fovCrossLineThickness);
				cv::line(croppedFrame, 
					cv::Point(static_cast<int>(fovCenterX), static_cast<int>(fovCenterY - crossLineLength)),
					cv::Point(static_cast<int>(fovCenterX), static_cast<int>(fovCenterY + crossLineLength)),
					fovColor, tf->fovCrossLineThickness);
			}

			if (tf->showFOVCircle) {
				cv::circle(croppedFrame, 
					cv::Point(static_cast<int>(fovCenterX), static_cast<int>(fovCenterY)),
					static_cast<int>(fovRadius),
					fovColor, tf->fovCircleThickness);
			}
		}

		// 绘制从中心点到目标的连接线
		cv::Point centerPoint(croppedFrame.cols / 2, croppedFrame.rows / 2);
		
		// 使用绿色绘制连接线
		cv::Scalar lineColor(0, 255, 0, 255);
		int lineThickness = 1;
		
		for (const auto& det : detectionsCopy) {
			// 坐标转换：从原始帧坐标到裁切区域坐标
			int targetX = static_cast<int>(det.centerX * originalWidth) - cropOffsetX;
			int targetY = static_cast<int>(det.centerY * originalHeight) - cropOffsetY;
			cv::Point targetPoint(targetX, targetY);
			
			// 确保目标点在裁剪区域内
			if (targetX >= 0 && targetY >= 0 && targetX < croppedFrame.cols && targetY < croppedFrame.rows) {
				// 绘制从中心点到目标的连接线
				cv::line(croppedFrame, centerPoint, targetPoint, lineColor, lineThickness);
			}
		}

		// 如果需要显示标签和置信度，就在 croppedFrame 上绘制
		if (tf->showLabel || tf->showConfidence) {
			int fontFace = cv::FONT_HERSHEY_SIMPLEX;
			double fontScale = tf->labelFontScale;
			int thickness = 2;
			int baseline = 0;
			
			for (const auto& det : detectionsCopy) {
				// 坐标转换：从原始帧坐标到裁切区域坐标
				int x = static_cast<int>(det.x * originalWidth) - cropOffsetX;
				int y = static_cast<int>(det.y * originalHeight) - cropOffsetY;
				
				// 确保在裁剪区域内（包括文本绘制位置）
				int textY = y - 5;
				if (x >= 0 && textY >= 0 && x < croppedFrame.cols && y < croppedFrame.rows) {
					// 构建标签文本
					char labelText[64];
					snprintf(labelText, sizeof(labelText), "%d: %.2f", det.classId, det.confidence);
					
					// 只绘制文本，不绘制黑色背景
					cv::Point textOrg(x, textY);
					cv::putText(croppedFrame, labelText, 
						textOrg,
						fontFace, fontScale, 
						cv::Scalar(0, 255, 0, 255), 
						thickness);
				}
			}
		}

		// 绘制 FPS 和检测数量信息（无背景）
		int fontFace = cv::FONT_HERSHEY_SIMPLEX;
		double fontScale = 0.6;
		int thickness = 2;
		int baseline = 0;

		char fpsText[64];
		snprintf(fpsText, sizeof(fpsText), "FPS: %.0f", tf->currentFps);
		cv::Size fpsSize = cv::getTextSize(fpsText, fontFace, fontScale, thickness, &baseline);

		char detText[64];
		snprintf(detText, sizeof(detText), "Detected: %zu", detectionCount);
		cv::Size detSize = cv::getTextSize(detText, fontFace, fontScale, thickness, &baseline);

		cv::putText(croppedFrame, fpsText,
			cv::Point(10, 10 + fpsSize.height),
			fontFace, fontScale, cv::Scalar(0, 255, 0), thickness);

		cv::putText(croppedFrame, detText,
			cv::Point(10, 10 + fpsSize.height + detSize.height + 10),
			fontFace, fontScale, cv::Scalar(0, 255, 255), thickness);

		// 准星检测可视化
		if (tf->crosshairConfig.enabled) {
			// 颜色隔离视图：直接在悬浮窗图像上做HSV分割
			if (tf->crosshairConfig.colorIsolationView) {
				cv::Mat bgrCropped;
				cv::cvtColor(croppedFrame, bgrCropped, cv::COLOR_BGRA2BGR);
				cv::Mat hsvCropped;
				cv::cvtColor(bgrCropped, hsvCropped, cv::COLOR_BGR2HSV);
				cv::Scalar lower(tf->crosshairConfig.hMin, tf->crosshairConfig.sMin, tf->crosshairConfig.vMin);
				cv::Scalar upper(tf->crosshairConfig.hMax, tf->crosshairConfig.sMax, tf->crosshairConfig.vMax);
				cv::Mat mask;
				cv::inRange(hsvCropped, lower, upper, mask);
				
				// 形态学处理（和实际检测保持一致）
				if (tf->crosshairConfig.erodeIterations > 0 && tf->crosshairConfig.morphKernelSize > 0) {
					cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE,
						cv::Size(tf->crosshairConfig.morphKernelSize, tf->crosshairConfig.morphKernelSize));
					cv::erode(mask, mask, kernel, cv::Point(-1, -1), tf->crosshairConfig.erodeIterations);
				}
				if (tf->crosshairConfig.dilateIterations > 0 && tf->crosshairConfig.morphKernelSize > 0) {
					cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE,
						cv::Size(tf->crosshairConfig.morphKernelSize, tf->crosshairConfig.morphKernelSize));
					cv::dilate(mask, mask, kernel, cv::Point(-1, -1), tf->crosshairConfig.dilateIterations);
				}
				
				cv::Mat invMask;
				cv::bitwise_not(mask, invMask);
				croppedFrame.setTo(cv::Scalar(0, 0, 0, 255), invMask);
			}
			// 调试掩码：直接在悬浮窗图像上做HSV分割
			else if (tf->crosshairConfig.showDebugMask) {
				cv::Mat bgrCropped;
				cv::cvtColor(croppedFrame, bgrCropped, cv::COLOR_BGRA2BGR);
				cv::Mat hsvCropped;
				cv::cvtColor(bgrCropped, hsvCropped, cv::COLOR_BGR2HSV);
				cv::Scalar lower(tf->crosshairConfig.hMin, tf->crosshairConfig.sMin, tf->crosshairConfig.vMin);
				cv::Scalar upper(tf->crosshairConfig.hMax, tf->crosshairConfig.sMax, tf->crosshairConfig.vMax);
				cv::Mat mask;
				cv::inRange(hsvCropped, lower, upper, mask);
				// 形态学处理和准星检测保持一致
				if (tf->crosshairConfig.erodeIterations > 0 && tf->crosshairConfig.morphKernelSize > 0) {
					cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE,
						cv::Size(tf->crosshairConfig.morphKernelSize, tf->crosshairConfig.morphKernelSize));
					cv::erode(mask, mask, kernel, cv::Point(-1, -1), tf->crosshairConfig.erodeIterations);
				}
				if (tf->crosshairConfig.dilateIterations > 0 && tf->crosshairConfig.morphKernelSize > 0) {
					cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE,
						cv::Size(tf->crosshairConfig.morphKernelSize, tf->crosshairConfig.morphKernelSize));
					cv::dilate(mask, mask, kernel, cv::Point(-1, -1), tf->crosshairConfig.dilateIterations);
				}
				// 半透明叠加
				cv::cvtColor(mask, mask, cv::COLOR_GRAY2BGRA);
				cv::addWeighted(croppedFrame, 0.5, mask, 0.5, 0, croppedFrame);
			}
		}

		// 准星检测：绘制准星位置（紫色十字标注）
		if (tf->crosshairConfig.enabled && tf->crosshairDetected) {
			cv::Scalar crosshairColor(255, 0, 255, 255); // 紫色(BGRA)
			// crosshairPixelX/Y 是相对于完整帧的像素坐标，需转换到裁切后坐标
			int cx = static_cast<int>(tf->crosshairPixelX) - cropOffsetX;
			int cy = static_cast<int>(tf->crosshairPixelY) - cropOffsetY;
			if (cx >= 0 && cx < croppedFrame.cols && cy >= 0 && cy < croppedFrame.rows) {
				// 绘制十字准星标记
				int armLen = 12;
				cv::line(croppedFrame, cv::Point(cx - armLen, cy), cv::Point(cx + armLen, cy), crosshairColor, 2);
				cv::line(croppedFrame, cv::Point(cx, cy - armLen), cv::Point(cx, cy + armLen), crosshairColor, 2);
				cv::circle(croppedFrame, cv::Point(cx, cy), 6, crosshairColor, 1);
				cv::putText(croppedFrame, "CH", cv::Point(cx + 8, cy - 8),
					cv::FONT_HERSHEY_SIMPLEX, 0.4, crosshairColor, 1);
			}
		}

		// 如果裁切后的尺寸与悬浮窗尺寸不匹配，需要调整
		if (croppedFrame.cols != tf->floatingWindowWidth || croppedFrame.rows != tf->floatingWindowHeight) {
			cv::Mat resizedFrame;
			cv::resize(croppedFrame, resizedFrame, cv::Size(tf->floatingWindowWidth, tf->floatingWindowHeight));
			updateFloatingWindowFrame(tf.get(), resizedFrame);
		} else {
			updateFloatingWindowFrame(tf.get(), croppedFrame);
		}
		renderFloatingWindow(tf.get());

		if (tf->showPidDebugWindow && tf->pidDebugWindowHandle) {
			updatePidDebugWindow(tf.get());
		}
	}
#endif
}
