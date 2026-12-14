#pragma once

#include <opencv2/core.hpp>

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

/**
 * NDI 接收器(双机作战: 主机推画面 → 辅机插件直收)。
 *
 * 设计目标与 udp/UdpReceiver 一致: 完全绕过 OBS 渲染管线,
 * SDK 收到帧后直接转 BGRA 注入推理四缓冲队列, 把"画面到达检测器"的延迟压到最低。
 *
 * 与 UDP 方案的区别:
 *   - UDP: 主机用 FFmpeg 推 MPEG-TS(H.264), 需软解, 有压缩损失
 *   - NDI: 主机用 NDI Tools / obs-ndi 输出, 辅机 SDK 直收, 通常 UYVY 免解码拷贝
 *
 * 依赖: NDI SDK 头文件(Processing.NDI.Lib.h) + NDI Runtime DLL。
 * 采用 pimpl, 头文件不暴露任何 NDI 类型 —— 未安装 SDK 时本模块仍可编译,
 * start() 返回 false 并给出 lastError(), 插件其余功能不受影响。
 */
class NdiReceiver {
public:
	typedef std::function<void(const cv::Mat &bgraFrame)> FrameCallback;

	/** 编译期是否带 NDI 支持(CMake 选项 ENABLE_NDI)。false 时 UI 应提示不可用 */
	static bool isCompiledIn();

	/** 枚举当前网络上可见的 NDI 源名。未编译/无 Runtime 时返回空 */
	static std::vector<std::string> listSources();

	// 构造/析构必须在 .cpp 定义 —— pimpl 下 Impl 为不完整类型,
	// 若在此处 default, unique_ptr 析构会在 Impl 未定义处被实例化 (C2338)。
	NdiReceiver();
	~NdiReceiver();

	NdiReceiver(const NdiReceiver &) = delete;
	NdiReceiver &operator=(const NdiReceiver &) = delete;

	/**
	 * 启动接收线程。
	 * @param sourceName 源名(主机 NDI 输出名), 留空时自动连第一个发现的源
	 * @return 失败返回 false, 原因见 lastError()
	 */
	bool start(const std::string &sourceName, FrameCallback callback);
	void stop();
	bool isRunning() const;

	// 统计(供 UI 状态行显示)
	double fps() const;
	int frameWidth() const;
	int frameHeight() const;
	uint64_t receivedFrames() const;  // SDK 交付的视频帧数
	uint64_t droppedFrames() const;   // 队列溢出丢弃数
	double lastLatencyMs() const;     // 主机→本机 估计延迟(若源带时间戳)
	const std::string &lastError() const;
	/** 实际连上的源名(自动发现时可能不同于请求值) */
	const std::string &connectedSource() const;

private:
	void threadFunc(std::string sourceName);

	struct Impl;  // 隐藏 NDI SDK 细节
	std::unique_ptr<Impl> impl_;

	std::thread thread_;
	std::atomic<bool> running_{false};
	std::atomic<bool> stopRequested_{false};
	FrameCallback callback_;

	mutable std::mutex statsMutex_;
	std::string lastError_;
	std::string connectedSource_;
	double fps_ = 0.0;
	int width_ = 0;
	int height_ = 0;
	uint64_t receivedFrames_ = 0;
	uint64_t droppedFrames_ = 0;
	double lastLatencyMs_ = 0.0;
};
