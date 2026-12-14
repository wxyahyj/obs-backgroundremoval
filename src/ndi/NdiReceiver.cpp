#include "NdiReceiver.h"

#include <obs-module.h>

#include <chrono>
#include <cstring>

#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#endif

// ============================================================================
// NDI SDK 接入说明
// ----------------------------------------------------------------------------
// 本文件用 pimpl 把 NDI 类型全部关在 .cpp 内, 头文件保持干净 —— 未安装 SDK 时
// 整个模块仍可编译, 只是 start() 恒返回 false(功能降级, 不影响插件其余部分)。
//
// 启用方式:
//   1. 下载 NDI SDK (https://ndi.video/for-developers/ndi-sdk/, 免费注册)
//   2. 把 SDK 的 Include 目录加入编译:
//        cmake -DENABLE_NDI=ON -DNDI_SDK_DIR=<SDK根目录> ..
//   3. 目标机安装 NDI Runtime(Runtime 随 NDI Tools 一起装), 或把
//      Processing.NDI.Lib.x64.dll 放到 OBS 的 bin/64bit 目录
//
// 运行时不链接 .lib: 通过 NDIlib_v5_load() 从 DLL 动态取函数表,
// 与项目对 FFmpeg 的 DelayLoad 策略一致, 缺 DLL 时只禁用 NDI 功能。
// ============================================================================

#if defined(HAVE_NDI_SDK)
#include <Processing.NDI.Lib.h>
#include <Processing.NDI.Find.h>
#include <Processing.NDI.Recv.h>

// NDI Runtime 的 DLL 名(按优先级尝试)
static const char *k_ndiDllNames[] = {
	"Processing.NDI.Lib.x64.dll",
	"Processing.NDI.Lib.dll",
};

static HMODULE tryLoadNdiRuntime()
{
	// 1) 已在进程内(例如 obs-ndi 已加载)
	if (HMODULE h = GetModuleHandleA("Processing.NDI.Lib.x64.dll")) {
		return h;
	}
	// 2) 系统 PATH / OBS bin 目录
	for (const char *name : k_ndiDllNames) {
		if (HMODULE h = LoadLibraryA(name)) {
			return h;
		}
	}
	// 3) NDI_RUNTIME_DIR_V5 环境变量
	if (const char *dir = getenv("NDI_RUNTIME_DIR_V5")) {
		std::string p = std::string(dir) + "\\Processing.NDI.Lib.x64.dll";
		if (HMODULE h = LoadLibraryA(p.c_str())) {
			return h;
		}
	}
	return nullptr;
}
#endif

struct NdiReceiver::Impl {
#if defined(HAVE_NDI_SDK)
	HMODULE dll = nullptr;
	const NDIlib_v5 *lib = nullptr;
	NDIlib_recv_instance_t recv = nullptr;

	bool loadRuntime()
	{
		if (lib) {
			return true;
		}
		dll = tryLoadNdiRuntime();
		if (!dll) {
			return false;
		}
		// NDI SDK 的动态入口: 返回内部函数表指针
		typedef const NDIlib_v5 *(__cdecl * PFN_load)(void);
		auto pfnLoad = reinterpret_cast<PFN_load>(
			reinterpret_cast<void *>(GetProcAddress(dll, "NDIlib_v5_load")));
		if (!pfnLoad) {
			return false;
		}
		lib = pfnLoad();
		return lib != nullptr;
	}
#endif
};

bool NdiReceiver::isCompiledIn()
{
#if defined(HAVE_NDI_SDK)
	return true;
#else
	return false;
#endif
}

NdiReceiver::NdiReceiver() = default;

NdiReceiver::~NdiReceiver()
{
	stop();
}

void NdiReceiver::stop()
{
	stopRequested_.store(true, std::memory_order_release);
	if (thread_.joinable()) {
		thread_.join();
	}
	stopRequested_.store(false, std::memory_order_release);
	running_.store(false, std::memory_order_release);
}

bool NdiReceiver::isRunning() const
{
	return running_.load(std::memory_order_acquire);
}

std::vector<std::string> NdiReceiver::listSources()
{
	std::vector<std::string> out;
#if defined(HAVE_NDI_SDK)
	Impl tmp;
	if (!tmp.loadRuntime()) {
		return out;
	}
	NDIlib_find_create_t fc = {};
	fc.show_local_sources = true;
	fc.p_groups = nullptr;
	NDIlib_find_instance_t find = tmp.lib->find_create_v2(&fc);
	if (!find) {
		return out;
	}
	// 首次枚举需要等发现协议收敛, 1.5s 足够同网段双机互见
	tmp.lib->find_wait_for_sources(find, 1500);
	uint32_t count = 0;
	const NDIlib_source_t *srcs = tmp.lib->find_get_current_sources(find, &count);
	for (uint32_t i = 0; i < count; ++i) {
		if (srcs[i].p_ndi_name) {
			out.emplace_back(srcs[i].p_ndi_name);
		}
	}
	tmp.lib->find_destroy(find);
#else
	UNUSED_PARAMETER(out);
#endif
	return out;
}

bool NdiReceiver::start(const std::string &sourceName, FrameCallback callback)
{
	if (running_.load(std::memory_order_acquire)) {
		return true;
	}

#if !defined(HAVE_NDI_SDK)
	{
		std::lock_guard<std::mutex> lk(statsMutex_);
		lastError_ = "本版本未编译 NDI 支持 (需 -DENABLE_NDI=ON 并提供 NDI SDK)";
	}
	UNUSED_PARAMETER(sourceName);
	UNUSED_PARAMETER(callback);
	return false;
#else
	impl_ = std::make_unique<Impl>();
	if (!impl_->loadRuntime()) {
		std::lock_guard<std::mutex> lk(statsMutex_);
		lastError_ = "未找到 NDI Runtime (Processing.NDI.Lib.x64.dll)。"
			     "请安装 NDI Tools 或把 DLL 放到 OBS bin/64bit 目录";
		return false;
	}

	callback_ = std::move(callback);
	stopRequested_.store(false, std::memory_order_release);
	running_.store(true, std::memory_order_release);
	thread_ = std::thread(&NdiReceiver::threadFunc, this, sourceName);
	return true;
#endif
}

void NdiReceiver::threadFunc(std::string sourceName)
{
#if defined(HAVE_NDI_SDK)
	const NDIlib_v5 *lib = impl_->lib;
	if (!lib) {
		running_.store(false, std::memory_order_release);
		return;
	}

	// ---- 发现源 ----
	// 指定了名字就按名字连(NdiReceiver 的 source_to_connect_to 用 p_ndi_name);
	// 留空则自动取第一个可见源。
	std::string resolvedName = sourceName;
	if (resolvedName.empty()) {
		NDIlib_find_create_t fc = {};
		fc.show_local_sources = true;
		NDIlib_find_instance_t find = lib->find_create_v2(&fc);
		if (find) {
			lib->find_wait_for_sources(find, 3000);
			uint32_t n = 0;
			const NDIlib_source_t *s = lib->find_get_current_sources(find, &n);
			if (n > 0 && s[0].p_ndi_name) {
				resolvedName = s[0].p_ndi_name;
			}
			lib->find_destroy(find);
		}
		if (resolvedName.empty()) {
			std::lock_guard<std::mutex> lk(statsMutex_);
			lastError_ = "未发现任何 NDI 源。确认主机已开启 NDI 输出且同网段";
			running_.store(false, std::memory_order_release);
			return;
		}
	}

	// ---- 建接收器 ----
	// 关键: 直接请求 BGRA, 省掉 UYVY→RGB 的转换开销(延迟敏感)
	NDIlib_recv_create_v3_t rc = {};
	NDIlib_source_t src = {};
	src.p_ndi_name = resolvedName.c_str();
	src.p_url_address = nullptr;
	rc.source_to_connect_to = src;
	rc.color_format = NDIlib_recv_color_format_BGRX_BGRA;
	rc.bandwidth = NDIlib_recv_bandwidth_highest;  // 双机局域网, 画质/延迟优先
	rc.allow_video_fields = false;                 // 不做场拆分, 降低延迟
	rc.p_ndi_recv_name = "obs-yolo-aim";

	impl_->recv = lib->recv_create_v3(&rc);
	if (!impl_->recv) {
		std::lock_guard<std::mutex> lk(statsMutex_);
		lastError_ = "NDI 接收器创建失败: " + resolvedName;
		running_.store(false, std::memory_order_release);
		return;
	}

	{
		std::lock_guard<std::mutex> lk(statsMutex_);
		connectedSource_ = resolvedName;
		lastError_.clear();
	}
	obs_log(LOG_INFO, "[NDI] 已连接源: %s", resolvedName.c_str());

	// ---- 收帧循环 ----
	uint64_t framesInWindow = 0;
	auto windowStart = std::chrono::steady_clock::now();
	bool loggedFirstFrame = false;

	while (!stopRequested_.load(std::memory_order_acquire)) {
		NDIlib_video_frame_v2_t vf = {};
		NDIlib_audio_frame_v3_t af = {};
		NDIlib_metadata_frame_t mf = {};

		// 100ms 超时: 兼顾退出响应与空转开销
		NDIlib_recv_type_t t = lib->recv_capture_v3(impl_->recv, &vf, &af, &mf, 100);

		if (t == NDIlib_frame_type_video) {
			const int w = vf.xres;
			const int h = vf.yres;
			if (w > 0 && h > 0 && vf.p_data) {
				// NDI 的 line_stride 可能 > w*4, 必须按行拷贝
				cv::Mat bgra(h, w, CV_8UC4);
				const int srcStride = vf.line_stride_in_bytes;
				const int dstStride = static_cast<int>(bgra.step);
				if (srcStride == dstStride) {
					std::memcpy(bgra.data, vf.p_data,
						    static_cast<size_t>(h) * dstStride);
				} else {
					for (int y = 0; y < h; ++y) {
						std::memcpy(bgra.ptr(y),
							    vf.p_data + static_cast<size_t>(y) * srcStride,
							    static_cast<size_t>(w) * 4);
					}
				}

				if (!loggedFirstFrame) {
					loggedFirstFrame = true;
					obs_log(LOG_INFO,
						"[NDI] 首帧到达: %dx%d stride=%d fourcc=%d",
						w, h, srcStride, static_cast<int>(vf.FourCC));
				}

				if (callback_) {
					callback_(bgra);
				}

				{
					std::lock_guard<std::mutex> lk(statsMutex_);
					width_ = w;
					height_ = h;
					receivedFrames_++;
					// NDI 自带时间戳(100ns 单位), 可估算端到端延迟
					if (vf.timestamp != NDIlib_recv_timestamp_undefined) {
						const double recvMs =
							std::chrono::duration<double, std::milli>(
								std::chrono::steady_clock::now().time_since_epoch())
								.count();
						lastLatencyMs_ = recvMs - static_cast<double>(vf.timestamp) / 10000.0;
					}
				}
				framesInWindow++;
			}
			lib->recv_free_video_v2(impl_->recv, &vf);
		} else if (t == NDIlib_frame_type_error) {
			std::lock_guard<std::mutex> lk(statsMutex_);
			lastError_ = "NDI 连接中断(源离线或网络中断)";
			break;
		}

		// 每秒刷新一次 fps
		auto now = std::chrono::steady_clock::now();
		double elapsed = std::chrono::duration<double>(now - windowStart).count();
		if (elapsed >= 1.0) {
			std::lock_guard<std::mutex> lk(statsMutex_);
			fps_ = framesInWindow / elapsed;
			framesInWindow = 0;
			windowStart = now;
		}
	}

	if (impl_->recv) {
		lib->recv_destroy(impl_->recv);
		impl_->recv = nullptr;
	}
	obs_log(LOG_INFO, "[NDI] 接收线程退出");
	running_.store(false, std::memory_order_release);
#else
	UNUSED_PARAMETER(sourceName);
	running_.store(false, std::memory_order_release);
#endif
}

// ---- 统计访问器 ----
double NdiReceiver::fps() const
{
	std::lock_guard<std::mutex> lk(statsMutex_);
	return fps_;
}
int NdiReceiver::frameWidth() const
{
	std::lock_guard<std::mutex> lk(statsMutex_);
	return width_;
}
int NdiReceiver::frameHeight() const
{
	std::lock_guard<std::mutex> lk(statsMutex_);
	return height_;
}
uint64_t NdiReceiver::receivedFrames() const
{
	std::lock_guard<std::mutex> lk(statsMutex_);
	return receivedFrames_;
}
uint64_t NdiReceiver::droppedFrames() const
{
	std::lock_guard<std::mutex> lk(statsMutex_);
	return droppedFrames_;
}
double NdiReceiver::lastLatencyMs() const
{
	std::lock_guard<std::mutex> lk(statsMutex_);
	return lastLatencyMs_;
}
const std::string &NdiReceiver::lastError() const
{
	std::lock_guard<std::mutex> lk(statsMutex_);
	return lastError_;
}
const std::string &NdiReceiver::connectedSource() const
{
	std::lock_guard<std::mutex> lk(statsMutex_);
	return connectedSource_;
}
