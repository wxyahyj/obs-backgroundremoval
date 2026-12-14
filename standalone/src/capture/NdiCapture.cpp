#include "NdiCapture.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#endif

#if defined(HAVE_NDI_SDK)
#include <Processing.NDI.Lib.h>
#include <Processing.NDI.Find.h>
#include <Processing.NDI.Recv.h>
#endif

namespace ya {

// ============================================================================
// Impl: NDI SDK 状态 + 最新帧槽位
// ============================================================================
struct NdiCapture::Impl {
#if defined(HAVE_NDI_SDK)
    HMODULE dll = nullptr;
    const NDIlib_v5* lib = nullptr;
    NDIlib_recv_instance_t recv = nullptr;

    bool load_runtime()
    {
        if (lib) return true;
        // 1) 已在进程内(例如别的插件加载过)
        dll = GetModuleHandleA("Processing.NDI.Lib.x64.dll");
        if (!dll) dll = LoadLibraryA("Processing.NDI.Lib.x64.dll");
        if (!dll) dll = LoadLibraryA("Processing.NDI.Lib.dll");
        if (!dll) {
            if (const char* dir = getenv("NDI_RUNTIME_DIR_V5")) {
                std::string p = std::string(dir) + "\\Processing.NDI.Lib.x64.dll";
                dll = LoadLibraryA(p.c_str());
            }
        }
        if (!dll) return false;

        using PFN_load = const NDIlib_v5* (*)();
        auto pfn = reinterpret_cast<PFN_load>(
            reinterpret_cast<void*>(GetProcAddress(dll, "NDIlib_v5_load")));
        if (!pfn) return false;
        lib = pfn();
        return lib != nullptr;
    }
#endif

    // ---- 线程控制 ----
    std::thread thread;
    std::atomic<bool> running{false};
    std::atomic<bool> stop_req{false};

    // ---- 最新帧槽位 ----
    mutable std::mutex frame_mu;
    std::vector<uint8_t> latest_bgr;
    int w = 0, h = 0;
    int64_t pts_ns = 0;
    uint64_t seq = 0;
    bool has_frame = false;

    // ---- 统计/状态 ----
    mutable std::mutex stat_mu;
    double fps = 0.0;
    uint64_t recv_frames = 0;
    std::string last_error;
    std::string connected_source;

    void set_error(const std::string& e)
    {
        std::lock_guard<std::mutex> lk(stat_mu);
        last_error = e;
    }
};

bool NdiCapture::is_compiled_in()
{
#if defined(HAVE_NDI_SDK)
    return true;
#else
    return false;
#endif
}

NdiCapture::NdiCapture() : impl_(std::make_unique<Impl>()) {}

NdiCapture::~NdiCapture() { close(); }

std::vector<std::string> NdiCapture::list_sources()
{
    std::vector<std::string> out;
#if defined(HAVE_NDI_SDK)
    Impl tmp;
    if (!tmp.load_runtime()) return out;
    NDIlib_find_create_t fc = {};
    fc.show_local_sources = true;
    NDIlib_find_instance_t find = tmp.lib->find_create_v2(&fc);
    if (!find) return out;
    tmp.lib->find_wait_for_sources(find, 1500);
    uint32_t n = 0;
    const NDIlib_source_t* s = tmp.lib->find_get_current_sources(find, &n);
    for (uint32_t i = 0; i < n; ++i)
        if (s[i].p_ndi_name) out.emplace_back(s[i].p_ndi_name);
    tmp.lib->find_destroy(find);
#endif
    return out;
}

bool NdiCapture::open(const std::string& source_name)
{
    if (is_open()) return true;

#if !defined(HAVE_NDI_SDK)
    impl_->set_error("本版本未编译 NDI 支持 (需 -DENABLE_NDI=ON 并提供 NDI SDK)");
    (void)source_name;
    return false;
#else
    if (!impl_->load_runtime()) {
        impl_->set_error("未找到 NDI Runtime (Processing.NDI.Lib.x64.dll)；"
                         "请安装 NDI Tools 或把 DLL 放到 exe 同目录");
        return false;
    }
    impl_->stop_req.store(false);
    impl_->running.store(true);
    impl_->thread = std::thread(&NdiCapture::thread_func, this, source_name);
    return true;
#endif
}

void NdiCapture::close()
{
    if (!impl_) return;
    impl_->stop_req.store(true);
    if (impl_->thread.joinable()) impl_->thread.join();
    impl_->running.store(false);
    std::lock_guard<std::mutex> lk(impl_->frame_mu);
    impl_->has_frame = false;
    impl_->latest_bgr.clear();
    impl_->w = impl_->h = 0;
}

bool NdiCapture::is_open() const
{
    return impl_ && impl_->running.load();
}

bool NdiCapture::fetch(std::vector<uint8_t>& bgr, int& w, int& h, int64_t& pts_ns,
                       uint64_t* frame_seq)
{
    std::lock_guard<std::mutex> lk(impl_->frame_mu);
    if (!impl_->has_frame) return false;
    bgr = impl_->latest_bgr;
    w = impl_->w;
    h = impl_->h;
    pts_ns = impl_->pts_ns;
    if (frame_seq) *frame_seq = impl_->seq;
    return true;
}

double NdiCapture::fps() const
{
    std::lock_guard<std::mutex> lk(impl_->stat_mu);
    return impl_->fps;
}
uint64_t NdiCapture::received_frames() const
{
    std::lock_guard<std::mutex> lk(impl_->stat_mu);
    return impl_->recv_frames;
}
int NdiCapture::width() const
{
    std::lock_guard<std::mutex> lk(impl_->frame_mu);
    return impl_->w;
}
int NdiCapture::height() const
{
    std::lock_guard<std::mutex> lk(impl_->frame_mu);
    return impl_->h;
}
const std::string& NdiCapture::last_error() const { return impl_->last_error; }
const std::string& NdiCapture::connected_source() const
{
    return impl_->connected_source;
}

// ============================================================================
// 收帧线程
// ============================================================================
void NdiCapture::thread_func(std::string source_name)
{
#if defined(HAVE_NDI_SDK)
    const NDIlib_v5* lib = impl_->lib;
    if (!lib) {
        impl_->running.store(false);
        return;
    }

    // ---- 解析源名 ----
    std::string resolved = source_name;
    if (resolved.empty()) {
        NDIlib_find_create_t fc = {};
        fc.show_local_sources = true;
        NDIlib_find_instance_t find = lib->find_create_v2(&fc);
        if (find) {
            lib->find_wait_for_sources(find, 3000);
            uint32_t n = 0;
            const NDIlib_source_t* s = lib->find_get_current_sources(find, &n);
            if (n > 0 && s[0].p_ndi_name) resolved = s[0].p_ndi_name;
            lib->find_destroy(find);
        }
        if (resolved.empty()) {
            impl_->set_error("未发现任何 NDI 源；确认主机已开启 NDI 输出且同网段");
            impl_->running.store(false);
            return;
        }
    }

    // ---- 建接收器 ----
    // BGRX_BGRA: 让 SDK 直接吐 BGRA, 省掉 UYVY 转换;
    // bandwidth_highest + 不拆场: 局域网双机, 延迟优先。
    NDIlib_recv_create_v3_t rc = {};
    NDIlib_source_t src = {};
    src.p_ndi_name = resolved.c_str();
    src.p_url_address = nullptr;
    rc.source_to_connect_to = src;
    rc.color_format = NDIlib_recv_color_format_BGRX_BGRA;
    rc.bandwidth = NDIlib_recv_bandwidth_highest;
    rc.allow_video_fields = false;
    rc.p_ndi_recv_name = "yolo-aim-standalone";

    impl_->recv = lib->recv_create_v3(&rc);
    if (!impl_->recv) {
        impl_->set_error("NDI 接收器创建失败: " + resolved);
        impl_->running.store(false);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(impl_->stat_mu);
        impl_->connected_source = resolved;
        impl_->last_error.clear();
    }
    std::fprintf(stderr, "[ndi] connected: %s\n", resolved.c_str());

    uint64_t in_window = 0;
    auto window_start = std::chrono::steady_clock::now();
    bool logged_first = false;

    while (!impl_->stop_req.load()) {
        NDIlib_video_frame_v2_t vf = {};
        NDIlib_audio_frame_v3_t af = {};
        NDIlib_metadata_frame_t mf = {};

        NDIlib_recv_type_t t = lib->recv_capture_v3(impl_->recv, &vf, &af, &mf, 100);

        if (t == NDIlib_frame_type_video) {
            const int w = vf.xres, h = vf.yres;
            if (w > 0 && h > 0 && vf.p_data) {
                const int src_stride = vf.line_stride_in_bytes;

                if (!logged_first) {
                    logged_first = true;
                    std::fprintf(stderr, "[ndi] first frame %dx%d stride=%d fourcc=%d\n",
                                 w, h, src_stride, (int)vf.FourCC);
                }

                // BGRA → BGR (去 alpha), 紧密排列
                std::vector<uint8_t> bgr(static_cast<size_t>(w) * h * 3);
                for (int y = 0; y < h; ++y) {
                    const uint8_t* s = vf.p_data + static_cast<size_t>(y) * src_stride;
                    uint8_t* d = bgr.data() + static_cast<size_t>(y) * w * 3;
                    for (int x = 0; x < w; ++x, s += 4, d += 3) {
                        d[0] = s[0];
                        d[1] = s[1];
                        d[2] = s[2];
                    }
                }

                const int64_t pts =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();

                {
                    std::lock_guard<std::mutex> lk(impl_->frame_mu);
                    impl_->latest_bgr.swap(bgr);
                    impl_->w = w;
                    impl_->h = h;
                    impl_->pts_ns = pts;
                    impl_->has_frame = true;
                    impl_->seq++;
                }
                {
                    std::lock_guard<std::mutex> lk(impl_->stat_mu);
                    impl_->recv_frames++;
                }
                in_window++;
            }
            lib->recv_free_video_v2(impl_->recv, &vf);
        } else if (t == NDIlib_frame_type_error) {
            impl_->set_error("NDI 连接中断(源离线或网络中断)");
            break;
        }

        auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - window_start).count();
        if (elapsed >= 1.0) {
            std::lock_guard<std::mutex> lk(impl_->stat_mu);
            impl_->fps = in_window / elapsed;
            in_window = 0;
            window_start = now;
        }
    }

    if (impl_->recv) {
        lib->recv_destroy(impl_->recv);
        impl_->recv = nullptr;
    }
    std::fprintf(stderr, "[ndi] receive thread exit\n");
    impl_->running.store(false);
#else
    (void)source_name;
    impl_->running.store(false);
#endif
}

} // namespace ya
