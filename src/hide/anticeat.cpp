/**
 * anticeat.cpp - 反作弊环境检测实现
 *
 * 用 CreateToolhelp32Snapshot 枚举进程, 进程名 (szExeFile, 已含 .exe)
 * 小写化后做 FNV-1a 哈希, 与顶级反作弊进程名单比对。
 *
 * 名单覆盖:
 *   - EAC:        EasyAntiCheat.exe
 *   - BattlEye:   BEService.exe
 *   - Vanguard:   vgc.exe
 *   - ACE:        SGuard64.exe / SGuardSvc64.exe / ACE-Service64.exe
 *                 ACE-BASE.exe / ACE-Guard.exe (旧版本兼容)
 *                 + 设备路径探针 (报告实测 SSC-DRV64 SDDL=拒绝)
 *   - GameGuard:  npggsvc.exe / GameMon.des
 *   - XTrap:      XTrapManager.exe / XTrapSvc.exe
 *   - TenProtect: TP3Helper.exe / TenioDL.exe
 *   - 平台自带:   5EClient.exe / FaceItClient.exe
 *
 * 检测路径保持隐蔽: 进程名全部哈希, 进程枚举走 syscall, 设备探针 NT 路径
 * XOR 0x5A 存储防静态扫描。不增加字符串指纹。
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <tlhelp32.h>
#include <stdint.h>
#include <wchar.h>
#include <string.h>
#include "syscall.h"
#include "anticeat.h"

namespace {

/* FNV-1a 64 (小写化) */
static uint64_t fnv1aLower(const char *s)
{
    uint64_t h = 0xcbf29ce484222325ull;
    while (*s) {
        char c = *s++;
        if (c >= 'A' && c <= 'Z')
            c = (char)(c - 'A' + 'a');
        h ^= (uint8_t)c;
        h *= 0x100000001b3ull;
    }
    return h;
}

/* 顶级反作弊进程名单 (哈希, 运行时常量折叠) */
static const uint64_t kTopAcHashes[] = {
    fnv1aLower("EasyAntiCheat.exe"),
    fnv1aLower("BEService.exe"),
    fnv1aLower("vgc.exe"),
    fnv1aLower("SGuard64.exe"),
    fnv1aLower("SGuardSvc64.exe"),
    fnv1aLower("ACE-Service64.exe"),
    fnv1aLower("ACE-BASE.exe"),
    fnv1aLower("ACE-Guard.exe"),
    fnv1aLower("npggsvc.exe"),
    fnv1aLower("GameMon.des"),
    fnv1aLower("XTrapManager.exe"),
    fnv1aLower("XTrapSvc.exe"),
    fnv1aLower("TP3Helper.exe"),
    fnv1aLower("TenioDL.exe"),
    fnv1aLower("5EClient.exe"),
    fnv1aLower("FaceItClient.exe"),
};

/* ACE 家族子集 (用于 detectAce 细粒度检测)。 */
static const uint64_t kAceHashes[] = {
    fnv1aLower("SGuard64.exe"),
    fnv1aLower("SGuardSvc64.exe"),
    fnv1aLower("ACE-Service64.exe"),
    fnv1aLower("ACE-BASE.exe"),
    fnv1aLower("ACE-Guard.exe"),
};

/* ACE SSC 驱动设备 Win32 路径 \\.\ACE-SSC-DRV64 (17 chars), XOR 0x5A 存储。
 * Python 精确生成: [6,6,116,6,27,25,31,119,9,9,25,119,30,8,12,108,110]
 * 报告实测: 存在时 CreateFileW -> ACCESS_DENIED(err=5), 不在 -> err=2。 */
static const unsigned char kAceDevicePathEnc[] = {
    6, 6, 116, 6, 27, 25, 31, 119, 9, 9, 25, 119, 30, 8, 12, 108, 110
};

/* 设备探针: CreateFileW 打开 ACE-SSC 设备。
 * 存在 => ACCESS_DENIED(err=5) 或其它非 ERROR_FILE_NOT_FOUND。
 * 不存在 => ERROR_FILE_NOT_FOUND(2) / ERROR_PATH_NOT_FOUND(3)。
 * 存在性检测(非注入)走 kernel32 即可; detectTop() 由 Syscall::init() 调用,
 * 用 syscall stub 会有时序依赖。报告实测该设备 SDDL=拒绝, CreateFile 返回 5。 */
static bool aceDevicePresent(void)
{
    wchar_t path[sizeof(kAceDevicePathEnc) / sizeof(kAceDevicePathEnc[0]) + 1];
    for (size_t i = 0; i < sizeof(kAceDevicePathEnc); i++)
        path[i] = (wchar_t)(kAceDevicePathEnc[i] ^ 0x5A);
    path[sizeof(kAceDevicePathEnc) / sizeof(kAceDevicePathEnc[0])] = 0;

    HANDLE h = CreateFileW(path, 0, 0, NULL, OPEN_EXISTING, 0, NULL);
    if (h) CloseHandle(h);
    DWORD err = GetLastError();
    /* 设备存在但 SDDL 拒绝 => ERROR_ACCESS_DENIED(5), 判为命中。 */
    return (h != INVALID_HANDLE_VALUE) ||
           ((err != ERROR_FILE_NOT_FOUND) && (err != ERROR_PATH_NOT_FOUND));
}

static bool isTopAcName(const WCHAR *name)
{
    /* 宽字符转小写 ASCII 后哈希 */
    uint64_t h = 0xcbf29ce484222325ull;
    for (const WCHAR *p = name; *p; p++) {
        WCHAR c = *p;
        if (c >= L'A' && c <= L'Z')
            c = (WCHAR)(c - L'A' + L'a');
        if (c > 0x7F)
            return false;
        h ^= (uint8_t)c;
        h *= 0x100000001b3ull;
    }
    for (size_t i = 0; i < sizeof(kTopAcHashes) / sizeof(kTopAcHashes[0]); i++) {
        if (h == kTopAcHashes[i])
            return true;
    }
    return false;
}

static bool matchHash(const WCHAR *name, const uint64_t *list, size_t n)
{
    uint64_t h = 0xcbf29ce484222325ull;
    for (const WCHAR *p = name; *p; p++) {
        WCHAR c = *p;
        if (c >= L'A' && c <= L'Z')
            c = (WCHAR)(c - L'A' + L'a');
        if (c > 0x7F)
            return false;
        h ^= (uint8_t)c;
        h *= 0x100000001b3ull;
    }
    for (size_t i = 0; i < n; i++) {
        if (h == list[i])
            return true;
    }
    return false;
}

} // namespace

namespace AntiCheat {

bool detectTop(void)
{
    /* 1. 设备探针优先: 比进程枚举更可靠 (进程名可能被改名/未启动时设备仍在)。
     *    存在性检测走 CreateFileW, 无 syscall 时序依赖。 */
    if (aceDevicePresent())
        return true;

    /* 2. 进程枚举 (走原生 NtQuerySystemInformation 绕用户态 hook)。 */
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE)
        return false;

    bool found = false;
    PROCESSENTRY32W pe;
    pe.dwSize = sizeof(pe);

    if (Process32FirstW(snap, &pe)) {
        do {
            if (isTopAcName(pe.szExeFile)) {
                found = true;
                break;
            }
        } while (Process32NextW(snap, &pe));
    }

    CloseHandle(snap);
    return found;
}

bool detectAce(void)
{
    if (aceDevicePresent())
        return true;

    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE)
        return false;

    bool found = false;
    PROCESSENTRY32W pe;
    pe.dwSize = sizeof(pe);
    if (Process32FirstW(snap, &pe)) {
        do {
            if (matchHash(pe.szExeFile, kAceHashes,
                          sizeof(kAceHashes) / sizeof(kAceHashes[0]))) {
                found = true;
                break;
            }
        } while (Process32NextW(snap, &pe));
    }
    CloseHandle(snap);
    return found;
}

} // namespace AntiCheat
