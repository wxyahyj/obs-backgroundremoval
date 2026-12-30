/**
 * anticeat.h - 反作弊环境检测 (文档 5.6 方案)
 *
 * 顶级反作弊 (EAC/BattlEye/Vanguard/ACE/GameGuard/XTrap/TenProtect/5E/FaceIt)
 * 会对直接 syscall、IOCTL 流量、内存 ntdll 与磁盘副本比对做运行时扫描。
 * 检测到顶级反作弊时, Syscall::init 跳过 ntdll stub 恢复
 * (不改写 ntdll 内存, 防 #8 文件直读的完整性校验)。
 *
 * ACE 检测 (v2): 进程名全部 FNV-1a 哈希; 进程列表补齐报告实测的
 * SGuard64.exe / SGuardSvc64.exe / ACE-Service64.exe; 新增设备路径探针
 * (XOR 0x5A 存储) 命中 \\.\ACE-SSC-DRV64, 绕进程名变更。
 */

#pragma once

#ifdef __cplusplus
namespace AntiCheat {

/* 检测是否运行在顶级反作弊环境。供 syscall_init 决定是否改写 ntdll。 */
bool detectTop(void);

/* 仅检测 ACE 家族 (进程名 + 设备探针), 供需要细粒度判断的路径使用。 */
bool detectAce(void);

} // namespace AntiCheat
#endif
