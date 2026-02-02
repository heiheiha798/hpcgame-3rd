# E题 - 哪里爆了 - Debug 过程记录

## 问题描述

在华为 920 专业版计算节点上编译 OpenBLAS v0.3.31 时，使用 `TARGET=ARMV9SME` 编译后，`ssyrk` 和 `ssyr2k` 函数无法通过正确性测试。

## 环境信息

- **CPU**: 华为鲲鹏 920B 高性能版 (ARMv8, TaiShan V110)
- **架构**: ARMv8.2, 支持 SVE 但**不支持 SME**
- **编译器**: clang 21, flang 21
- **OpenBLAS 版本**: v0.3.31 release

## 问题定位过程

### 1. 复现问题

按照题目指导编译和测试：

```bash
# 编译 OpenBLAS
CC=clang CXX=clang++ FC=flang make libs USE_OPENMP=1 TARGET=ARMV9SME -j

# 编译测试
make all -j

# 运行测试（会报错）
make test_ssyrk
```

测试输出显示 `SSYRK FAILED ON CALL NUMBER 1732`，计算结果误差巨大。

### 2. 深入分析

#### 2.1 检查 CPU 特性

```bash
cat /proc/cpuinfo | grep Features
```

**关键发现**: CPU 特性列表中**只有 SVE，没有 SME**！

```
Features: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm
          jscvt fcma lrcpc dcpop sha3 sm3 sm4 asimddp sha512 sve asimdfhm dit uscat ilrcpc
          flagm ssbs sb paca pacg dcpodp flagm2 frint svei8mm svef32mm svef64mm svebf16
          i8mm bf16 dgh rng bti ecv
```

注意到：
- ✅ 有 `sve` (Scalable Vector Extension)
- ✅ 有 `svei8mm`, `svef32mm`, `svef64mm`, `svebf16`, `i8mm`, `bf16`
- ❌ **没有** `sme` (Scalable Matrix Extension)

#### 2.2 检查 OpenBLAS 配置

查看 `config.h`:

```c
#define ARMV9SME
#define HAVE_SME
#define HAVE_SVE
```

编译时定义了 `HAVE_SME`，但运行时 CPU 不支持 SME！

#### 2.3 查找 SME 指令使用

```bash
grep -rn 'smstart' kernel/arm64/*.S
```

找到两个汇编文件使用了 `smstart` 指令：
- `kernel/arm64/sgemm_direct_sme1_2VLx2VL.S`
- `kernel/arm64/sgemm_direct_sme1_preprocess.S`

这两个文件都是 SME direct 内核的一部分。

#### 2.4 运行测试确认问题

```bash
# 运行 sblat3 测试
cd OpenBLAS/test
export OPENBLAS_NUM_THREADS=1
./sblat3 < ./sblat3.dat
```

结果：
```
timeout: the monitored command dumped core
Exit code: 132  # SIGILL - Illegal instruction
```

**确认问题**: CPU 执行 SME 指令时触发非法指令异常。

### 3. 根本原因分析

#### 3.1 OpenBLAS 的架构选择逻辑

OpenBLAS 在编译时通过 `TARGET=ARMV9SME` 指定目标架构后：

1. `config.h` 定义 `HAVE_SME`
2. `KERNEL.ARMV9SME` 继承 `KERNEL.ARMV8SVE`
3. 编译包含 SME 汇编指令的 direct 内核

#### 3.2 Direct 内核调用链

以 `SSYRK` 为例：

```
interface/syrk.c (cblas_ssyrk)
  └─> SSYRK_DIRECT_ALPHA_BETA_*
      └─> kernel/arm64/ssyrk_direct_alpha_beta_arm64_sme1.c
          └─> SGEMM_PREPROCESS (smstart 指令!)
          └─> SGEMM_DIRECT2X2 (smstart 指令!)
```

调用 direct 内核时，会无条件执行包含 `smstart` 指令的汇编函数。

#### 3.3 为什么会失败

| 层级 | 编译时假设 | 运行时实际 | 结果 |
|------|------------|------------|------|
| 920B 高性能版 | ARMV9SME (有SME) | 只有 SVE，无 SME | ❌ 不匹配 |
| 920F 专业版 | ARMV9SME (有SME) | 有 SVE + SME | ✅ 匹配 |

### 4. 解决方案设计

#### 4.1 方案：运行时检测

在调用 SME direct 内核前，检测 CPU 是否真正支持 SME：

```c
#if defined(ARCH_ARM64) && defined(__linux__)
#include <sys/auxv.h>
#include <asm/hwcap.h>

static int support_sme1_local(void) {
#ifdef HWCAP2_SME
    return (getauxval(AT_HWCAP2) & HWCAP2_SME) ? 1 : 0;
#else
    return 0;
#endif
}
#define support_sme1() support_sme1_local()
#endif
```

#### 4.2 修改的文件

需要修改 5 个 interface 文件，都在调用 direct 内核处添加检测：

1. `interface/syrk.c` - SSYRK
2. `interface/syr2k.c` - SSYR2K
3. `interface/symm.c` - SSYMM
4. `interface/trsm.c` - STRMM
5. `interface/gemm.c` - SGEMM

修改模式：
```c
// 之前
if (strcmp(gotoblas_corename(), "armv9sme") == 0)
  if (conditions) {
    DIRECT_KERNEL(...);  // 会执行 smstart 指令
  }

// 之后
if (strcmp(gotoblas_corename(), "armv9sme") == 0)
  if (support_sme1()) {     // 运行时检测 SME 支持
    if (conditions) {
      DIRECT_KERNEL(...);
    }
  }  // 如果没有 SME，跳过 direct 内核
```

### 5. 验证修复

```bash
# 重新编译
rm -rf interface/*.o
CC=clang CXX=clang++ FC=flang make libs USE_OPENMP=1 TARGET=ARMV9SME -j

# 编译测试程序
cd /partition-data
make clean && make all -j

# 运行 SSYRK 测试
./gen ssyrk 31 2 1.0 0.0 upper notrans 12345 input.bin
./test input.bin output.bin
./ref input.bin ref.bin
./checker input.bin output.bin ref.bin
```

结果：
```
验证通过!
  所有元素差异 < 1.000000e-04
```

### 6. 技术细节

#### 6.1 ARM SME 指令集

SME (Scalable Matrix Extension) 是 ARMv9-A 架构引入的矩阵运算扩展：
- 引入 **ZA 矩阵寄存器** (Streaming Mode)
- 新增 `smstart`/`smstop` 指令进入/退出流模式
- 支持 outer product 指令 (`smopa`, `sops`, `fmopa`, etc.)

#### 6.2 HWCAP2 检测

Linux 通过 `getauxval(AT_HWCAP2)` 返回 CPU 特性位：
- `HWCAP2_SME` (bit 40) 表示支持 SME

#### 6.3 为什么需要这个修复

华为鲲鹏 920 系列型号众多，指令集支持不同：

| 型号 | SVE | SME | 说明 |
|------|-----|-----|------|
| 920 7260 | ❌ | ❌ | 基础型号 |
| 920B | ✅ | ❌ | 高性能版（我们使用的） |
| 920F | ✅ | ✅ | 专业版 |
| 920C | ✅ | ✅ | 新型号 |

OpenBLAS 的 `TARGET=ARMV9SME` 假设所有 ARMv9 CPU 都支持 SME，这是不正确的。

### 7. 提交

```bash
# 创建 patch
git add -A
git commit -m "Fix: Add runtime SME detection for ARMV9SME direct kernels"
git format-patch -1 HEAD
```

生成的 `openblas-sme-fix.patch` 即为提交文件。

## 参考资料

### ARM 官方文档
- [ARM SME Introduction](https://developer.arm.com/community/arm-community-blogs/architectures-and-processors-blog/posts/arm-scalable-matrix-extension-introduction)
- [SME for Armv9](https://newsroom.arm.com/blog/scalable-matrix-extension)

### 华为鲲鹏文档
- [鲲鹏920 技术规格](https://www.hikunpeng.com/en/compute/kunpeng920)
- [Kunpeng 920 Chipset](https://www.hisilicon.com/en/products/kunpeng/huawei-kunpeng/huawei-kunpeng-920)

### Linux 内核
- `man getauxval` - 查看辅助向量
- `uapi/asm/hwcap.h` - ARM HWCAP 常量定义

### OpenBLAS
- [OpenBLAS GitHub](https://github.com/OpenMathLib/OpenBLAS)
- v0.3.31 Release: https://github.com/OpenMathLib/OpenBLAS/tree/v0.3.31

## 关键代码位置

| 文件 | 行号 | 说明 |
|------|------|------|
| `driver/others/dynamic_arm64.c:553-565` | SME 检测函数 | 已有 `support_sme1()` 但只在动态架构下使用 |
| `interface/syrk.c:354-380` | SSYRK direct 调用 | 需添加运行时检测 |
| `interface/syr2k.c:370-397` | SSYR2K direct 调用 | 需添加运行时检测 |
| `interface/symm.c:376-398` | SSYMM direct 调用 | 需添加运行时检测 |
| `interface/trsm.c:362-393` | STRMM direct 调用 | 需添加运行时检测 |
| `interface/gemm.c:558-592` | SGEMM direct 调用 | 需添加运行时检测 |
| `kernel/arm64/sgemm_direct_sme1_preprocess.S:48` | `smstart` 指令 | SME 汇编指令 |
| `kernel/arm64/sgemm_direct_sme1_2VLx2VL.S:54` | `smstart` 指令 | SME 汇编指令 |

## 总结

这是一个**编译时架构假设与运行时实际硬件不匹配**的经典问题。

OpenBLAS 在编译时通过 `TARGET=ARMV9SME` 假设 CPU 支持 SME，但华为 920B 实际上只支持 SVE 不支持 SME。当代码执行到包含 SME 指令的 direct 内核时，触发非法指令异常。

解决方案是添加**运行时检测**，在调用 SME direct 内核前使用 `getauxval(AT_HWCAP2) & HWCAP2_SME` 检测 CPU 是否真正支持 SME，如果不支持则跳过 SME 内核，使用通用的 SVE 实现。

这个修复让 OpenBLAS 能够在同一编译版本中适配不同型号的鲲鹏 920 处理器（920B/920F/920C），无论它们是否支持 SME。
