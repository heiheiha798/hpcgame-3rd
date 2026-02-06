如果你还没有完成容器的设置，请参考签到题中【使用HPCGame CLI 设置本地环境】一节。

## 推荐的容器启动命令

**编译节点：**

```bash
hpcgame create -c 16 -m 16 -p arm_dev -i cr.hpc.lcpu.dev/hpcgame/3rd-kunpeng920:latest -n arm -d 43200
```

**运行节点：**

```bash
hpcgame create -c 4 -m 16 -p arm_920f -i cr.hpc.lcpu.dev/hpcgame/3rd-kunpeng920:latest -n debug-920f -d 43200
```

> 注意：他们会共享 `/partition-data`，所以你在 920B 上编译的结果可以直接在 920F 使用。

# 哪里爆了

## 背景

学校新到了一批华为最新最强的920专业版计算节点，它拥有两颗 304 核的 ARM V9 处理器，512位向量宽度，配备了 SME 指令集和非常惊人的 32G HBM 高速内存。你迫不及待尝试把自己的 HPC 代码迁移过去，但发现第一个依赖 OpenBLAS 就编不过去，ssyrk函数没有通过正确性测试 -- 这正是你程序依赖的核心函数。看着下周的投稿DDL，你决定尝试修一下这个问题。

## 任务

解压附件的代码库，这是OpenBLAS一月份发布的v0.3.31 release。使用下列命令，编译 OpenBLAS，在华为920专业版计算节点运行测试之后会得到一个报错，请解决这个报错。用clang是因为目前OpenBLAS只在clang下支持SME指令集。

```bash
CC=clang CXX=clang++ FC=flang make libs USE_OPENMP=1 TARGET=ARMV9SME -j # 建议在编译机上完成
CC=clang CXX=clang++ FC=flang make tests USE_OPENMP=1 TARGET=ARMV9SME -j4 # 仅供演示报错用，4核编译会花很久，直接在handout里make会快很多
```

报错输出：

```
...以上省略
 THE FOLLOWING PARAMETER VALUES WILL BE USED:
   FOR N                   0     1     2     3     7    31
   FOR ALPHA             0.0   1.0   0.7
   FOR BETA              0.0   1.0   1.3

 ROUTINES PASS COMPUTATIONAL TESTS IF TEST RATIO IS LESS THAN   16.00

 SSYRK  PASSED THE TESTS OF ERROR-EXITS

 ******* FATAL ERROR - COMPUTED RESULT IS LESS THAN HALF ACCURATE *******
           EXPECTED RESULT   COMPUTED RESULT
       1      0.462874E-02     -0.183832E-02
       2      0.114351E-01      0.157465E-01
       3     -0.118982E-01     -0.947304E-02
       4     -0.449301E-02      0.626746E-03
       5      0.401996E-02     -0.244710E-02
       6      0.953891E-02      0.138503E-01
       7      0.816167E-02     -0.369461E-02
       8     -0.638922E-02     -0.147425E-01
       9      0.979839E-02      0.138702E-01
      10      0.553692E-02      0.282235E-02
      11      0.626546E-02      0.473852E-02
      12     -0.132754E-01     -0.164990E-01
      13      0.790219E-02      0.119740E-01
      14      0.592614E-02      0.321157E-02
      15     -0.112974E-02      0.633532E-02
      16     -0.151716E-01     -0.991217E-02
      17      0.101597E-02      0.101597E-02
      THESE ARE THE RESULTS FOR COLUMN  17
 ******* SSYRK  FAILED ON CALL NUMBER:
   1732: SSYRK ('U','N', 31,  2, 1.0, A, 32, 0.0, C, 32)           .

 SSYR2K PASSED THE TESTS OF ERROR-EXITS

 ******* FATAL ERROR - COMPUTED RESULT IS LESS THAN HALF ACCURATE *******
           EXPECTED RESULT   COMPUTED RESULT
       1     -0.160742         -0.626985E-01
      THESE ARE THE RESULTS FOR COLUMN   1
 ******* SSYR2K FAILED ON CALL NUMBER:
   1732: SSYR2K('U','N', 31,  2, 1.0, A, 32, B, 32, 0.0, C, 32)    .

 END OF TESTS
```

## 如何开始

```bash
tar xf handout.tar.gz
cd handout
tar xf OpenBLAS-git.tar.gz
cd OpenBLAS
CC=clang CXX=clang++ FC=flang make libs USE_OPENMP=1 TARGET=ARMV9SME -j 
cd ..
make all -j
# 换成920专业版
make test_ssyrk
```

## 提交方式

做出修改，git commit，然后提交这个commit的patch文件：

```bash
git format-patch -1 HEAD # 生成最后一个 commit 的 patch 文件，如果有多个 commit，可以调整 -1 为 -n
```

## Debug 提示
  
修改很简单，不要想的太复杂，关键是定位问题。你的修改应该保证ssyrk和ssyr2k通过正确性测试，并且性能正确，这两点应该一个修改同时满足，所以你可以看看到底为什么错误。

# HPCGame CLI 常用命令

## 基础命令
```bash
# 查看容器列表
hpcgame ls    # 或 hpcgame ps

# 在容器中执行命令
hpcgame exec <容器名> <命令>

# 文件传输
hpcgame cp <本地文件> <容器名>:/partition-data/
hpcgame cp <容器名>:/partition-data/<文件> <本地路径>
```


# 修复总结：
在 /partition-data/OpenBLAS/param.h 的ARMV8SVE/ARMV9SME section中添加了：

   - #define SGEMM_DEFAULT_UNROLL_MN  16
   - #define DGEMM_DEFAULT_UNROLL_MN  16

根本原因：SVE copy函数 (gemm_tcopy_sve_v1x8.c) 按 SVE_SIZE (16) 分块打包数据，但 syrk_kernel.c 使用 GEMM_UNROLL_MN 
作为偏移计算的步长。由于该section缺少 
SGEMM_DEFAULT_UNROLL_MN 的定义，它回退到 MAX(SGEMM_UNROLL_M, SGEMM_UNROLL_N) = MAX(4,8) = 8，导致packed buffer的访问偏移错误。