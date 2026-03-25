#ifndef MARKET_H
#define MARKET_H

// ==========================================
// 你可以修改这里的结构体定义，但请保留成员变量名
// ==========================================

// Pad to 128 bytes (2x cache line size on Kunpeng 920)
// to prevent false sharing and prefetching interference
struct Candle {
    double high;
    double low;
    double close;
    long long vol;
    char __padding[128 - 32];
};


#endif
