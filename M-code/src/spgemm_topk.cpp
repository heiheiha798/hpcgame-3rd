#include "spgemm_topk.h"

#include <algorithm>
#include <cstring>
#include <sstream>
#include <unordered_map>
#include <utility>
#include <vector>

static void pack_triplets(const std::vector<Triplet>& vec, std::vector<char>& buf) {
    buf.resize(vec.size() * sizeof(Triplet));
    if (!vec.empty()) std::memcpy(buf.data(), vec.data(), buf.size());
}

static std::vector<Triplet> unpack_triplets(const std::vector<char>& buf) {
    std::vector<Triplet> vec(buf.size() / sizeof(Triplet));
    if (!buf.empty()) std::memcpy(vec.data(), buf.data(), buf.size());
    return vec;
}

ComputeResult spgemm_topk(const std::vector<Triplet>& A_local,
                          const std::vector<Triplet>& B_local,
                          int topK,
                          MPI_Comm comm) {
    int rank = 0, size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    double t0 = MPI_Wtime();

    // === 阶段 1：按 k 分发数据 ===
    // 目标：让每个 rank 处理一部分 k 值的乘加计算
    // 策略：将 A(i,k) 和 B(k,j) 按 k % size 分发

    std::vector<int> send_counts_A(size, 0);
    std::vector<int> send_counts_B(size, 0);

    // 计算每个 rank 发送多少数据
    for (const auto& t : A_local) {
        int target = t.c % size;  // 按 k 划分
        send_counts_A[target]++;
    }
    for (const auto& t : B_local) {
        int target = t.r % size;  // 按 k 划分
        send_counts_B[target]++;
    }

    // 转换为字节数
    for (int r = 0; r < size; r++) {
        send_counts_A[r] *= static_cast<int>(sizeof(Triplet));
        send_counts_B[r] *= static_cast<int>(sizeof(Triplet));
    }

    // 交换接收大小
    std::vector<int> recv_counts_A(size), recv_counts_B(size);
    MPI_Alltoall(send_counts_A.data(), 1, MPI_INT, recv_counts_A.data(), 1, MPI_INT, comm);
    MPI_Alltoall(send_counts_B.data(), 1, MPI_INT, recv_counts_B.data(), 1, MPI_INT, comm);

    // 计算位移
    std::vector<int> send_displs_A(size + 1, 0), recv_displs_A(size + 1, 0);
    std::vector<int> send_displs_B(size + 1, 0), recv_displs_B(size + 1, 0);
    for (int r = 0; r < size; r++) {
        send_displs_A[r + 1] = send_displs_A[r] + send_counts_A[r];
        recv_displs_A[r + 1] = recv_displs_A[r] + recv_counts_A[r];
        send_displs_B[r + 1] = send_displs_B[r] + send_counts_B[r];
        recv_displs_B[r + 1] = recv_displs_B[r] + recv_counts_B[r];
    }

    // 准备发送缓冲区
    std::vector<char> send_buf_A(send_displs_A[size]);
    std::vector<char> send_buf_B(send_displs_B[size]);
    std::vector<int> current_pos(size, 0);

    for (const auto& t : A_local) {
        int target = t.c % size;
        char* ptr = send_buf_A.data() + send_displs_A[target] + current_pos[target];
        std::memcpy(ptr, &t, sizeof(Triplet));
        current_pos[target] += static_cast<int>(sizeof(Triplet));
    }

    current_pos.assign(size, 0);
    for (const auto& t : B_local) {
        int target = t.r % size;
        char* ptr = send_buf_B.data() + send_displs_B[target] + current_pos[target];
        std::memcpy(ptr, &t, sizeof(Triplet));
        current_pos[target] += static_cast<int>(sizeof(Triplet));
    }

    // 接收缓冲区
    std::vector<char> recv_buf_A(recv_displs_A[size]);
    std::vector<char> recv_buf_B(recv_displs_B[size]);

    // Alltoallv 交换数据
    MPI_Alltoallv(send_buf_A.data(), send_counts_A.data(), send_displs_A.data(), MPI_CHAR,
                  recv_buf_A.data(), recv_counts_A.data(), recv_displs_A.data(), MPI_CHAR, comm);
    MPI_Alltoallv(send_buf_B.data(), send_counts_B.data(), send_displs_B.data(), MPI_CHAR,
                  recv_buf_B.data(), recv_counts_B.data(), recv_displs_B.data(), MPI_CHAR, comm);

    double t_shuffle1 = MPI_Wtime();

    // 解析收到的数据
    auto A_received = unpack_triplets(recv_buf_A);
    auto B_received = unpack_triplets(recv_buf_B);

    // 释放第一阶段缓冲区
    {
        std::vector<char>().swap(recv_buf_A);
        std::vector<char>().swap(recv_buf_B);
        std::vector<char>().swap(send_buf_A);
        std::vector<char>().swap(send_buf_B);
    }

    // === 本地计算：计算部分乘积，使用 top-K 截断控制内存 ===
    // 将 B 按 k 索引
    std::unordered_map<int, std::vector<std::pair<int, double>>> B_by_k;
    B_by_k.reserve(B_received.size() / 10);
    for (const auto& t : B_received) {
        B_by_k[t.r].push_back({t.c, t.v});
    }

    // 使用排序数组存储中间结果，每个 i 最多保留 topK * 2 条目（估计）
    // 结构：vector 按 (i, target_rank, j, score) 组织
    struct PartialResult {
        int i, j, target_rank;
        double score;
    };

    std::vector<std::unordered_map<int, std::vector<std::pair<int, double>>>> C_by_target(size);

    for (const auto& t : A_received) {
        int i = t.r;
        int k = t.c;
        double a_val = t.v;

        auto it = B_by_k.find(k);
        if (it == B_by_k.end()) continue;

        int target_rank = i % size;
        auto& C_i = C_by_target[target_rank][i];

        // 如果这行已经积累了很多结果，先清理
        if (C_i.size() > topK * 10) {
            // 按分数排序并只保留前 topK * 2
            std::sort(C_i.begin(), C_i.end(),
                [](const auto& a, const auto& b) { return a.second > b.second; });
            C_i.resize(topK * 2);
        }

        for (const auto& jb : it->second) {
            C_i.emplace_back(jb.first, a_val * jb.second);
        }
    }

    double t_compute = MPI_Wtime();

    // === 阶段 2：按 i 分发部分结果 ===
    // 计算每个 rank 发送多少条目
    send_counts_A.assign(size, 0);
    for (int r = 0; r < size; r++) {
        for (const auto& iv : C_by_target[r]) {
            send_counts_A[r] += static_cast<int>(iv.second.size());
        }
    }
    for (int r = 0; r < size; r++) {
        send_counts_A[r] *= static_cast<int>(sizeof(Triplet));
    }

    MPI_Alltoall(send_counts_A.data(), 1, MPI_INT, recv_counts_A.data(), 1, MPI_INT, comm);

    send_displs_A.assign(size + 1, 0);
    recv_displs_A.assign(size + 1, 0);
    for (int r = 0; r < size; r++) {
        send_displs_A[r + 1] = send_displs_A[r] + send_counts_A[r];
        recv_displs_A[r + 1] = recv_displs_A[r] + recv_counts_A[r];
    }

    std::vector<char> send_buf_C(send_displs_A[size]);
    std::vector<int> current_pos_by_rank(size, 0);

    // 序列化
    for (int r = 0; r < size; r++) {
        for (const auto& iv : C_by_target[r]) {
            for (const auto& jv : iv.second) {
                Triplet t{iv.first, jv.first, jv.second};
                char* ptr = send_buf_C.data() + send_displs_A[r] + current_pos_by_rank[r];
                std::memcpy(ptr, &t, sizeof(Triplet));
                current_pos_by_rank[r] += static_cast<int>(sizeof(Triplet));
            }
        }
    }

    // 清空中间结果
    C_by_target.clear();
    std::vector<std::unordered_map<int, std::vector<std::pair<int, double>>>>().swap(C_by_target);

    std::vector<char> recv_buf_C(recv_displs_A[size]);
    MPI_Alltoallv(send_buf_C.data(), send_counts_A.data(), send_displs_A.data(), MPI_CHAR,
                  recv_buf_C.data(), recv_counts_A.data(), recv_displs_A.data(), MPI_CHAR, comm);

    double t_shuffle2 = MPI_Wtime();

    // 解析并累加最终结果
    size_t num_triplets = recv_buf_C.size() / sizeof(Triplet);
    std::unordered_map<int, std::vector<std::pair<int, double>>> C_final;
    C_final.reserve(num_triplets / 100);

    const Triplet* triplet_ptr = reinterpret_cast<const Triplet*>(recv_buf_C.data());
    for (size_t idx = 0; idx < num_triplets; idx++) {
        const Triplet& t = triplet_ptr[idx];
        C_final[t.r].emplace_back(t.c, t.v);
    }

    // === 为每一行累加并取 top-K ===
    std::ostringstream oss;
    for (const auto& iv : C_final) {
        int i = iv.first;
        if (i % size != rank) continue;  // 只输出该 rank 负责的行

        // 先累加相同的 j
        std::unordered_map<int, double> j_accumulated;
        for (const auto& js : iv.second) {
            j_accumulated[js.first] += js.second;
        }

        // 取 top-K
        std::vector<std::pair<int, double>> topk;
        if (static_cast<int>(j_accumulated.size()) <= topK) {
            topk.assign(j_accumulated.begin(), j_accumulated.end());
        } else {
            topk.assign(j_accumulated.begin(), j_accumulated.end());
            std::nth_element(topk.begin(), topk.begin() + topK, topk.end(),
                [](const auto& a, const auto& b) { return a.second > b.second; });
            topk.resize(topK);
        }
        std::sort(topk.begin(), topk.end(),
            [](const auto& a, const auto& b) { return a.second > b.second; });

        oss << i;
        for (const auto& js : topk) {
            oss << " " << js.first << ":" << js.second;
        }
        oss << "\n";
    }

    double t_end = MPI_Wtime();

    ComputeResult res;
    res.local_txt = oss.str();
    res.t_shuffle = (t_shuffle1 - t0) + (t_shuffle2 - t_compute);
    res.t_compute = t_compute - t_shuffle1;
    res.t_row_reduce = t_end - t_shuffle2;
    return res;
}
