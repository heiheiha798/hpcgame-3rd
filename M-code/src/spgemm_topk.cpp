#include "spgemm_topk.h"
#include <algorithm>
#include <vector>
#include <unordered_map>
#include <sstream>

ComputeResult spgemm_topk(const std::vector<Triplet>& A_local,
                          const std::vector<Triplet>& B_local,
                          int topK,
                          MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    double t_start = MPI_Wtime();

    // === 阶段 1: 全量同步矩阵 B ===
    // 将所有 B 的分片收集到每个进程，形成完整的 B
    int local_B_count = (int)B_local.size();
    std::vector<int> B_counts(size);
    MPI_Allgather(&local_B_count, 1, MPI_INT, B_counts.data(), 1, MPI_INT, comm);

    std::vector<int> B_displs(size + 1, 0);
    for (int i = 0; i < size; ++i) B_displs[i+1] = B_displs[i] + B_counts[i];

    std::vector<Triplet> B_all(B_displs[size]);
    // 使用 MPI_BYTE 传输，长度需要乘以 sizeof(Triplet)
    MPI_Allgatherv(B_local.data(), local_B_count * sizeof(Triplet), MPI_BYTE,
                   B_all.data(), B_counts.data(), B_displs.data(), MPI_BYTE, // 假设底层已处理位移
                   comm);
    
    // 修正位移：如果是用 MPI_BYTE，displs 和 counts 都得乘以 sizeof(Triplet)
    // 但更稳妥的做法是手动循环 Allgatherv 逻辑或修正参数
    {
        std::vector<int> B_counts_bytes(size), B_displs_bytes(size + 1, 0);
        for(int i=0; i<size; ++i) {
            B_counts_bytes[i] = B_counts[i] * sizeof(Triplet);
            B_displs_bytes[i+1] = B_displs_bytes[i] + B_counts_bytes[i];
        }
        MPI_Allgatherv(B_local.data(), B_counts_bytes[rank], MPI_BYTE,
                       B_all.data(), B_counts_bytes.data(), B_displs_bytes.data(), MPI_BYTE, comm);
    }

    // 建立 B 的 CSR 索引以便快速行查询
    int max_k = 0, max_j = 0;
    for (const auto& t : B_all) {
        if (t.r > max_k) max_k = t.r;
        if (t.c > max_j) max_j = t.c;
    }
    std::vector<size_t> b_row_ptr(max_k + 2, 0);
    for (const auto& t : B_all) b_row_ptr[t.r + 1]++;
    for (int i = 0; i <= max_k; ++i) b_row_ptr[i+1] += b_row_ptr[i];
    std::vector<std::pair<int, double>> b_cols_vals(B_all.size());
    std::vector<size_t> b_tmp_ptr = b_row_ptr;
    for (const auto& t : B_all) b_cols_vals[b_tmp_ptr[t.r]++] = {t.c, t.v};
    std::vector<Triplet>().swap(B_all); // 释放临时空间

    double t_shuffle_b = MPI_Wtime();

    // === 阶段 2: 按行 i 分发 A ===
    std::vector<int> a_send_counts(size, 0);
    for (const auto& t : A_local) a_send_counts[t.r % size]++;
    std::vector<int> a_recv_counts(size);
    MPI_Alltoall(a_send_counts.data(), 1, MPI_INT, a_recv_counts.data(), 1, MPI_INT, comm);

    std::vector<int> a_sdispls(size + 1, 0), a_rdispls(size + 1, 0);
    for (int i = 0; i < size; ++i) {
        a_sdispls[i+1] = a_sdispls[i] + a_send_counts[i];
        a_rdispls[i+1] = a_rdispls[i] + a_recv_counts[i];
    }

    std::vector<Triplet> a_send_buf(a_sdispls[size]);
    std::vector<int> a_tmp_offset = a_sdispls;
    for (const auto& t : A_local) a_send_buf[a_tmp_offset[t.r % size]++] = t;
    
    std::vector<Triplet> A_owned(a_rdispls[size]);
    {
        std::vector<int> as_bytes(size), ad_bytes(size+1, 0), ar_bytes(size), rd_bytes(size+1, 0);
        for(int i=0; i<size; ++i) {
            as_bytes[i] = a_send_counts[i] * sizeof(Triplet);
            ad_bytes[i+1] = ad_bytes[i] + as_bytes[i];
            ar_bytes[i] = a_recv_counts[i] * sizeof(Triplet);
            rd_bytes[i+1] = rd_bytes[i] + ar_bytes[i];
        }
        MPI_Alltoallv(a_send_buf.data(), as_bytes.data(), ad_bytes.data(), MPI_BYTE,
                      A_owned.data(), ar_bytes.data(), rd_bytes.data(), MPI_BYTE, comm);
    }
    std::vector<Triplet>().swap(a_send_buf);
    
    // 对拥有的 A 按行排序
    std::sort(A_owned.begin(), A_owned.end(), [](const Triplet& l, const Triplet& r){
        return l.r < r.r;
    });

    double t_shuffle_a = MPI_Wtime();

    // === 阶段 3: 本地逐行 SpGEMM + Top-K ===
    std::ostringstream oss;
    std::vector<double> spa(max_j + 1, 0.0);       // 稠密累加器
    std::vector<int> spa_indices;                 // 记录当前行非零位置
    std::vector<bool> spa_set(max_j + 1, false);  // 快速标记位

    size_t a_ptr = 0;
    while (a_ptr < A_owned.size()) {
        int curr_i = A_owned[a_ptr].r;
        spa_indices.clear();

        // 计算当前行 C_i,*
        while (a_ptr < A_owned.size() && A_owned[a_ptr].r == curr_i) {
            int k = A_owned[a_ptr].c;
            double av = A_owned[a_ptr].v;
            if (k <= max_k) {
                for (size_t b_idx = b_row_ptr[k]; b_idx < b_row_ptr[k+1]; ++b_idx) {
                    int j = b_cols_vals[b_idx].first;
                    double bv = b_cols_vals[b_idx].second;
                    if (!spa_set[j]) {
                        spa_set[j] = true;
                        spa[j] = av * bv;
                        spa_indices.push_back(j);
                    } else {
                        spa[j] += av * bv;
                    }
                }
            }
            a_ptr++;
        }

        // 提取 Top-K
        int actual_k = std::min((int)spa_indices.size(), topK);
        if (actual_k > 0) {
            // 使用 nth_element 将最大的 k 个放到前面
            std::nth_element(spa_indices.begin(), spa_indices.begin() + actual_k - 1, spa_indices.end(),
                [&](int j1, int j2) {
                    if (spa[j1] != spa[j2]) return spa[j1] > spa[j2];
                    return j1 < j2;
                });
            
            // 局部排序前 k 个
            std::sort(spa_indices.begin(), spa_indices.begin() + actual_k,
                [&](int j1, int j2) {
                    if (spa[j1] != spa[j2]) return spa[j1] > spa[j2];
                    return j1 < j2;
                });

            oss << curr_i;
            for (int k = 0; k < actual_k; ++k) {
                int j = spa_indices[k];
                oss << " " << j << ":" << spa[j];
            }
            oss << "\n";
        }

        // 重置 SPA (只重置修改过的部分，复杂度与该行非零元数成正比)
        for (int j : spa_indices) {
            spa[j] = 0.0;
            spa_set[j] = false;
        }
    }

    double t_end = MPI_Wtime();

    ComputeResult res;
    res.local_txt = oss.str();
    res.t_shuffle = (t_shuffle_a - t_start);
    res.t_compute = t_end - t_shuffle_a;
    res.t_row_reduce = 0; 
    return res;
}