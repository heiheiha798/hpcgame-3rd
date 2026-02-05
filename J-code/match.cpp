Executing in container match-test: cat /partition-data/match_fast2.cpp
#include <iostream>
#include <vector>
#include <cstdint>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <cstring>
#include <chrono>
#include <algorithm>
#include <immintrin.h>
#include <omp.h>

struct MappedFile {
    int fd; void* data; size_t size;
    MappedFile(const char* fn) {
        fd = open(fn, O_RDONLY);
        if (fd < 0) { perror("open"); exit(1); }
        struct stat sb; fstat(fd, &sb); size = sb.st_size;
        data = mmap(NULL, size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
        if (data == MAP_FAILED) { perror("mmap"); exit(1); }
    }
    ~MappedFile() { munmap(data, size); close(fd); }
};

const int PATTERN_LEN = 64;
const int NUM_CHUNKS = 8;  // 64字节分成8块，每块8字节
const int CHUNK_SIZE = 8;

// 用AVX-512检查是否匹配（不匹配≤1）
inline bool is_match(const uint8_t* text, const uint8_t* pattern) {
    __m512i text_vec = _mm512_loadu_si512((const __m512i*)text);
    __m512i pat_vec = _mm512_loadu_si512((const __m512i*)pattern);
    __mmask64 eq_mask = _mm512_cmpeq_epi8_mask(text_vec, pat_vec);
    return _mm_popcnt_u64(eq_mask) >= 63;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <text_file> <pattern_file> <output_file>" << std::endl;
        return 1;
    }

    MappedFile f_pat(argv[2]);
    const uint8_t* p_ptr = (const uint8_t*)f_pat.data;
    uint32_t K = *(uint32_t*)p_ptr;
    p_ptr += 4;

    // 分块存储模式串（8字节块）
    struct PatternChunks {
        uint64_t chunks[NUM_CHUNKS];  // 每块8字节
        const uint8_t* data;
    };

    std::vector<PatternChunks> patterns(K);
    for (uint32_t k = 0; k < K; ++k) {
        patterns[k].data = p_ptr + k * PATTERN_LEN;
        for (int c = 0; c < NUM_CHUNKS; ++c) {
            patterns[k].chunks[c] = *(uint64_t*)(patterns[k].data + c * CHUNK_SIZE);
        }
    }

    MappedFile f_text(argv[1]);
    const uint8_t* t_ptr = (const uint8_t*)f_text.data;
    uint64_t N = *(uint64_t*)t_ptr;
    const uint8_t* text = t_ptr + 8;

    auto start_time = std::chrono::high_resolution_clock::now();

    uint64_t total_matches = 0;

    if (N >= PATTERN_LEN) {
        uint64_t text_windows = N - PATTERN_LEN + 1;

        #pragma omp parallel
        {
            uint64_t local_matches = 0;
            uint32_t fast_candidates[128];  // 栈上分配，避免动态分配
            int num_candidates;

            #pragma omp for schedule(static, 65536)
            for (uint64_t i = 0; i < text_windows; ++i) {
                const uint8_t* current_text = text + i;
                num_candidates = 0;

                // 分块快速过滤（8字节块）
                for (uint32_t k = 0; k < K; ++k) {
                    int mismatches = 0;
                    for (int c = 0; c < NUM_CHUNKS; ++c) {
                        uint64_t text_chunk = *(uint64_t*)(current_text + c * CHUNK_SIZE);
                        if (text_chunk != patterns[k].chunks[c]) {
                            mismatches++;
                            if (mismatches > 1) break;
                        }
                    }
                    if (mismatches <= 1 && num_candidates < 128) {
                        fast_candidates[num_candidates++] = k;
                    }
                }

                // 对候选模式串进行完整验证
                for (int j = 0; j < num_candidates; ++j) {
                    if (is_match(current_text, patterns[fast_candidates[j]].data)) {
                        local_matches++;
                    }
                }
            }

            #pragma omp atomic
            total_matches += local_matches;
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count() / 1000.0;

    int out_fd = open(argv[3], O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd >= 0) {
        write(out_fd, &total_matches, sizeof(total_matches));
        close(out_fd);
    } else {
        perror("Output file open failed");
    }

    std::cout << "Total matches: " << total_matches << std::endl;
    std::cout << "Time: " << duration << "s" << std::endl;

    return 0;
}
