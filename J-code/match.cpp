// Text-chunk parallel Bitap: each thread processes a text chunk for all patterns
#include <iostream>
#include <vector>
#include <cstdint>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <cstring>
#include <chrono>
#include <immintrin.h>
#include <omp.h>
#include <sched.h>
#include <sys/socket.h>
#include <arpa/inet.h>

int g_sock = -1;

void init_power_client() {
    g_sock = socket(AF_INET, SOCK_STREAM, 0);
    if (g_sock < 0) return;
    struct sockaddr_in serv_addr;
    serv_addr.sin_family = AF_INET;
    serv_addr.sin_port = htons(19937);
    if (inet_pton(AF_INET, "127.0.0.1", &serv_addr.sin_addr) <= 0) {
        close(g_sock); g_sock = -1; return;
    }
    if (connect(g_sock, (struct sockaddr *)&serv_addr, sizeof(serv_addr)) < 0) {
        close(g_sock); g_sock = -1;
    }
}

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

std::vector<int> parse_cpu_range(const std::string& s) {
    std::vector<int> cpus;
    size_t start = 0;
    while (start < s.size()) {
        size_t comma = s.find(',', start);
        if (comma == std::string::npos) comma = s.size();
        std::string part = s.substr(start, comma - start);
        size_t dash = part.find('-');
        if (dash != std::string::npos) {
            int a = std::stoi(part.substr(0, dash));
            int b = std::stoi(part.substr(dash + 1));
            for (int i = a; i <= b; ++i) cpus.push_back(i);
        } else {
            cpus.push_back(std::stoi(part));
        }
        start = comma + 1;
    }
    return cpus;
}

void fix_cpu_affinity() {
    FILE* f = fopen("/sys/fs/cgroup/cpuset.cpus", "r");
    if (!f) f = fopen("/sys/fs/cgroup/cpuset.cpus.effective", "r");
    if (!f) f = fopen("/sys/fs/cgroup/cpuset/cpuset.cpus", "r");
    if (!f) { fprintf(stderr, "[AFFINITY] Cannot read cgroup cpuset\n"); return; }
    char buf[256];
    if (!fgets(buf, sizeof(buf), f)) { fclose(f); return; }
    fclose(f);
    size_t len = strlen(buf);
    if (len > 0 && buf[len-1] == '\n') buf[len-1] = '\0';
    fprintf(stderr, "[AFFINITY] Cgroup cpuset: %s\n", buf);

    std::vector<int> cpus = parse_cpu_range(buf);
    fprintf(stderr, "[AFFINITY] Parsed %zu CPUs\n", cpus.size());
    if (cpus.empty()) return;

    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    for (int cpu : cpus) CPU_SET(cpu, &cpuset);
    if (sched_setaffinity(0, sizeof(cpuset), &cpuset) == 0) {
        fprintf(stderr, "[AFFINITY] Successfully set affinity to %zu CPUs\n", cpus.size());
    }
    omp_set_num_threads(cpus.size());
}

const int PATTERN_LEN = 64;
const int ALPHABET_SIZE = 26;

struct alignas(64) BitapBatch8 {
    __m512i char_mask[ALPHABET_SIZE];
    int valid_patterns;
};

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <text> <patterns> <output>" << std::endl;
        return 1;
    }

    fix_cpu_affinity();
    init_power_client();

    MappedFile f_pat(argv[2]);
    const uint8_t* p_ptr = (const uint8_t*)f_pat.data;
    uint32_t K = *(uint32_t*)p_ptr;
    p_ptr += 4;

    int32_t num_batches = (K + 7) / 8;
    std::vector<BitapBatch8> batches(num_batches);
    
    __m512i all_ones = _mm512_set1_epi64(~0ULL);
    
    for (int32_t b = 0; b < num_batches; ++b) {
        for (int c = 0; c < ALPHABET_SIZE; c++) {
            batches[b].char_mask[c] = all_ones;
        }
        batches[b].valid_patterns = std::min(8, (int)(K - b * 8));
        
        for (int lane = 0; lane < batches[b].valid_patterns; ++lane) {
            const uint8_t* pat = p_ptr + (b * 8 + lane) * PATTERN_LEN;
            uint64_t masks[ALPHABET_SIZE];
            for (int c = 0; c < ALPHABET_SIZE; c++) masks[c] = ~0ULL;
            for (int j = 0; j < PATTERN_LEN; j++) {
                int c = pat[j] - 'a';
                masks[c] &= ~(1ULL << j);
            }
            for (int c = 0; c < ALPHABET_SIZE; c++) {
                uint64_t* ptr = (uint64_t*)&batches[b].char_mask[c];
                ptr[lane] = masks[c];
            }
        }
    }

    MappedFile f_text(argv[1]);
    const uint8_t* t_ptr = (const uint8_t*)f_text.data;
    uint64_t N = *(uint64_t*)t_ptr;
    const uint8_t* text = t_ptr + 8;

    auto start_time = std::chrono::high_resolution_clock::now();

    uint64_t total_matches = 0;
    const __m512i match_bit = _mm512_set1_epi64(1ULL << (PATTERN_LEN - 1));
    const __m512i zero = _mm512_setzero_si512();

    if (N >= PATTERN_LEN) {
        int num_threads = omp_get_max_threads();
        int64_t chunk_size = (N + num_threads - 1) / num_threads;
        
        #pragma omp parallel reduction(+:total_matches)
        {
            int tid = omp_get_thread_num();
            int64_t my_start = tid * chunk_size;
            int64_t my_end = std::min((int64_t)(tid + 1) * chunk_size, (int64_t)N);
            
            if (my_start < (int64_t)N) {
                // 为所有batch初始化状态
                std::vector<__m512i> R0(num_batches, all_ones);
                std::vector<__m512i> R1(num_batches, all_ones);
                
                // Warm up: 从 warmup_start 到 my_start
                int64_t warmup_start = (my_start >= PATTERN_LEN - 1) ? (my_start - PATTERN_LEN + 1) : 0;
                
                for (int64_t i = warmup_start; i < my_start; ++i) {
                    int c = text[i] - 'a';
                    for (int32_t b = 0; b < num_batches; ++b) {
                        __m512i mask = batches[b].char_mask[c];
                        __m512i old_R0 = R0[b];
                        R0[b] = _mm512_or_si512(_mm512_slli_epi64(R0[b], 1), mask);
                        R1[b] = _mm512_and_si512(
                            _mm512_or_si512(_mm512_slli_epi64(R1[b], 1), mask),
                            _mm512_slli_epi64(old_R0, 1)
                        );
                    }
                }
                
                // 处理自己负责的文本块
                for (int64_t i = my_start; i < my_end; ++i) {
                    int c = text[i] - 'a';
                    for (int32_t b = 0; b < num_batches; ++b) {
                        __m512i mask = batches[b].char_mask[c];
                        __m512i old_R0 = R0[b];
                        R0[b] = _mm512_or_si512(_mm512_slli_epi64(R0[b], 1), mask);
                        R1[b] = _mm512_and_si512(
                            _mm512_or_si512(_mm512_slli_epi64(R1[b], 1), mask),
                            _mm512_slli_epi64(old_R0, 1)
                        );
                        
                        if (i >= PATTERN_LEN - 1) {
                            int64_t match_pos = i - PATTERN_LEN + 1;
                            if (match_pos >= my_start) {
                                __m512i matched = _mm512_and_si512(R1[b], match_bit);
                                __mmask8 mm = _mm512_cmpeq_epi64_mask(matched, zero);
                                mm &= (1 << batches[b].valid_patterns) - 1;
                                total_matches += _mm_popcnt_u32(mm);
                            }
                        }
                    }
                }
            }
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count() / 1000.0;

    int out_fd = open(argv[3], O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd >= 0) {
        write(out_fd, &total_matches, sizeof(total_matches));
        close(out_fd);
    }

    std::cout << "Time: " << duration << "s" << std::endl;
    if (g_sock >= 0) close(g_sock);
    return 0;
}
