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
#include <atomic>
#include <thread>
#include <immintrin.h>
#include <omp.h>
#include <sched.h>
#include <sys/socket.h>
#include <arpa/inet.h>

int g_sock = -1;

constexpr double POWER_LIMIT = 600.0;
constexpr double POWER_GUARD = 15.0;
constexpr int POWER_SAMPLE_MS = 5;
constexpr int POWER_THROTTLE_US_HIGH = 1000;
constexpr int POWER_THROTTLE_US_LOW = 200;
constexpr int64_t POWER_CHECK_MASK = 4095;
std::atomic<int> g_throttle_us(0);

void init_power_client() {
    // Connections are opened per query to avoid blocking the server.
}

bool query_power(double& cpu, double& other) {
    int sock = socket(AF_INET, SOCK_STREAM, 0);
    if (sock < 0) return false;
    struct sockaddr_in serv_addr;
    serv_addr.sin_family = AF_INET;
    serv_addr.sin_port = htons(19937);
    if (inet_pton(AF_INET, "127.0.0.1", &serv_addr.sin_addr) <= 0) {
        close(sock);
        return false;
    }
    if (connect(sock, (struct sockaddr *)&serv_addr, sizeof(serv_addr)) < 0) {
        close(sock);
        return false;
    }
    const char* msg = "GET\n";
    if (send(sock, msg, strlen(msg), MSG_NOSIGNAL) <= 0) {
        close(sock);
        return false;
    }
    char buffer[128] = {0};
    int valread = read(sock, buffer, sizeof(buffer) - 1);
    close(sock);
    if (valread <= 0) return false;
    if (sscanf(buffer, "%lf %lf", &cpu, &other) != 2) return false;
    return true;
}

void power_monitor(std::atomic<bool>& done) {
    while (!done.load(std::memory_order_relaxed)) {
        double cpu = 0.0;
        double other = 0.0;
        int throttle = 0;
        if (query_power(cpu, other)) {
            double total = cpu + other;
            if (total > POWER_LIMIT) {
                throttle = POWER_THROTTLE_US_HIGH;
            } else if (total > POWER_LIMIT - POWER_GUARD) {
                throttle = POWER_THROTTLE_US_LOW;
            }
        }
        g_throttle_us.store(throttle, std::memory_order_relaxed);
        std::this_thread::sleep_for(std::chrono::milliseconds(POWER_SAMPLE_MS));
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
    __mmask8 valid_mask;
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
        batches[b].valid_mask = (batches[b].valid_patterns == 8)
            ? (__mmask8)0xFF
            : (__mmask8)((1u << batches[b].valid_patterns) - 1u);
        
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
    std::atomic<bool> power_done(false);
    std::thread power_thread([&power_done]() { power_monitor(power_done); });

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
                
                int64_t count_begin = my_start + PATTERN_LEN - 1;
                if (count_begin < PATTERN_LEN - 1) count_begin = PATTERN_LEN - 1;
                int64_t pre_end = std::min(my_end, count_begin);

                // 处理自己负责的文本块（不计数阶段）
                for (int64_t i = my_start; i < pre_end; ++i) {
                    if ((i & POWER_CHECK_MASK) == 0) {
                        int us = g_throttle_us.load(std::memory_order_relaxed);
                        if (us > 0) usleep(us);
                    }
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

                // 处理计数阶段
                for (int64_t i = pre_end; i < my_end; ++i) {
                    if ((i & POWER_CHECK_MASK) == 0) {
                        int us = g_throttle_us.load(std::memory_order_relaxed);
                        if (us > 0) usleep(us);
                    }
                    int c = text[i] - 'a';
                    for (int32_t b = 0; b < num_batches; ++b) {
                        __m512i mask = batches[b].char_mask[c];
                        __m512i old_R0 = R0[b];
                        R0[b] = _mm512_or_si512(_mm512_slli_epi64(R0[b], 1), mask);
                        R1[b] = _mm512_and_si512(
                            _mm512_or_si512(_mm512_slli_epi64(R1[b], 1), mask),
                            _mm512_slli_epi64(old_R0, 1)
                        );

                        __m512i matched = _mm512_and_si512(R1[b], match_bit);
                        __mmask8 mm = _mm512_cmpeq_epi64_mask(matched, zero);
                        mm &= batches[b].valid_mask;
                        total_matches += _mm_popcnt_u32(mm);
                    }
                }
            }
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count() / 1000.0;
    power_done.store(true, std::memory_order_relaxed);
    if (power_thread.joinable()) power_thread.join();

    int out_fd = open(argv[3], O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd >= 0) {
        write(out_fd, &total_matches, sizeof(total_matches));
        close(out_fd);
    }

    std::cout << "Time: " << duration << "s" << std::endl;
    return 0;
}
