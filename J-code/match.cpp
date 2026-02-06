// Solution for approximate pattern matching with 1 mismatch allowed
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
#include <sched.h>
#include <sys/socket.h>
#include <arpa/inet.h>

/* ==================== 功耗监测 ==================== */
int g_sock = -1;

void init_power_client() {
    g_sock = socket(AF_INET, SOCK_STREAM, 0);
    if (g_sock < 0) return;

    struct sockaddr_in serv_addr;
    serv_addr.sin_family = AF_INET;
    serv_addr.sin_port = htons(19937);

    if (inet_pton(AF_INET, "127.0.0.1", &serv_addr.sin_addr) <= 0) {
        close(g_sock);
        g_sock = -1;
        return;
    }

    if (connect(g_sock, (struct sockaddr *)&serv_addr, sizeof(serv_addr)) < 0) {
        close(g_sock);
        g_sock = -1;
    }
}

std::pair<double, double> get_power() {
    if (g_sock < 0) return {0.0, 0.0};

    const char* msg = "GET\n";
    send(g_sock, msg, strlen(msg), 0);

    char buffer[128] = {0};
    int valread = read(g_sock, buffer, 128);

    if (valread > 0) {
        double cpu, other;
        sscanf(buffer, "%lf %lf", &cpu, &other);
        return {cpu, other};
    }
    return {0.0, 0.0};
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

const int PATTERN_LEN = 64;
const int NUM_CHUNKS = 8;  // 64字节分成8块，每块8字节
const int CHUNK_SIZE = 8;

// 哈希索引配置
const int HASH_BLOCK_SIZE = 4;  // 哈希块大小（字节）
const int NUM_HASH_BLOCKS = 16; // 64字节分成16块
const uint32_t HASH_TABLE_SIZE = 16384;  // 哈希表大小
const int MAX_CANDIDATES = 4096;  // 候选缓冲区大小

// CPU 亲和性设置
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

    if (!f) {
        return;  // 静默失败
    }

    char buf[256];
    if (!fgets(buf, sizeof(buf), f)) {
        fclose(f);
        return;
    }
    fclose(f);
    size_t len = strlen(buf);
    if (len > 0 && buf[len-1] == '\n') buf[len-1] = '\0';

    std::vector<int> cpus = parse_cpu_range(buf);
    if (cpus.empty()) return;

    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    for (int cpu : cpus) {
        CPU_SET(cpu, &cpuset);
    }

    sched_setaffinity(0, sizeof(cpuset), &cpuset);
}

// AVX-512 快速匹配检查
inline bool is_match(const uint8_t* text, const uint8_t* pattern) {
    __m512i text_vec = _mm512_loadu_si512((const __m512i*)text);
    __m512i pat_vec = _mm512_loadu_si512((const __m512i*)pattern);
    __mmask64 eq_mask = _mm512_cmpeq_epi8_mask(text_vec, pat_vec);
    return _mm_popcnt_u64(eq_mask) >= 63;  // 至少63个字符匹配
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <text_file> <pattern_file> <output_file>" << std::endl;
        return 1;
    }

    fix_cpu_affinity();  // 设置CPU亲和性
    init_power_client();  // 初始化功耗监测

    MappedFile f_pat(argv[2]);
    const uint8_t* p_ptr = (const uint8_t*)f_pat.data;
    uint32_t K = *(uint32_t*)p_ptr;
    p_ptr += 4;

    // 分块存储模式串（8字节块）+ 哈希索引
    struct PatternChunks {
        uint64_t chunks[NUM_CHUNKS];  // 每块8字节
        const uint8_t* data;
        uint32_t hash_blocks[NUM_HASH_BLOCKS];  // 哈希块签名
    };

    // 倒排哈希表：hash_value -> vector<(pattern_id, block_id)>
    std::vector<std::pair<uint32_t, uint8_t>> hash_table[HASH_TABLE_SIZE];

    std::vector<PatternChunks> patterns(K);
    for (uint32_t k = 0; k < K; ++k) {
        patterns[k].data = p_ptr + k * PATTERN_LEN;
        for (int c = 0; c < NUM_CHUNKS; ++c) {
            patterns[k].chunks[c] = *(uint64_t*)(patterns[k].data + c * CHUNK_SIZE);
        }
        // 计算哈希签名
        for (int h = 0; h < NUM_HASH_BLOCKS; ++h) {
            patterns[k].hash_blocks[h] = *(const uint32_t*)(patterns[k].data + h * HASH_BLOCK_SIZE);
        }
    }

    // 构建倒排哈希索引（使用前4个哈希块）
    for (uint32_t k = 0; k < K; ++k) {
        for (int h = 0; h < 4; ++h) {
            uint32_t hash_val = patterns[k].hash_blocks[h] % HASH_TABLE_SIZE;
            hash_table[hash_val].push_back({k, (uint8_t)h});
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
            std::vector<uint32_t> candidates_buf(MAX_CANDIDATES);
            std::vector<uint8_t> checked(K, 0);  // 大小为K，不是固定2048

            #pragma omp for schedule(static, 32768)
            for (uint64_t i = 0; i < text_windows; ++i) {
                const uint8_t* current_text = text + i;

                // 每10000个窗口检查一次功耗
                if (i % 10000 == 0 && g_sock >= 0) {
                    auto power = get_power();
                    double total_power = power.first + power.second;
                    // 如果总功耗超过550W，短暂休眠
                    if (total_power > 550.0) {
                        usleep(1000);  // 休眠1ms
                    }
                }

                int num_candidates = 0;

                // 使用哈希索引快速筛选候选模式串
                for (int h = 0; h < 4; ++h) {
                    uint32_t text_hash = *(const uint32_t*)(current_text + h * HASH_BLOCK_SIZE);
                    uint32_t hash_idx = text_hash % HASH_TABLE_SIZE;

                    for (const auto& entry : hash_table[hash_idx]) {
                        uint32_t pid = entry.first;
                        uint8_t block_id = entry.second;
                        if (patterns[pid].hash_blocks[block_id] == text_hash) {
                            if (num_candidates < MAX_CANDIDATES) {
                                candidates_buf[num_candidates++] = pid;
                            }
                        }
                    }
                }

                // 去重并验证候选
                if (num_candidates > 0) {
                    for (int j = 0; j < num_candidates; ++j) {
                        uint32_t pid = candidates_buf[j];
                        if (!checked[pid]) {
                            checked[pid] = 1;
                            // 快速过滤
                            int mismatches = 0;
                            for (int c = 0; c < NUM_CHUNKS; ++c) {
                                uint64_t text_chunk = *(uint64_t*)(current_text + c * CHUNK_SIZE);
                                if (text_chunk != patterns[pid].chunks[c]) {
                                    mismatches++;
                                    if (mismatches > 1) break;
                                }
                            }
                            if (mismatches <= 1 && is_match(current_text, patterns[pid].data)) {
                                local_matches++;
                            }
                        }
                    }
                    // 清空checked标记
                    for (int j = 0; j < num_candidates; ++j) {
                        checked[candidates_buf[j]] = 0;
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

    std::cout << "Time: " << duration << "s" << std::endl;

    if (g_sock >= 0) close(g_sock);
    return 0;
}
