#include <iostream>
#include <vector>
#include <fstream>
#include <chrono>
#include <numeric>
#include <algorithm>
#include <iomanip>
#include <cstring>

// 定义维度常量
const int M = 256; // Batch Size
const int N = 512; // Padded Code Length
const int K = 256; // Padded Check Nodes

// 计时辅助宏
#define TICK(x) auto x##_start = std::chrono::high_resolution_clock::now();
#define TOCK(x) auto x##_end = std::chrono::high_resolution_clock::now(); \
                std::chrono::duration<double, std::milli> x##_diff = x##_end - x##_start;

// 读取二进制文件到 vector
template <typename T>
bool read_bin_file(const std::string& filename, std::vector<T>& buffer, size_t size) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        std::cerr << "Error: Cannot open file " << filename << std::endl;
        return false;
    }
    buffer.resize(size);
    file.read(reinterpret_cast<char*>(buffer.data()), size * sizeof(T));
    return file.good();
}

// -----------------------------------------------------------
// 核心：C++ 模拟 LDPC 译码
// -----------------------------------------------------------
void cpu_simulate_ldpc(std::vector<int8_t>& current_bits, 
                       const std::vector<int8_t>& H_transposed, 
                       int max_iter) {
    
    std::cout << "Starting C++ Simulation for " << max_iter << " iterations..." << std::endl;

    // H_transposed 是 [N][K], 我们把它视为一维数组，索引为 n*K + k
    // bits 是 [M][N], 索引为 m*N + n

    // 预分配内存，避免循环内分配
    std::vector<int8_t> syndromes(M * K, 0);
    std::vector<int32_t> votes(M * N, 0); // 投票数可能大于1，用int32

    TICK(total);

    for (int iter = 0; iter < max_iter; ++iter) {
        TICK(iter_step);

        // =================================================================
        // Step 1: 计算校验子 (Syndrome) = Bits * H_transposed % 2
        // [M, N] x [N, K] -> [M, K]
        // =================================================================
        // 清零 syndromes
        std::fill(syndromes.begin(), syndromes.end(), 0);

        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) {
                int32_t sum = 0;
                for (int n = 0; n < N; ++n) {
                    // sum += bits[m, n] * H_t[n, k]
                    sum += current_bits[m * N + n] & H_transposed[n * K + k];
                }
                syndromes[m * K + k] = sum % 2;
            }
        }

        // =================================================================
        // Step 2: 检查收敛 (Row Check Sum)
        // =================================================================
        int converged_count = 0;
        std::vector<bool> row_converged(M, false);

        for (int m = 0; m < M; ++m) {
            int row_sum = 0;
            for (int k = 0; k < K; ++k) {
                row_sum += syndromes[m * K + k];
            }
            if (row_sum == 0) {
                row_converged[m] = true;
                converged_count++;
            }
        }

        if (converged_count == M) {
             TOCK(iter_step);
             std::cout << "  >> Simulation converged at iteration " << iter << std::endl;
             std::cout << "  [Time] Iter " << iter << ": " << iter_step_diff.count() << " ms" << std::endl;
             break;
        }

        // =================================================================
        // Step 3: 计算投票 (Votes) = Syndromes * H
        // 注意：H 是 H_transposed 的转置。 H [K, N] -> H[k, n] = H_t[n, k]
        // [M, K] x [K, N] -> [M, N]
        // =================================================================
        std::fill(votes.begin(), votes.end(), 0);

        for (int m = 0; m < M; ++m) {
            // 如果该行已经收敛，为了加速可以跳过计算 (Python版没跳过，但这里优化一下也可以)
            // 为了严格对齐 Python 逻辑，我们这里不跳过计算，只在翻转时跳过
            for (int n = 0; n < N; ++n) {
                int32_t sum = 0;
                for (int k = 0; k < K; ++k) {
                    // H[k][n] == H_t[n][k]
                    // sum += syndromes[m, k] * H_t[n, k]
                    // 注意：这里是普通乘加，不是模2
                    if (syndromes[m * K + k] == 1 && H_transposed[n * K + k] == 1) {
                        sum++;
                    }
                }
                votes[m * N + n] = sum;
            }
        }

        // =================================================================
        // Step 4: 比特翻转 (Flipping Logic)
        // =================================================================
        TICK(flip);
        
        for (int m = 0; m < M; ++m) {
            if (row_converged[m]) continue;

            // 1. 找最大值
            int32_t max_val = -1;
            // 这是一个行指针，指向 votes 的第 m 行起始位置
            const int32_t* row_votes_ptr = &votes[m * N]; 
            
            for (int n = 0; n < N; ++n) {
                if (row_votes_ptr[n] > max_val) {
                    max_val = row_votes_ptr[n];
                }
            }

            // 2. 翻转
            if (max_val > 0) {
                for (int n = 0; n < N; ++n) {
                    if (row_votes_ptr[n] == max_val) {
                        // XOR 翻转: 0->1, 1->0
                        current_bits[m * N + n] ^= 1; 
                    }
                }
            }
        }

        TOCK(flip);
        TOCK(iter_step);

        std::cout << "  [Iteration " << std::setw(2) << iter << "] "
                  << "Total: " << std::fixed << std::setprecision(4) << iter_step_diff.count() << " ms "
                  << "| (Flip Step only: " << flip_diff.count() << " ms)" << std::endl;
    }

    TOCK(total);
    std::cout << "\nTotal C++ LDPC Decoding Time: " << total_diff.count() << " ms" << std::endl;
}

int main() {
    // 1. 准备数据容器
    std::vector<int8_t> x1_gm; // [M * N]
    std::vector<int8_t> x2_gm; // [N * K]

    // 2. 读取文件 (假设你的 Python 脚本已经生成了这些文件在 input/ 目录下)
    std::cout << "Loading ./input/x1_gm.bin ..." << std::endl;
    if (!read_bin_file("./input/x1_gm.bin", x1_gm, M * N)) return -1;

    std::cout << "Loading ./input/x2_gm.bin ..." << std::endl;
    if (!read_bin_file("./input/x2_gm.bin", x2_gm, N * K)) return -1;
    
    // 3. 运行仿真
    // 注意：x1_gm 会在函数内被修改（In-place 翻转），所以如果需要保留原数据请先拷贝
    cpu_simulate_ldpc(x1_gm, x2_gm, 20);

    return 0;
}