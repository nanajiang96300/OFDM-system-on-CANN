## 目录结构介绍
```
├── MatmulInvocationNeo
│   ├── cmake                       // 编译工程文件
│   ├── scripts
│   │   ├── gen_data.py             // 输入数据和真值数据生成脚本文件
│   │   └── verify_result.py        // 验证输出数据和真值数据是否一致的验证脚本
│   ├── CMakeLists.txt              // 编译工程文件
│   ├── data_utils.h                // 数据读入写出函数
│   ├── main.cpp                    // 主函数，调用算子的应用程序，含CPU域及NPU域调用
│   ├── matmul_custom.cpp           // 算子kernel实现
│   ├── matmul_custom_tiling.cpp    // 算子tiling实现
│   └── run.sh                      // 编译运行算子的脚本
```
## 代码实现介绍
本样例中实现的是[M, K, N]固定为[512, 512, 1024]的Matmul算子。
- kernel实现  
  Matmul算子的数学表达式为：
  $$
  C = (A * B) mod 2
  $$
  其中A的形状为[256, 288], B的形状为[288, 576], C的形状为[256, 576]。 其中A为比特流，每288bit为一个batch；B为LDPC编码矩阵
- scripts   
  gen_data.py生成256*288的数据流（int8），右矩阵读取了LDPC编码矩阵（WIMAX_288_576_G_RAW.bin）

  