template<typename T>
class LdpcFlipping {
public:
    __aicore__ inline LdpcFlipping() {}
    
    __aicore__ inline void Init(GM_ADDR votesGM, GM_ADDR bitsGM, GM_ADDR outputGM, 
                                uint32_t totalRows, uint32_t rowLen, 
                                AscendC::TPipe* pipe) {
        m_votesGM = votesGM;
        m_bitsGM = bitsGM;
        m_outputGM = outputGM;
        m_totalRows = totalRows;
        m_rowLen = rowLen;
        m_pipe = pipe;
        
        m_lenBurstAligned = AscendC::AlignUp(rowLen, 32); 

        // 1. 队列初始化
        m_pipe->InitBuffer(Q_Votes, 2, m_lenBurstAligned * sizeof(int32_t));
        m_pipe->InitBuffer(Q_Bits, 2, m_lenBurstAligned * sizeof(int8_t));
        m_pipe->InitBuffer(Q_Out, 2, m_lenBurstAligned * sizeof(int8_t));
        
        // 2. 计算 Buffer 初始化 (统一使用 float 大小，保证空间足够复用)
        // 576 * 4 bytes = 2304 bytes，足够大
        m_pipe->InitBuffer(B_Calc, m_lenBurstAligned * sizeof(float)); 
        m_pipe->InitBuffer(B_Calc_Original, m_lenBurstAligned * sizeof(float));
        m_pipe->InitBuffer(reduceBuffer, m_lenBurstAligned * sizeof(float));
        
        // 3. Mask Buffer
        // Compare 生成的位图大小为 576/8 = 72 Bytes
        // 申请 128 Bytes，足够容纳且满足对齐要求
        m_pipe->InitBuffer(selMaskBuffer, 128);
        m_pipe->InitBuffer(B_Scalar, 128);

        bitsGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(m_bitsGM) , m_totalRows * m_rowLen);
        votesGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(m_votesGM), m_totalRows * m_rowLen);
    }

    __aicore__ inline void Process() {
        for (int i = 0; i < m_totalRows; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int index) {
        AscendC::LocalTensor<int32_t> votesLocal = Q_Votes.AllocTensor<int32_t>();
        AscendC::LocalTensor<int8_t> bitsLocal = Q_Bits.AllocTensor<int8_t>();
        AscendC::DataCopy(votesLocal, votesGlobal[index * m_rowLen], m_lenBurstAligned);
        AscendC::DataCopy(bitsLocal, bitsGlobal[index * m_rowLen], m_lenBurstAligned);
        Q_Votes.EnQue(votesLocal);
        Q_Bits.EnQue(bitsLocal);
    }

    __aicore__ inline void Compute(int index) {
        AscendC::LocalTensor<int32_t> votesLocal = Q_Votes.DeQue<int32_t>();
        AscendC::LocalTensor<int8_t> bitsLocal = Q_Bits.DeQue<int8_t>();
        AscendC::LocalTensor<int8_t> outLocal = Q_Out.AllocTensor<int8_t>();
        
        // --- 内存规划与复用 ---
        // 1. B_Calc_Original: 
        //    初始: 存放 votes(Float)
        //    复用: 存放 oneTensor(Float)
        //    复用: 存放 xor_bits(Int16)
        // 2. B_Calc: 
        //    初始: 存放 maxVal(Float)
        //    复用: 存放 maskElement(Float)
        //    复用: 存放 xor_mask(Int16) 
        //    复用: 存放 xor_out(Int16)
        // 3. reduceBuffer: 
        //    初始: 存放 tempFloat(ReduceMax临时)
        //    复用: 存放 zeroTensor(Float)
        //    复用: 存放 tempHalf(Half)
        
        AscendC::LocalTensor<float> votesFloat = B_Calc_Original.Get<float>();
        AscendC::LocalTensor<float> maxValScalar = B_Scalar.Get<float>();
        AscendC::LocalTensor<float> maxValTensor = B_Calc.Get<float>();
        AscendC::LocalTensor<float> tempFloat = reduceBuffer.Get<float>();
        
        // 【修正】: Get<uint8_t>() 不带参数，表示获取 Buffer 起始地址
        // 这样拥有完整的 128 Bytes 空间，足够存放 72 Bytes 的数据
        AscendC::LocalTensor<uint8_t> selMask = selMaskBuffer.Get<uint8_t>(); 

        // --- Step 1: 查找最大值并生成 Bit Mask ---
        AscendC::Cast(votesFloat, votesLocal, AscendC::RoundMode::CAST_NONE, m_rowLen);
        
        AscendC::ReduceMax(maxValScalar, votesFloat, tempFloat, m_rowLen, false);
        AscendC::PipeBarrier<PIPE_V>(); // 必须加屏障确保标量写入完成
        
        float maxVal = maxValScalar.GetValue(0);
        AscendC::Duplicate(maxValTensor, maxVal, m_rowLen);
        
        // 生成 Bit Mask (576 bits -> 72 bytes)
        AscendC::Compare(selMask, votesFloat, maxValTensor, AscendC::CMPMODE::EQ, m_rowLen);
        
        if(AscendC::GetBlockIdx() == 0 && index == 1){
             AscendC::DumpTensor(votesFloat, 52, m_rowLen);
             AscendC::DumpTensor(maxValTensor, 53, m_rowLen);
             AscendC::DumpTensor(selMask, 54, 72); // selMask 是压缩位图
        }

        // --- Step 2: Select 扩展 Mask (Bit -> Float) ---
        // 此时 votesFloat(B_Calc_Original) 和 tempFloat(reduceBuffer) 已用完，开始复用
        AscendC::LocalTensor<float> oneTensor = B_Calc_Original.Get<float>(); // 复用 B_Calc_Original
        AscendC::LocalTensor<float> zeroTensor = reduceBuffer.Get<float>();   // 复用 reduceBuffer
        AscendC::LocalTensor<float> maskElement = B_Calc.Get<float>();        // 复用 B_Calc (覆盖 maxValTensor)

        AscendC::Duplicate(zeroTensor, (float)0.0, m_rowLen);
        AscendC::Duplicate(oneTensor, (float)1.0, m_rowLen);

        // 使用模式 2，selMask 连续消耗每一位
        AscendC::Select(maskElement, selMask, oneTensor, zeroTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, m_rowLen);

        // --- Step 3: 准备 XOR 操作数 (Float -> Int16) ---
        // 将 Float Mask (0.0/1.0) 转为 Int16 Mask (0/1)
        // 复用 B_Calc 存放结果，Cast 支持 In-place (Float->Int16 数据量变小，安全)
        AscendC::LocalTensor<int16_t> xor_mask = B_Calc.Get<int16_t>(); 
        AscendC::Cast(xor_mask, maskElement, AscendC::RoundMode::CAST_RINT, m_rowLen);
        
        // 准备 bits (Int8 -> Half -> Int16)
        // 此时 zeroTensor(reduceBuffer) 和 oneTensor(B_Calc_Original) 已用完，继续复用
        AscendC::LocalTensor<half> tempHalf = reduceBuffer.Get<half>();           // 复用 reduceBuffer
        AscendC::LocalTensor<int16_t> xor_bits = B_Calc_Original.Get<int16_t>(); // 复用 B_Calc_Original

        AscendC::Cast(tempHalf, bitsLocal, AscendC::RoundMode::CAST_NONE, m_rowLen); // Int8 -> Half
        AscendC::Cast(xor_bits, tempHalf, AscendC::RoundMode::CAST_RINT, m_rowLen);  // Half -> Int16

        // --- Step 4: 执行 XOR ---
        AscendC::LocalTensor<int16_t> xor_out = B_Calc.Get<int16_t>(); // 复用 B_Calc (覆盖 xor_mask)
        // XOR 需要一个临时 Buffer (大小与 mask 相当)
        // 我们可以复用 selMaskBuffer (它有 128B，足够大)
        AscendC::LocalTensor<uint8_t> xorTmp = selMaskBuffer.Get<uint8_t>(); 
        AscendC::Xor(xor_out, xor_bits, xor_mask, xorTmp, m_rowLen);

        // --- Step 5: 结果写回 (Int16 -> Half -> Int8) ---
        // 复用 reduceBuffer 存放 tempHalf
        AscendC::LocalTensor<half> outHalf = reduceBuffer.Get<half>();
        AscendC::Cast(outHalf, xor_out, AscendC::RoundMode::CAST_NONE, m_rowLen);
        AscendC::Cast(outLocal, outHalf, AscendC::RoundMode::CAST_NONE, m_rowLen);

        Q_Out.EnQue(outLocal);
        Q_Votes.FreeTensor(votesLocal);
        Q_Bits.FreeTensor(bitsLocal);
    }

    __aicore__ inline void CopyOut(int index) {
        AscendC::LocalTensor<int8_t> outLocal = Q_Out.DeQue<int8_t>();
        AscendC::DataCopy(bitsGlobal[index * m_rowLen], outLocal, m_lenBurstAligned);
        Q_Out.FreeTensor(outLocal);
    }

private:
    AscendC::TPipe* m_pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> Q_Votes;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> Q_Bits;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> Q_Out;
    
    // 3个主要计算 Buffer，每个都足够存一行 float (2304 Bytes)
    AscendC::TBuf<AscendC::TPosition::VECCALC> B_Calc;
    AscendC::TBuf<AscendC::TPosition::VECCALC> B_Calc_Original;
    AscendC::TBuf<AscendC::TPosition::VECCALC> reduceBuffer;
    
    AscendC::TBuf<AscendC::TPosition::VECCALC> selMaskBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> B_Scalar;
    
    AscendC::GlobalTensor<int8_t> bitsGlobal;
    AscendC::GlobalTensor<int32_t> votesGlobal;
    GM_ADDR m_votesGM;
    GM_ADDR m_bitsGM;
    GM_ADDR m_outputGM;
    uint32_t m_totalRows;
    uint32_t m_rowLen;
    uint32_t m_lenBurstAligned;
};