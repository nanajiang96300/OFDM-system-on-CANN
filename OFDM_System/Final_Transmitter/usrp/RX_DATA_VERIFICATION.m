%% 验证仿真数据
clc;clear;
%% 参数设置
NFFT = 256;
n_symbol = 298;
M = 64;               
% 子载波索引
protect_sub_index = [-128:-122,-3:3,122:127] + 129;
pilot_sub_index = [-117,-103,-89,-75,-57,-39,-25,-11,11,25,39,57,75,89,103,117] + 129;
data_sub_index = setdiff(1:256,union(protect_sub_index,pilot_sub_index));
n_pilot_sub=length(pilot_sub_index);
pilot_seq = ZC_sequence(3,n_pilot_sub);
n_data_sub = length(data_sub_index);
nbit = n_symbol * n_data_sub * log2(M);
x_bit = idinput(nbit, 'prbs', [0 1], [0 1]);

%% 读取数据并解调
load('output.mat');
% OFDM解调
rx_signal_reshape = reshape(output,NFFT,n_symbol);
rx_signal_fft = (1/sqrt(NFFT))*fft(rx_signal_reshape);
% 信道均衡
rx_pilot = repmat(pilot_seq.',1,n_symbol)./rx_signal_fft(pilot_sub_index,:);
rx_data = rx_signal_fft(data_sub_index,:);
H_reci=interp1(pilot_sub_index,rx_pilot,1:NFFT,'linear','extrap');
rx_data_eq = rx_data.*H_reci(data_sub_index,:);
rx_eq_flatten = rx_data_eq(:);
scatterplot(rx_eq_flatten);
% QAM解调
rx_demod = qamdemod(rx_eq_flatten/sqrt(3/2/(M-1)),M,'Gray');
rx_bit = de2bi(rx_demod,'left-msb');
rx_bit = rx_bit(:);
% 计算误码率
ber = sum(abs(rx_bit-x_bit))/length(x_bit);
fprintf('误码率为:%f\n',ber);