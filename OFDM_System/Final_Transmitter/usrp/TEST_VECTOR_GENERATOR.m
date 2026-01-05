%% 产生测试向量
clc;clear;
%% 参数设置
NFFT = 256;
NCP = 16;
n_symbol = 298;
M = 64;
%子载波索引
protect_sub_index = [-128:-122,-3:3,122:127] + 129;
pilot_sub_index = [-117,-103,-89,-75,-57,-39,-25,-11,11,25,39,57,75,89,103,117] + 129;
data_sub_index = setdiff(1:256,union(protect_sub_index,pilot_sub_index));
n_pilot_sub=length(pilot_sub_index);
pilot_seq = ZC_sequence(3,n_pilot_sub);
n_data_sub = length(data_sub_index);
nbit = n_symbol * n_data_sub * log2(M);

%% 数据生成
% 训练序列1 [CP,A,A]
sw1 = zeros(1,NFFT);
sw1(1:2:end) = sqrt(2) * [ZC_sequence(17,NFFT/2)];
pre1 = (sqrt(NFFT))* ifft(sw1,NFFT);
syncword1 = [pre1(end - NCP + 1:end) pre1];
% 训练序列2 [CP,B]
sw2 = ZC_sequence(23,NFFT);
pre2 = (sqrt(NFFT))* ifft(sw2,NFFT);
syncword2 = [pre2(end - NCP + 1:end) pre2];
% OFDM符号
x_bit = idinput(nbit, 'prbs', [0 1], [0 1]);
x_reshape=reshape(x_bit,length(x_bit)/log2(M),log2(M));
x_de=bi2de(x_reshape,'left-msb');
x_mod=qammod(x_de,M,'Gray');
x_mod_normed=sqrt(3/2/(M-1))*x_mod;

x_OFDM_symbol=zeros(NFFT,n_symbol);
x_OFDM_symbol(data_sub_index,:)=reshape(x_mod_normed,n_data_sub,n_symbol);
x_OFDM_symbol(protect_sub_index,:)=0;
x_OFDM_symbol(pilot_sub_index,:)=repmat(pilot_seq.',1,n_symbol);

X_IFFT=(sqrt(NFFT))*ifftshift(flipud(ifft(x_OFDM_symbol,NFFT)));
X_IFFT_CP=[X_IFFT(end - NCP + 1:end,:);X_IFFT];
X_IFFT_FLATTEN=X_IFFT_CP(:).';
tx_signal = [zeros(1,10),syncword1,syncword2,X_IFFT_FLATTEN,zeros(1,10)];
save('tx_signal.mat','tx_signal');