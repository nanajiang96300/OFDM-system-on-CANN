./ascendc_kernels_bbit
md5sum output/*.bin
python3 scripts/verify_result_cutoff.py output/output.bin output/golden.bin