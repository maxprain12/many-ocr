@echo off
cd /d data\real\cord
set U=https://huggingface.co/datasets/naver-clova-ix/cord-v2/resolve/main/data
curl.exe -sSfL --retry 3 -o train0.parquet %U%/train-00000-of-00004-b4aaeceff1d90ecb.parquet
curl.exe -sSfL --retry 3 -o train1.parquet %U%/train-00001-of-00004-7dbbe248962764c5.parquet
curl.exe -sSfL --retry 3 -o train2.parquet %U%/train-00002-of-00004-688fe1305a55e5cc.parquet
curl.exe -sSfL --retry 3 -o train3.parquet %U%/train-00003-of-00004-2d0cd200555ed7fd.parquet
echo GETDONE
