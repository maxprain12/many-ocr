@echo off
mkdir data\real\sroie data\real\cord 2>nul
set S=https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE/resolve/main
set C=https://huggingface.co/datasets/naver-clova-ix/cord-v2/resolve/main/data
curl.exe -fL --retry 3 -o data/real/sroie/README.md %S%/README.md
curl.exe -fL --retry 3 -o data/real/sroie/NOTICE %S%/NOTICE
curl.exe -fL --retry 3 -o data/real/sroie/test.parquet %S%/data/test-00000-of-00001.parquet
curl.exe -fL --retry 3 -o data/real/sroie/train.parquet %S%/data/train-00000-of-00001.parquet
curl.exe -fL --retry 3 -o data/real/cord/test.parquet %C%/test-00000-of-00001-9c204eb3f4e11791.parquet
curl.exe -fL --retry 3 -o data/real/cord/validation.parquet %C%/validation-00000-of-00001-cc3c5779fe22e8ca.parquet
