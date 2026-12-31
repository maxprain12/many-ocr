Trained weights of many-ocr-19 (fast: lines, read_e, big_c, fix_a) and many-ocr-16 (accurate: all but read_e and big_c), under the PolyForm Noncommercial License 1.0.0 like the code (up to version 0.3.0, MIT). Trained on SROIE and CORU / ReceiptSense (both CC BY 4.0) and on synthetic lines; read_e also on lines with a decimal comma of the Portuguese invoices and receipts of Cruz and Castelli ([1](https://zenodo.org/records/7213544), [2](https://zenodo.org/records/6371710), CC BY 4.0) and on amounts of the first two whose decimal dot was redrawn as a comma; CORD was never trained on.

The synthetic lines of many-ocr-19 and many-ocr-16 (and of many-ocr-12, the fast mode until version 0.2.0) were drawn with texts from [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), which are licensed [CC BY-SA](https://en.wikipedia.org/wiki/Wikipedia:Copyrights).

| File | Research name | SHA-256 |
|---|---|---|
| lines.onnx | det2 | 6f7d34ea8f5a072fa53565407a1922c4ced84fc82fe34f096351be94816560e9 |
| read_a.onnx | pb_10_q8 | d4bd99a1f690f25ba6ae1442d26bdb40332b3411f3fe4a3cf9dbc6aed3916778 |
| read_b.onnx | hz_11_q8 | 060154a3dbd08f7978a1a00332fabe0cfdbf075b0339120d915343cc5fb63a3c |
| read_c.onnx | pf_10_q8 | ea3ccae4133a8c06a532619d86461baa34ee02010f76500bb2f6d20f83754c78 |
| read_d.onnx | hy_11_q8 | 1986ff8fe7da7ce3c2978bf5fcbdc32aec3acc4a7f117180e20f9088ecde763a |
| read_e.onnx | cm_11_q8 | 5f48f3be22bc4f2ae67554071e24dd8dc87f6bc33ac50e0a38378d6340db515c |
| big_a.onnx | pb_b_q8 | ba18268b07d23f01374fbb9ec1a94933f33ab737f93ee6e64f51d16ecdf46b25 |
| big_b.onnx | pf_b_q8 | dcd18eec4cd606374a1864fea637f4e3dcf3173529c384b9691573cbd97580e9 |
| big_c.onnx | gx_b_q8 | e5c0c9ea62bf4f3c14d785355240e75451b935bd1a2ed03a1bc4e8313ddb1daf |
| fix_a.onnx | pb_diff_s0 | 7b97724196ea6210751067bc46d8caf563870c1c11dffd0fafcea1d772e505c7 |
| fix_b.onnx | pf_diff_s0 | d52bb303370eecee292146c88569cc7f0e5832f3a112cbe0606211eeaa92d3ae |
