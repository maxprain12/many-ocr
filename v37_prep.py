"""Queue v37: the confirmation of the 75 % blend with new seeds. See CONFIRMATION in blend.py."""
from v36_prep import OLD, blend, folder, onnx

NEW = dict(read_a="hz_12", read_b="hz_13", read_c="hy_12", read_d="hy_13", big_a="hz12_b", big_b="hy12_b"); S = {k: f"mxc75{v}" for k, v in OLD.items()}
for k in OLD: blend(S[k], OLD[k], NEW[k], .75)
onnx(list(S.values()) + ["hz_13", "hy_13"]); folder("cf75", S); folder("cfjury", dict(read_b="hz_13", read_d="hy_13")); print("V37PREP")
