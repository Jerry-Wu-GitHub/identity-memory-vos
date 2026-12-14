import shutil
import sys

path = sys.argv[1]
method_path = sys.argv[2]
src = open(path, encoding="utf-8").read()
method = open(method_path, encoding="utf-8").read()
a = src.find("    def _trace_probe_step(")
b = src.find("    def _encode_memory_in_output(", a)
if a < 0 or b < 0:
    raise SystemExit("no trace probe method")
shutil.copy(path, path + ".prebatch")
src = src[:a] + method + src[b:]
open(path, "w", encoding="utf-8").write(src)
print("PATCHED", path, len(src))
