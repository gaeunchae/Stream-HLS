#!/usr/bin/env python3
"""Copy an artifact design (src, tb, data) into a headroom variant dir and
patch the testbench copy so that, right after forward(), every argument of
forward() is dumped (raw float32) to $HR_OUT. The artifact's own pass/fail
check (abs diff > 0.1 -> assert) is left untouched.
usage: setup_variant.py <artifact_hls_dir> <kernel> <dest_dir>"""
import os, re, shutil, sys
src, k, dst = sys.argv[1:4]
os.makedirs(os.path.join(dst, "src"), exist_ok=True)
shutil.copy(os.path.join(src, "src", f"{k}.cpp"), os.path.join(dst, "src", f"{k}.cpp"))
if os.path.exists(os.path.join(dst, "data")):
    shutil.rmtree(os.path.join(dst, "data"))
shutil.copytree(os.path.join(src, "data"), os.path.join(dst, "data"))
shutil.copy(os.path.join(src, "..", "hls", "hls.tcl") if False else os.path.join(src, "hls.tcl"),
            os.path.join(dst, "hls.artifact.tcl"))
shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hls_template.tcl"),
            os.path.join(dst, "hls.tcl"))
tb = open(os.path.join(src, "src", f"{k}_tb.cpp")).read()
m = re.search(r"^(\s*)forward\(([^)]*)\);\s*$", tb, re.M)
assert m, "forward() call not found"
args = [a.strip() for a in m.group(2).split(",")]
dump = [m.group(0).rstrip(),
        '  { const char* hr_out = getenv("HR_OUT");',
        '    if (hr_out) { std::ofstream hr_ofs(hr_out, std::ios::binary);']
for a in args:
    dump.append(f'      hr_ofs.write((const char*){a}, sizeof({a}));')
dump += ['    } }']
tb = tb[:m.start()] + "\n".join(dump) + tb[m.end():]
open(os.path.join(dst, "src", f"{k}_tb.cpp"), "w").write(tb)
print(dst, "args:", args)
