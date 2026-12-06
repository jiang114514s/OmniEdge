"""复核子代理报的「线程扩展性 0.92×，不是 1.12×」。

它用的是 build\\ci_cpp\\omni_cli.exe（06:07 编的，早于 omni_graph.cpp 13:53），
那是**改动前的二进制**。我这几轮用的 t1_on.exe 是 13:54 编的。

两者都可能对，只是测的代码不同。这里用**当前源码编的**二进制重测，
并明确记录用什么二进制、什么状态，避免再次混淆。
"""
import json
import os
import subprocess as sp

EXE = r"C:\omni_build\OmniEdge\build\t1_on.exe"
MODEL = r"C:\omni_build\models\real.omniex"

print(f"binary: {EXE}")
import pathlib
st = os.stat(EXE)
import datetime
print(f"  size={st.st_size} B, mtime={datetime.datetime.fromtimestamp(st.st_mtime):%H:%M:%S}")
print()

rows = {}
for t in (1, 2, 4, 8):
    env = dict(os.environ)
    env["OMNI_THREADS"] = str(t)
    r = sp.run([EXE, "bench-median", MODEL, "8", "24", "3"],
               capture_output=True, text=True, errors="replace", env=env)
    # bench-median 输出形如 JSON lines
    cand = [l for l in r.stdout.split("\n") if "tok_per_sec" in l]
    if not cand:
        # 退回 bench
        r = sp.run([EXE, "bench", MODEL, "8", "24"],
                   capture_output=True, text=True, errors="replace", env=env)
        cand = [l for l in r.stdout.split("\n") if "tok_per_sec" in l]
    if cand:
        d = json.loads(cand[0])
        rows[t] = d.get("tok_per_sec_median") or d.get("tok_per_sec")

print("=== 线程扩展性（当前源码，t1_on.exe）===")
for t, v in rows.items():
    print(f"  {t}T: {v:.2f} tok/s")
if 1 in rows and 4 in rows:
    print()
    print(f"  1T -> 4T: {rows[4]/rows[1]:.2f}x")
if 1 in rows and 8 in rows:
    print(f"  1T -> 8T: {rows[8]/rows[1]:.2f}x")
print()
print("注意：机器有两种吞吐状态。如果本次落在慢态，绝对值会低，")
print("但**同一批次内的比值**仍然可比。跨批次比值不可比。")
