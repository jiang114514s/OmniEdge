"""用近无损的 Q8_0 版当尺子，测量两版转换器把 Q4_K 转成 Q4_0 后的精度差异。

为什么需要这个工具（而不是只比"两个文件是否逐字节一致"）：
  * 往返测试（encoder->decoder）只能证明编码器与解码器**自洽**。
    如果两边用了同一个错误的 block 布局，往返误差照样很小，测试照样通过。
  * 判据必须来自外部真值。这里用同一份权重导出的 Q8_0 .omniex 当参考
    （Q8_0 每 32 个权重 34 字节，量化噪声 ~1/254，远小于 Q4_0 的 1/8），
    分别计算每个候选 .omniex 反量化后与参考的相对 L2 误差。
    误差小的那版才是真正正确的反量化。

用法：
    python tools/audit_requant_accuracy.py REF.q8.omniex A.q4.omniex [B.q4.omniex ...]
"""
import struct
import sys

import numpy as np

Q4_0_DT = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])
Q8_0_DT = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])


def read_dir(path):
    with open(path, "rb") as f:
        head = f.read(256)
        assert head[:6] == b"OMNIEX", f"{path}: bad magic {head[:8]!r}"
        meta_len = struct.unpack_from("<Q", head, 48)[0]
        n_tensors = struct.unpack_from("<I", head, 40)[0]
        f.seek(256 + meta_len)
        entries = {}
        for _ in range(n_tensors):
            raw = f.read(64)
            name = raw[:28].split(b"\x00")[0].decode("utf-8", "replace")
            dtype, role, n_elem, off, nbytes, gs, _r = struct.unpack_from("<IIQQQHH", raw, 28)
            entries[name] = dict(dtype=dtype, n_elem=n_elem, offset=off, nbytes=nbytes)
    return entries


def read_tensor(path, ent):
    with open(path, "rb") as f:
        f.seek(ent["offset"])
        return f.read(ent["nbytes"])


def decode(buf, dtype, n_elem):
    if dtype == 2:      # Q4_0
        b = np.frombuffer(buf, dtype=Q4_0_DT)
        d = b["d"].astype(np.float32)
        qs = b["qs"].astype(np.int16)
        lo = (qs & 0x0F) - 8
        hi = ((qs >> 4) & 0x0F) - 8
        return (np.concatenate([lo, hi], axis=1).astype(np.float32) * d[:, None]).reshape(-1)[:n_elem]
    if dtype == 3:      # Q8_0
        b = np.frombuffer(buf, dtype=Q8_0_DT)
        d = b["d"].astype(np.float32)
        return (b["qs"].astype(np.float32) * d[:, None]).reshape(-1)[:n_elem]
    if dtype == 0:      # F32
        return np.frombuffer(buf, dtype="<f4")[:n_elem].copy()
    if dtype == 1:      # F16
        return np.frombuffer(buf, dtype="<f2")[:n_elem].astype(np.float32)
    raise ValueError(f"unsupported dtype {dtype}")


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    ref_path = sys.argv[1]
    cands = sys.argv[2:]

    ref_dir = read_dir(ref_path)
    cand_dirs = [(p, read_dir(p)) for p in cands]

    # 只比较重编码类张量（attn/ffn 权重），参考里是 Q8_0 的那些
    names = sorted(n for n in ref_dir
                   if n.endswith(".weight") and "norm" not in n
                   and ref_dir[n]["dtype"] == 3)
    print(f"参考: {ref_path}  ({len(ref_dir)} 张量, 参与比对 {len(names)})")
    print()

    hdr = f"{'tensor':28s}" + "".join(f"{p.split(chr(92))[-1][:22]:>24s}" for p in cands)
    print(hdr)
    print("-" * len(hdr))

    totals = {p: [] for p in cands}
    for n in names:
        ref = decode(read_tensor(ref_path, ref_dir[n]), ref_dir[n]["dtype"], ref_dir[n]["n_elem"])
        rn = float(np.sqrt(np.mean(ref.astype(np.float64) ** 2))) or 1.0
        line = f"{n:28s}"
        for p, d in cand_dirs:
            if n not in d:
                line += f"{'MISSING':>24s}"
                continue
            v = decode(read_tensor(p, d[n]), d[n]["dtype"], d[n]["n_elem"])
            # 相对 RMS 误差：把 L2 误差除以参考自身的 RMS，避免小权重张量被
            # 绝对值误导（norm 权重和 ffn_down 的量级差几十倍）
            err = float(np.sqrt(np.mean((v.astype(np.float64) - ref.astype(np.float64)) ** 2))) / rn
            totals[p].append(err)
            line += f"{err:>24.6f}"
        print(line)

    print()
    print("汇总（越小越好）:")
    for p, d in cand_dirs:
        e = np.array(totals[p])
        if e.size == 0:
            continue
        print(f"  {p}")
        print(f"    平均相对 RMS 误差 : {e.mean():.6f}")
        print(f"    中位数            : {np.median(e):.6f}")
        print(f"    最差              : {e.max():.6f}")
    if len(cand_dirs) >= 2:
        a = np.array(totals[cands[0]])
        b = np.array(totals[cands[1]])
        if a.size and b.size:
            better = "A" if a.mean() < b.mean() else "B"
            print(f"\n  => {'A' if better=='A' else 'B'} 更准（{cands[0]} vs {cands[1]}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
