#!/usr/bin/env python3
# A minimal GGUF v3 writer for tests: metadata + tensor map only, no tensor data
# (qz_gguf::open reads the metadata and the tensor map, never the data).
# Names follow the pinned qwen4exp spec: llama.cpp "model: qwen4" (#33626, merged
# 2026-12-03) — see gguf-py/gguf/constants.py MODEL_TENSORS and conversion/qwen4exp.py.
import struct, sys

def s(x):  b = x.encode(); return struct.pack("<Q", len(b)) + b
def u32(x): return struct.pack("<I", x)
def u64(x): return struct.pack("<Q", x)

GGUF_TYPE = {"u32": 4, "f32": 6, "str": 8, "bool": 7, "array": 9}

class GGUF:
    def __init__(self):
        self.kvs = []      # (key, typename, value)
        self.tensors = []  # (name, [ne...], type_str)
    def add(self, k, t, v): self.kvs.append((k, t, v))
    def add_array(self, k, t, vals): self.kvs.append((k, "array-" + t, vals))
    def tensor(self, name, ne, ty="F32"): self.tensors.append((name, ne, ty))
    def finish(self, path, align=32):
        out = b"GGUF" + u32(3) + u64(len(self.tensors)) + u64(len(self.kvs))
        for k, t, v in self.kvs:
            arr = t.startswith("array-")
            et = t.split("-")[1] if arr else t
            out += s(k) + u32(GGUF_TYPE["array"] if arr else GGUF_TYPE[t])
            if arr:
                out += u32(GGUF_TYPE[et]) + u64(len(v))
                for e in v: out += u32(e) if et == "u32" else struct.pack("<f", e)
            elif t == "u32": out += u32(v)
            elif t == "f32": out += struct.pack("<f", v)
            elif t == "bool": out += struct.pack("<B", 1 if v else 0)
            elif t == "str": out += s(v)
        GGML = {"F32": 0, "F16": 1, "Q8_0": 8}
        for name, ne, ty in self.tensors:
            out += s(name) + u32(len(ne)) + b"".join(u64(n) for n in ne) + u32(GGML[ty])
            out += u64(0)   # offset: unused by the metadata reader
        pad = (-len(out)) % align
        out += b"\0" * pad
        with open(path, "wb") as f: f.write(out)

if __name__ == "__main__":
    # dense Qwen4 shape: qwen4exp keys, n_expert absent (the loader's n_expert == 0 path),
    # compress ratios on the indexed (full-attention) layers only, PLE absent.
    D, HC, LR, NFF, HQ, HKV, HD = 5120, 4, 320, 14336, 24, 4, 256
    NL = 40
    g = GGUF()
    g.add("general.architecture", "str", "qwen4exp")
    g.add("general.name", "str", "fake-qwen4exp-probe")
    g.add("qwen4exp.embedding_length", "u32", D)
    g.add("qwen4exp.block_count", "u32", NL)
    g.add("qwen4exp.attention.head_count", "u32", HQ)
    g.add("qwen4exp.attention.head_count_kv", "u32", HKV)
    g.add("qwen4exp.attention.key_length", "u32", HD)
    g.add("qwen4exp.attention.layer_norm_rms_epsilon", "f32", 1e-6)
    g.add("qwen4exp.ssm.conv_kernel", "u32", 4)
    g.add("qwen4exp.ssm.inner_size", "u32", 8192)
    g.add("qwen4exp.ssm.state_size", "u32", 128)
    g.add("qwen4exp.ssm.time_step_rank", "u32", 48)
    g.add("qwen4exp.ssm.group_count", "u32", 16)
    g.add("qwen4exp.hyper_connection.count", "u32", HC)
    g.add("qwen4exp.hyper_connection.low_rank", "u32", LR)
    g.add("qwen4exp.attention.indexer.head_count", "u32", 16)
    g.add("qwen4exp.attention.indexer.key_length", "u32", 256)
    g.add("qwen4exp.attention.indexer.top_k", "u32", 2048)
    # ratio on the indexed (full-attention) layers, 0 on linear, plus the MTP entry
    g.add_array("qwen4exp.attention.compress_ratios", "u32",
                [0 if (i + 1) % 4 else 4 for i in range(NL)] + [4])
    g.add("qwen4exp.nextn_predict_layers", "u32", 1)
    g.add_array("qwen4exp.attention.recurrent_layers", "u32",
                [i for i in range(NL) if (i + 1) % 4])
    # top-level: embedding, output, the final hyper-connection mixer (there is no output_norm)
    g.tensor("token_embd.weight", [D, 248320])
    g.tensor("output.weight", [D, 248320])
    g.tensor("output_hc_norm.weight", [D, HC])
    g.tensor("output_hc_down.weight", [LR, HC * D])
    g.tensor("output_hc_up.weight", [HC * D, LR])
    for il in range(NL + 1):    # the MTP block (blk.NL) is a full attention+QSA+FFN layer too
        # GR: per layer two mixers, merged down+inject (one tensor) plus the split forms
        g.tensor(f"blk.{il}.hc_attn_norm.weight", [D, HC])
        g.tensor(f"blk.{il}.hc_attn_down.weight", [LR, HC * D])
        g.tensor(f"blk.{il}.hc_attn_up.weight", [HC * D, LR])
        g.tensor(f"blk.{il}.hc_attn_inject.weight", [HC, HC * D])
        g.tensor(f"blk.{il}.hc_ffn_norm.weight", [D, HC])
        g.tensor(f"blk.{il}.hc_ffn_down_inject.weight", [LR + HC, HC * D])   # merged pair
        g.tensor(f"blk.{il}.hc_ffn_up.weight", [HC * D, LR])
        # linear-attention layer: GDN, with the attn-named input projections (merged or split)
        if (il + 1) % 4 != 0 and il < NL:
            g.tensor(f"blk.{il}.attn_qkv_gate.weight", [3 * HQ * HD, D])      # GDN merged input pair
            g.tensor(f"blk.{il}.attn_qkv.weight", [3 * HQ * HD, D])
            g.tensor(f"blk.{il}.attn_gate.weight", [HQ * HD, D])
            g.tensor(f"blk.{il}.ssm_conv1d.weight", [D, 8192])
            g.tensor(f"blk.{il}.ssm_beta_alpha.weight", [8192, 96])
            g.tensor(f"blk.{il}.ssm_a.weight", [D, 4096])
            g.tensor(f"blk.{il}.ssm_dt.weight", [D, 96])
            g.tensor(f"blk.{il}.ssm_norm.weight", [D])
            g.tensor(f"blk.{il}.ssm_out.weight", [D, 8192])
        if (il + 1) % 4 == 0 or il == NL:      # indexed_attention layer: attention + QSA indexer
            g.tensor(f"blk.{il}.attn_q.weight", [HQ * 2 * HD, D])   # [q|gate] interleaved per head
            g.tensor(f"blk.{il}.attn_q_norm.weight", [HQ, HD])
            g.tensor(f"blk.{il}.attn_k.weight", [HKV * HD, D])
            g.tensor(f"blk.{il}.attn_k_norm.weight", [HKV, HD])
            g.tensor(f"blk.{il}.attn_v.weight", [HKV * HD, D])
            g.tensor(f"blk.{il}.attn_output.weight", [D, HQ * HD])
            g.tensor(f"blk.{il}.indexer.q_proj.weight", [16 * 256, D])
            g.tensor(f"blk.{il}.indexer.k_proj.weight", [256, D])
            g.tensor(f"blk.{il}.indexer.q_norm.weight", [16, 256])
            g.tensor(f"blk.{il}.indexer.k_norm.weight", [256])
        else:                      # linear layer: dense FFN (the #33626 path)
            g.tensor(f"blk.{il}.ffn_gate.weight", [NFF, D])
            g.tensor(f"blk.{il}.ffn_up.weight", [NFF, D])
            g.tensor(f"blk.{il}.ffn_down.weight", [D, NFF])
    # the MTP head on top of its full layer: eh_proj over enorm(e) x hnorm(h) per stream
    g.tensor(f"blk.{NL}.nextn.eh_proj.weight", [D, 2 * D])
    g.tensor(f"blk.{NL}.nextn.enorm.weight", [D])
    g.tensor(f"blk.{NL}.nextn.hnorm.weight", [D, HC])
    g.tensor(f"blk.{NL}.nextn.hc_head_norm.weight", [D, HC])
    g.tensor(f"blk.{NL}.nextn.hc_head_down.weight", [LR, HC * D])
    g.tensor(f"blk.{NL}.nextn.hc_head_up.weight", [HC * D, LR])
    g.finish(sys.argv[1] if len(sys.argv) > 1 else "/tmp/fake-qwen4exp.gguf")
    print("wrote", sys.argv[1] if len(sys.argv) > 1 else "/tmp/fake-qwen4exp.gguf")
