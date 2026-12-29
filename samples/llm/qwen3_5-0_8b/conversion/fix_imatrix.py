"""The llama.cpp converter now fuses attn_qkv+attn_gate -> attn_qkv_gate and ssm_beta+ssm_alpha -> ssm_beta_alpha,
but a downloaded imatrix may still use the old names. An imatrix entry only describes the *input* activations of a
weight (one value per input column), and the fused parts share the same input, so the old entry is valid as is."""
import sys
from gguf import GGUFReader, GGUFWriter, GGUFValueType
src, model, dst = sys.argv[1:4]
r = GGUFReader(src)
have = {t.name: t for t in r.tensors}
want = {t.name: t for t in GGUFReader(model).tensors}
w = GGUFWriter(dst, "imatrix")
for k, f in r.fields.items():
    if k.startswith("GGUF.") or k == "general.architecture": continue
    vt = f.types[0]
    w.add_key_value(k, f.contents(), vt, f.types[-1] if vt == GGUFValueType.ARRAY else None)
for n, t in have.items(): w.add_tensor(n, t.data.copy())
added = 0
for n, t in want.items():
    for new, old in (("attn_qkv_gate", "attn_qkv"), ("ssm_beta_alpha", "ssm_beta")):
        if f".{new}." in n and n + ".in_sum2" not in have:
            o = n.replace(new, old)
            assert int(have[o + ".in_sum2"].shape[0]) == int(t.shape[0]), n
            for s in (".in_sum2", ".counts"): w.add_tensor(n + s, have[o + s].data.copy())
            added += 1
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("added", added, "entries")
