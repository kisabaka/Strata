#!/usr/bin/env python3
"""Write a tiny random Muse-Glimmer GGUF for engine tests.

It keeps the real model's tokenizer (copied byte for byte from a real Muse-Glimmer GGUF) and its layer
structure, with small sizes, so a reference runtime and strata-muse-glimmer can be compared on a file that
loads in seconds and needs no large GPU.

  make_tiny_gguf.py <real-muse-glimmer.gguf> <out.gguf> [--layers 8] [--embd 256] [--ff 768]
                    [--heads 4] [--kv-heads 2] [--head-dim 32] [--window 16] [--seed 1]

Standard library only.
"""
import argparse
import os
import random
import struct
import sys

T = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
GGUF_F32, GGUF_Q8_0 = 0, 8
ALIGN = 32


def read_kvs(path):
    """Return {key: (type, raw_value_bytes)} for every metadata key of a GGUF, values kept verbatim."""
    f = open(path, 'rb')

    def rd(fmt):
        return struct.unpack('<' + fmt, f.read(struct.calcsize(fmt)))[0]

    def skip_str():
        f.seek(rd('Q'), 1)

    def skip_val(t):
        if t in T:
            f.seek(struct.calcsize(T[t]), 1)
        elif t == 8:
            skip_str()
        elif t == 9:
            et, n = rd('I'), rd('Q')
            if et in T:
                f.seek(struct.calcsize(T[et]) * n, 1)
            else:
                for _ in range(n):
                    skip_val(et)
        else:
            raise ValueError('unknown GGUF value type %d' % t)

    if f.read(4) != b'GGUF':
        raise ValueError('not a GGUF file: ' + path)
    rd('I'); rd('Q')
    nkv = rd('Q')
    out = {}
    for _ in range(nkv):
        key = f.read(rd('Q')).decode('utf-8')
        t = rd('I')
        a = f.tell()
        skip_val(t)
        b = f.tell()
        f.seek(a)
        out[key] = (t, f.read(b - a))
    return out


def s(x):
    b = x.encode('utf-8')
    return struct.pack('<Q', len(b)) + b


def kv(key, t, raw):
    return s(key) + struct.pack('<I', t) + raw


def kv_u32(key, v):
    return kv(key, 4, struct.pack('<I', v))


def kv_f32(key, v):
    return kv(key, 6, struct.pack('<f', v))


def kv_str(key, v):
    return kv(key, 8, s(v))


def kv_bool_arr(key, vals):
    return kv(key, 9, struct.pack('<IQ', 7, len(vals)) + bytes(1 if v else 0 for v in vals))


def q8_0(rng, n_out, n_in):
    """Random Q8_0 matrix [n_out rows, n_in cols]: per 32 values an fp16 scale then 32 int8."""
    nb = n_in // 32
    d = 1.0 / (73.0 * (n_in ** 0.5))
    out = bytearray()
    for _ in range(n_out):
        qs = rng.randbytes(nb * 32)
        for b in range(nb):
            out += struct.pack('<e', d * (0.5 + rng.random()))
            out += qs[b * 32:(b + 1) * 32]
    return bytes(out)


def f32_vec(rng, n, base=1.0, spread=0.25):
    return struct.pack('<%df' % n, *[base + spread * (rng.random() - 0.5) for _ in range(n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('real')
    ap.add_argument('out')
    ap.add_argument('--layers', type=int, default=8)
    ap.add_argument('--embd', type=int, default=256)
    ap.add_argument('--ff', type=int, default=768)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--kv-heads', type=int, default=2)
    ap.add_argument('--head-dim', type=int, default=32)
    ap.add_argument('--window', type=int, default=16)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--pad-dims', action='store_true', help='write every shape with 4 entries, padded with 1s, as some real files do')
    a = ap.parse_args()
    for v in (a.embd, a.ff, a.heads * a.head_dim, a.kv_heads * a.head_dim):
        if v % 32:
            sys.exit('every matrix input width must be a multiple of 32')
    rng = random.Random(a.seed)
    real = read_kvs(a.real)
    arch = 'muse-glimmer'
    vocab_t, vocab_raw = real['tokenizer.ggml.tokens']
    n_vocab = struct.unpack('<Q', vocab_raw[4:12])[0]
    pattern = [(i % 4) != 3 for i in range(a.layers)]  # three sliding-window layers, then a global one

    meta = [
        kv_str('general.architecture', arch),
        kv_str('general.name', 'Muse-Glimmer-tiny-random'),
        kv_u32(arch + '.block_count', a.layers),
        kv_u32(arch + '.context_length', 4096),
        kv_u32(arch + '.embedding_length', a.embd),
        kv_u32(arch + '.feed_forward_length', a.ff),
        kv_u32(arch + '.attention.head_count', a.heads),
        kv_u32(arch + '.attention.head_count_kv', a.kv_heads),
        kv_f32(arch + '.rope.freq_base', 500000.0),
        kv_f32(arch + '.attention.layer_norm_rms_epsilon', 1e-5),
        kv_u32(arch + '.attention.key_length', a.head_dim),
        kv_u32(arch + '.attention.value_length', a.head_dim),
        kv_f32(arch + '.final_logit_softcapping', 20.0),
        kv_f32(arch + '.logit_scale', 1.0 / (a.embd ** 0.5) * 16.0),
        kv_u32(arch + '.attention.sliding_window', a.window),
        kv_bool_arr(arch + '.attention.sliding_window_pattern', pattern),
        kv_u32('general.quantization_version', 2),
        kv_u32('general.file_type', 7),
    ]
    for key, (t, raw) in real.items():
        if key.startswith('tokenizer.'):
            meta.append(kv(key, t, raw))

    qd, kd = a.heads * a.head_dim, a.kv_heads * a.head_dim
    tensors = []  # (name, dims in GGUF order (cols first), type, bytes)

    def mat(name, n_in, n_out):
        tensors.append((name, [n_in, n_out], GGUF_Q8_0, q8_0(rng, n_out, n_in)))

    def vec(name, n):
        tensors.append((name, [n], GGUF_F32, f32_vec(rng, n)))

    mat('token_embd.weight', a.embd, n_vocab)
    mat('output.weight', a.embd, n_vocab)
    vec('output_norm.weight', a.embd)
    for i in range(a.layers):
        p = 'blk.%d.' % i
        vec(p + 'attn_norm.weight', a.embd)
        vec(p + 'post_attention_norm.weight', a.embd)
        mat(p + 'attn_q.weight', a.embd, qd)
        mat(p + 'attn_k.weight', a.embd, kd)
        mat(p + 'attn_v.weight', a.embd, kd)
        mat(p + 'attn_output.weight', qd, a.embd)
        vec(p + 'attn_q_norm.weight', a.head_dim)
        vec(p + 'attn_k_norm.weight', a.head_dim)
        mat(p + 'attn_gate.weight', a.embd, qd)
        vec(p + 'ffn_norm.weight', a.embd)
        vec(p + 'post_ffw_norm.weight', a.embd)
        mat(p + 'ffn_gate.weight', a.embd, a.ff)
        mat(p + 'ffn_down.weight', a.ff, a.embd)
        mat(p + 'ffn_up.weight', a.embd, a.ff)

    head = b'GGUF' + struct.pack('<IQQ', 3, len(tensors), len(meta)) + b''.join(meta)
    infos, off = [], 0
    for name, dims, ty, data in tensors:
        if a.pad_dims:
            dims = dims + [1] * (4 - len(dims))
        infos.append(s(name) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims) +
                     struct.pack('<IQ', ty, off))
        off += (len(data) + ALIGN - 1) // ALIGN * ALIGN
    head += b''.join(infos)
    with open(a.out, 'wb') as f:
        f.write(head)
        f.write(b'\0' * ((-len(head)) % ALIGN))
        for _, _, _, data in tensors:
            f.write(data)
            f.write(b'\0' * ((-len(data)) % ALIGN))
    print('wrote %s: %d layers, width %d, vocab %d, %.1f MB' %
          (a.out, a.layers, a.embd, n_vocab, os.path.getsize(a.out) / 1e6))


if __name__ == '__main__':
    main()
