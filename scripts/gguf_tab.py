#!/usr/bin/env python3
"""Stdlib-only GGUF reader: header KV (raw bytes span) + tensor table. Used by splice tooling."""
import struct, mmap
SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def _rd(m, p, t):
    if t == 8:
        n = struct.unpack_from("<Q", m, p)[0]; return bytes(m[p+8:p+8+n]).decode("utf8","replace"), p+8+n
    if t == 9:
        et, n = struct.unpack_from("<IQ", m, p); p += 12; out = []
        for _ in range(n):
            v, p = _rd(m, p, et); out.append(v)
        return out, p
    f = {0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"<B",10:"<Q",11:"<q",12:"<d"}[t]
    return struct.unpack_from(f, m, p)[0], p + SZ[t]
def parse(path):
    f = open(path, "rb"); m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    magic, ver, nt, nkv = struct.unpack_from("<4sIQQ", m, 0); assert magic == b"GGUF" and ver == 3
    p = 24; kv = {}
    for _ in range(nkv):
        n = struct.unpack_from("<Q", m, p)[0]; k = bytes(m[p+8:p+8+n]).decode(); p += 8+n
        t = struct.unpack_from("<I", m, p)[0]; p += 4; v, p = _rd(m, p, t); kv[k] = (t, v)
    ts = []
    for _ in range(nt):
        n = struct.unpack_from("<Q", m, p)[0]; name = bytes(m[p+8:p+8+n]).decode(); p += 8+n
        nd = struct.unpack_from("<I", m, p)[0]; p += 4
        dims = struct.unpack_from("<%dQ" % nd, m, p); p += 8*nd
        ty, off = struct.unpack_from("<IQ", m, p); p += 12
        ts.append(dict(name=name, dims=dims, type=ty, off=off))
    al = kv.get("general.alignment", (4, 32))[1]
    data = (p + al - 1)//al*al
    order = sorted(range(len(ts)), key=lambda i: ts[i]["off"])
    for j, i in enumerate(order):
        end = ts[order[j+1]]["off"] if j+1 < len(order) else len(m) - data
        ts[i]["size"] = end - ts[i]["off"]
    return dict(m=m, f=f, ts=ts, kv=kv, data=data, tab_start=None, align=al, hdr_end=p, n=len(m))
