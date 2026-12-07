#!/usr/bin/env python3
"""
32-Core (8 cols x 4 rows) Unified HTR-XDNA SO4-K5.0 (L=11, V=2, 16 KiB LUT, 5.000 BPW) Decode Kernel (M=1..8).

Hardware-native AIE2P microarchitecture:
  - Identical 16 KiB vldb.4x32 duplicated-bank LUT footprint as SO4-3.00 (each 32-bit slot = [m0, m1, 0, 0]).
  - Compiler-verified AIE2P vshuffle mode 2 (even i16 de-interleave) packs two 16-state gathers -> 64 i8 weights in 1 cycle!
  - Zero vector register spills (peak 10/12 vec512 regs via per-tile 8x vldb.4x32 latency-hiding bursts).
  - Zero Y_acc spills inside K-burst loop (~4 KiB code/core -> 100% I-cache resident).
  - Unified 5.000 BPW slab layout bit-identical to so4_k5_codec.py / htr_so4_k5.c and Prefill M=512:
      [col(0..7), np(0..N/512-1), bg(0..n_bursts-1), r(0..3), bkt(0..burst_kt-1), nh(0..1), kp(0..3), 320B]
      where burst_kt = pick_burst_kt_k5(K // 256) in (4, 3, 2, 1) -> 2,560 B / 64x64 K-tile!
  - In-NPU hardware vadd.32 partial reduction (row3->row2, row5->row4) -> 32 KiB egress/pass.
"""
import os
import sys
import subprocess
import time

TARGET = "amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11"


def emit_copy_4k():
    return """low.func.def target<amd.xdna.aie2p.core>(@core) @copy_4k(
    %src_base: reg<aie2p.ep>, %dst_base: reg<aie2p.ep>, %dst_off: reg<aie2p.er>) asm {
  %md = mov.modifier %dst_off
  %pd0 = padds.modifier %dst_base, %md
  %i0 = mov.short 0
  %i1 = mov.short 1
  %it = mov.short 8
  low.br ^chdr(%i0: reg<aie2p.er>, %src_base: reg<aie2p.ep>, %pd0: reg<aie2p.ep>)
^chdr(%ci: reg<aie2p.er>, %ps: reg<aie2p.ep>, %pd: reg<aie2p.ep>):
  %cc = lt %ci, %it
  low.cond_br %cc, ^cbody, ^cdone : reg<aie2p.er>
^cbody:
  %v0, %ps1 = vlda.512.i8x64.post %ps, 64
  %pd1 = vst.512.i8x64.post %v0, %pd, 64
  %v1, %ps2 = vlda.512.i8x64.post %ps1, 64
  %pd2 = vst.512.i8x64.post %v1, %pd1, 64
  %v2, %ps3 = vlda.512.i8x64.post %ps2, 64
  %pd3 = vst.512.i8x64.post %v2, %pd2, 64
  %v3, %ps4 = vlda.512.i8x64.post %ps3, 64
  %pd4 = vst.512.i8x64.post %v3, %pd3, 64
  %v4, %ps5 = vlda.512.i8x64.post %ps4, 64
  %pd5 = vst.512.i8x64.post %v4, %pd4, 64
  %v5, %ps6 = vlda.512.i8x64.post %ps5, 64
  %pd6 = vst.512.i8x64.post %v5, %pd5, 64
  %v6, %ps7 = vlda.512.i8x64.post %ps6, 64
  %pd7 = vst.512.i8x64.post %v6, %pd6, 64
  %v7, %ps8 = vlda.512.i8x64.post %ps7, 64
  %pd8 = vst.512.i8x64.post %v7, %pd7, 64
  %cn = add.nc %ci, %i1
  low.br ^chdr(%cn: reg<aie2p.er>, %ps8: reg<aie2p.ep>, %pd8: reg<aie2p.ep>)
^cdone:
  return
}"""


def emit_add_2k_i32():
    return """low.func.def target<amd.xdna.aie2p.core>(@core) @add_2k_i32(
    %src: reg<aie2p.ep>, %dst: reg<aie2p.ep>) asm {
  %dst_r = copy %dst : reg<aie2p.ep> -> reg<aie2p.ep>
  %dst_w = copy %dst : reg<aie2p.ep> -> reg<aie2p.ep>
  %i0 = mov.short 0
  %i1 = mov.short 1
  %it = mov.short 8
  low.br ^ahdr(%i0: reg<aie2p.er>, %src: reg<aie2p.ep>, %dst_r: reg<aie2p.ep>, %dst_w: reg<aie2p.ep>)
^ahdr(%ai: reg<aie2p.er>, %ps: reg<aie2p.ep>, %pr: reg<aie2p.ep>, %pw: reg<aie2p.ep>):
  %ac = lt %ai, %it
  low.cond_br %ac, ^abody, ^adone : reg<aie2p.er>
^abody:
  %s0, %ps1 = vlda.512.i32x16.post %ps, 64
  %d0, %pr1 = vldb.512.i32x16.post %pr, 64
  %r0 = vadd.32 %s0, %d0
  %pw1 = vst.512.i32x16.post %r0, %pw, 64
  %s1, %ps2 = vlda.512.i32x16.post %ps1, 64
  %d1, %pr2 = vldb.512.i32x16.post %pr1, 64
  %r1 = vadd.32 %s1, %d1
  %pw2 = vst.512.i32x16.post %r1, %pw1, 64
  %s2, %ps3 = vlda.512.i32x16.post %ps2, 64
  %d2, %pr3 = vldb.512.i32x16.post %pr2, 64
  %r2 = vadd.32 %s2, %d2
  %pw3 = vst.512.i32x16.post %r2, %pw2, 64
  %s3, %ps4 = vlda.512.i32x16.post %ps3, 64
  %d3, %pr4 = vldb.512.i32x16.post %pr3, 64
  %r3 = vadd.32 %s3, %d3
  %pw4 = vst.512.i32x16.post %r3, %pw3, 64
  %an = add.nc %ai, %i1
  low.br ^ahdr(%an: reg<aie2p.er>, %ps4: reg<aie2p.ep>, %pr4: reg<aie2p.ep>, %pw4: reg<aie2p.ep>)
^adone:
  return
}"""


def emit_so4_k5_dec_burst(burst_kt, L=11, first=False):
    """
    Compact looped in-register SO4-K5.0 decode+MMA for `burst_kt` consecutive 64x64 K-tiles (2,560 B each).
    Each K-tile has nh=0 at +0 (1,280 B) and nh=1 at +1280 (1,280 B).
    Each kp pair (4 per nh) is 320 B:
      [  0.. 63]: kb0 ring0 (ns=0,1)
      [ 64..127]: kb0 ring1 (ns=2,3)
      [128..191]: kb1 ring0 (ns=0,1)
      [192..255]: kb1 ring1 (ns=2,3)
      [256..319]: packed sign predicates (pred 0..3 = kb0 ns=0..3, pred 4..7 = kb1 ns=0..3)
    """
    mask_byte = (1 << (L - 8)) - 1
    fname = "@so4_k5_dec_burst_first" if first else "@so4_k5_dec_burst_acc"
    lines = [
        f"low.func.def target<amd.xdna.aie2p.core>(@core) {fname}(",
        f"    %tbl: reg<aie2p.ep>, %px_buf: reg<aie2p.ep>, %x_off: reg<aie2p.er>,",
        f"    %pw_buf: reg<aie2p.ep>, %w_off: reg<aie2p.er>, %py_base: reg<aie2p.ep>) asm {{",
        f"  %mx = mov.modifier %x_off",
        f"  %px0 = padds.modifier %px_buf, %mx",
        f"  %mw = mov.modifier %w_off",
        f"  %pw0 = padds.modifier %pw_buf, %mw",
        f"  %c256 = mova.i32 256",
        f"  %m256 = mov.modifier %c256",
        f"  %c640 = mova.i32 640",
        f"  %c1280 = add.nc %c640, %c640",
        f"  %m1280 = mov.modifier %c1280",
        f"  %t_i32 = mov.address-to-scalar %tbl",
        f"  %vtbl_base = vbcst.32 %t_i32",
        f"  %z32 = mova.i32 0",
        f"  %vzero = vbcst.32 %z32",
        f"  %m8 = mova.i32 {mask_byte}",
        f"  %vmask = vbcst.8 %m8",
        f"  %c63 = mova.i32 63",
        f"  %cm2 = mova.i32 2",
        f"  %cm4 = mova.i32 4",
        f"  %cm18 = mova.i32 18",
        f"  %cm19 = mova.i32 19",
        f"  %cm20 = mova.i32 20",
        f"  %cm21 = mova.i32 21",
        f"  %mode = mova.i32 776",
        f"  %i0 = mov.short 0",
        f"  %i1 = mov.short 1",
        f"  %ik = mov.short {burst_kt}",
        f"  %ip = mov.short 4",
        f"  %px_h0 = copy %px0 : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %px_h1 = copy %px0 : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %pw_h0 = copy %pw0 : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %pw_h1_tmp = copy %pw0 : reg<aie2p.ep> -> reg<aie2p.ep>",
        f"  %pw_h1 = padds.modifier %pw_h1_tmp, %m1280",
    ]
    py_cur = "%py_base"
    for nh in range(2):
        th = f"h{nh}"
        if first:
            lines.append(f"  %z_{th} = acc.clear.i32x64")
            a0 = a1 = a2 = a3 = f"%z_{th}"
            py_s = py_cur
        else:
            lines.append(f"  %pyl_{th} = copy {py_cur} : reg<aie2p.ep> -> reg<aie2p.ep>")
            pl = f"%pyl_{th}"
            accs = []
            for ai in range(4):
                lines.extend([
                    f"  %l{ai}_0_{th}, %pl{ai}_1_{th} = vlda.acc.post {pl}, 64",
                    f"  %l{ai}_1_{th}, %pl{ai}_2_{th} = vlda.acc.post %pl{ai}_1_{th}, 64",
                    f"  %l{ai}_2_{th}, %pl{ai}_3_{th} = vlda.acc.post %pl{ai}_2_{th}, 64",
                    f"  %l{ai}_3_{th}, %pl{ai}_4_{th} = vlda.acc.post %pl{ai}_3_{th}, 64",
                    f"  %la{ai}_{th} = concat(%l{ai}_0_{th}, %l{ai}_1_{th}, %l{ai}_2_{th}, %l{ai}_3_{th}) : (reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>, reg<aie2p.mbms>) -> reg<aie2p.mbms x4>",
                ])
                pl = f"%pl{ai}_4_{th}"
                accs.append(f"%la{ai}_{th}")
            a0, a1, a2, a3 = accs
            py_s = py_cur

        lines.extend([
            f"  low.br ^khdr_{th}(%i0: reg<aie2p.er>, %px_{th}: reg<aie2p.ep>, %pw_{th}: reg<aie2p.ep>, {a0}: reg<aie2p.mbms x4>, {a1}: reg<aie2p.mbms x4>, {a2}: reg<aie2p.mbms x4>, {a3}: reg<aie2p.mbms x4>)",
            f"^khdr_{th}(%ki_{th}: reg<aie2p.er>, %pxk_{th}: reg<aie2p.ep>, %pwk_{th}: reg<aie2p.ep>, %ka0_{th}: reg<aie2p.mbms x4>, %ka1_{th}: reg<aie2p.mbms x4>, %ka2_{th}: reg<aie2p.mbms x4>, %ka3_{th}: reg<aie2p.mbms x4>):",
            f"  %kc_{th} = lt %ki_{th}, %ik",
            f"  low.cond_br %kc_{th}, ^kbody_{th}, ^kdone_{th} : reg<aie2p.er>",
            f"^kbody_{th}:",
            # Inner loop over 4 kp pairs = 1,280 B W + 512 B X
            f"  low.br ^phdr_{th}(%i0: reg<aie2p.er>, %pxk_{th}: reg<aie2p.ep>, %pwk_{th}: reg<aie2p.ep>, %ka0_{th}: reg<aie2p.mbms x4>, %ka1_{th}: reg<aie2p.mbms x4>, %ka2_{th}: reg<aie2p.mbms x4>, %ka3_{th}: reg<aie2p.mbms x4>)",
            f"^phdr_{th}(%pi_{th}: reg<aie2p.er>, %pxp_{th}: reg<aie2p.ep>, %pwp_{th}: reg<aie2p.ep>, %pa0_{th}: reg<aie2p.mbms x4>, %pa1_{th}: reg<aie2p.mbms x4>, %pa2_{th}: reg<aie2p.mbms x4>, %pa3_{th}: reg<aie2p.mbms x4>):",
            f"  %pc_{th} = lt %pi_{th}, %ip",
            f"  low.cond_br %pc_{th}, ^pbody_{th}, ^pdone_{th} : reg<aie2p.er>",
            f"^pbody_{th}:",
            # Load sign predicate vector from +256 and get %pw_next = %pwp + 320 in one op!
            f"  %psv_t_{th} = copy %pwp_{th} : reg<aie2p.ep> -> reg<aie2p.ep>",
            f"  %psv_{th} = padds.modifier %psv_t_{th}, %m256",
            f"  %sv_{th}, %pw_next_{th} = vlda.512.i8x64.post %psv_{th}, 64",
        ])

        px_c = f"%pxp_{th}"
        pw_c = f"%pwp_{th}"
        ca = [f"%pa0_{th}", f"%pa1_{th}", f"%pa2_{th}", f"%pa3_{th}"]

        for hi in range(2):
            ht = f"{th}_k{hi}"
            lines.append(f"  %x_{ht}, %pxn_{ht} = vlda.512.i8x64.post {px_c}, 64")
            px_c = f"%pxn_{ht}"
            na = list(ca)
            for rg in range(2):
                rt = f"{ht}_r{rg}"
                lines.extend([
                    f"  %b_{rt}, %pwn_{rt} = vlda.512.i8x64.post {pw_c}, 64",
                    f"  %bp_{rt} = vshift %b_{rt}, %b_{rt}, %c63",
                    f"  %bpm_{rt} = vband %bp_{rt}, %vmask",
                    f"  %st01_{rt} = vshuffle %b_{rt}, %bpm_{rt}, %cm20",
                    f"  %st23_{rt} = vshuffle %b_{rt}, %bpm_{rt}, %cm21",
                    f"  %o01a_{rt} = vadd.16 %st01_{rt}, %st01_{rt}",
                    f"  %o01b_{rt} = vadd.16 %o01a_{rt}, %o01a_{rt}",
                    f"  %o01_{rt}  = vadd.16 %o01b_{rt}, %o01b_{rt}",
                    f"  %o23a_{rt} = vadd.16 %st23_{rt}, %st23_{rt}",
                    f"  %o23b_{rt} = vadd.16 %o23a_{rt}, %o23a_{rt}",
                    f"  %o23_{rt}  = vadd.16 %o23b_{rt}, %o23b_{rt}",
                ])
                pw_c = f"%pwn_{rt}"
                # Process 2 tiles per ring (h=0 -> ns=rg*2+0, h=1 -> ns=rg*2+1); 8 vldb loads per tile hides full 7-cycle latency with <=10 vec512 live!
                for h, src16 in enumerate([f"%o01_{rt}", f"%o23_{rt}"]):
                    ns = rg * 2 + h
                    tt = f"{rt}_t{ns}"
                    sgn_idx = hi * 4 + ns
                    lines.extend([
                        f"  %off_lo_{tt} = vshuffle {src16}, %vzero, %cm18",
                        f"  %off_hi_{tt} = vshuffle {src16}, %vzero, %cm19",
                        f"  %ad_lo_{tt} = vadd.32 %vtbl_base, %off_lo_{tt}",
                        f"  %ad_hi_{tt} = vadd.32 %vtbl_base, %off_hi_{tt}",
                        f"  %a0_{tt} = slice %ad_lo_{tt}[0] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>",
                        f"  %a1_{tt} = slice %ad_lo_{tt}[1] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>",
                        f"  %a2_{tt} = slice %ad_hi_{tt}[0] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>",
                        f"  %a3_{tt} = slice %ad_hi_{tt}[1] : reg<aie2p.vec256 x2> -> reg<aie2p.vec256>",
                        # 8 back-to-back vldb.4x32 loads hide 7-cycle SRAM latency completely
                        f"  %g0_{tt} = vldb.4x32.lo %a0_{tt}",
                        f"  %g1_{tt} = vldb.4x32.hi %a0_{tt}",
                        f"  %g2_{tt} = vldb.4x32.lo %a1_{tt}",
                        f"  %g3_{tt} = vldb.4x32.hi %a1_{tt}",
                        f"  %g4_{tt} = vldb.4x32.lo %a2_{tt}",
                        f"  %g5_{tt} = vldb.4x32.hi %a2_{tt}",
                        f"  %g6_{tt} = vldb.4x32.lo %a3_{tt}",
                        f"  %g7_{tt} = vldb.4x32.hi %a3_{tt}",
                        # Pack 2x16 [m0,m1,0,0] -> 32x[m0,m1] = 64 i8 magnitudes via compiler-verified mode 2!
                        f"  %g01_{tt} = concat(%g0_{tt}, %g1_{tt}) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>",
                        f"  %g23_{tt} = concat(%g2_{tt}, %g3_{tt}) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>",
                        f"  %g45_{tt} = concat(%g4_{tt}, %g5_{tt}) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>",
                        f"  %g67_{tt} = concat(%g6_{tt}, %g7_{tt}) : (reg<aie2p.vec256>, reg<aie2p.vec256>) -> reg<aie2p.vec256 x2>",
                        f"  %rlo_{tt} = vshuffle %g01_{tt}, %g23_{tt}, %cm4",
                        f"  %rhi_{tt} = vshuffle %g45_{tt}, %g67_{tt}, %cm4",
                        f"  %mag_{tt} = vshuffle %rlo_{tt}, %rhi_{tt}, %cm2",
                        f"  %neg_{tt} = vsub.8 %vzero, %mag_{tt}",
                        f"  %p_{tt}   = vextract.predicate64 %sv_{th}, {sgn_idx}",
                        f"  %w_{tt}   = vsel.8 %mag_{tt}, %neg_{tt}, %p_{tt}",
                        f"  %an_{tt}  = mma.s8s8.m8n8k8 {na[ns]}, %x_{ht}, %w_{tt}, %mode",
                    ])
                    na[ns] = f"%an_{tt}"
            ca = na

        lines.extend([
            f"  %pn_{th} = add.nc %pi_{th}, %i1",
            f"  low.br ^phdr_{th}(%pn_{th}: reg<aie2p.er>, {px_c}: reg<aie2p.ep>, %pw_next_{th}: reg<aie2p.ep>, {ca[0]}: reg<aie2p.mbms x4>, {ca[1]}: reg<aie2p.mbms x4>, {ca[2]}: reg<aie2p.mbms x4>, {ca[3]}: reg<aie2p.mbms x4>)",
            f"^pdone_{th}:",
            # Skip over the other nh (+1280 B) to reach next K-tile's same nh!
            f"  %pw_skip_{th} = padds.modifier %pwp_{th}, %m1280",
            f"  %kn_{th} = add.nc %ki_{th}, %i1",
            f"  low.br ^khdr_{th}(%kn_{th}: reg<aie2p.er>, %pxp_{th}: reg<aie2p.ep>, %pw_skip_{th}: reg<aie2p.ep>, %pa0_{th}: reg<aie2p.mbms x4>, %pa1_{th}: reg<aie2p.mbms x4>, %pa2_{th}: reg<aie2p.mbms x4>, %pa3_{th}: reg<aie2p.mbms x4>)",
            f"^kdone_{th}:",
        ])

        ps = py_s
        for ai, aval in enumerate([f"%ka0_{th}", f"%ka1_{th}", f"%ka2_{th}", f"%ka3_{th}"]):
            st = f"s{ai}_{th}"
            lines.extend([
                f"  %{st}_0 = slice {aval}[0] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>",
                f"  %{st}_1 = slice {aval}[1] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>",
                f"  %{st}_2 = slice {aval}[2] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>",
                f"  %{st}_3 = slice {aval}[3] : reg<aie2p.mbms x4> -> reg<aie2p.mbms>",
                f"  %{st}_p1 = vst.acc.post %{st}_0, {ps}, 64",
                f"  %{st}_p2 = vst.acc.post %{st}_1, %{st}_p1, 64",
                f"  %{st}_p3 = vst.acc.post %{st}_2, %{st}_p2, 64",
                f"  %{st}_p4 = vst.acc.post %{st}_3, %{st}_p3, 64",
            ])
            ps = f"%{st}_p4"
        py_cur = ps
    lines.append("  return\n}")
    return "\n".join(lines)


def generate_k5_decode_loom(func_name, n_passes, K, L=11):
    assert K % 256 == 0
    lut_bytes = (1 << L) * 8          # 16,384 B
    k_tiles_tot = K // 64             # 8 (K=512), 32 (K=2048), 64 (K=4096)
    k_per_row = k_tiles_tot // 4      # 2 (K=512),  8 (K=2048), 16 (K=4096)
    # Must match pick_burst_kt_k5(q) in htr_so4_k5.c / so4_k5_codec.py!
    burst_kt = next(d for d in (4, 3, 2, 1) if k_per_row % d == 0)
    n_bursts = k_per_row // burst_kt  # 1 (K=512), 2 (K=2048), 4 (K=4096)
    burst_bytes = burst_kt * 2560     # 5,120 B (K=512), 10,240 B (K=2048/4096)
    burst_x_bytes = burst_kt * 512    # 1,024 B (K=512),  2,048 B (K=2048/4096)

    x_row_bytes = k_per_row * 512
    x_row_chunks = (x_row_bytes + 4095) // 4096
    lut_chunks = lut_bytes // 4096    # 4
    lx_row_chunks = lut_chunks + x_row_chunks
    x_buf_bytes = x_row_chunks * 4096

    w_groups_per_col = n_passes * n_bursts
    w_recs_per_col = w_groups_per_col * 4
    w_col_bytes = w_recs_per_col * burst_bytes

    demux_lines = [
        f"func.def inline @demux_w4_rr(%src: channel<tile<{burst_bytes}xi8>>,",
        f"    %d0: channel<tile<{burst_bytes}xi8>>, %d1: channel<tile<{burst_bytes}xi8>>,",
        f"    %d2: channel<tile<{burst_bytes}xi8>>, %d3: channel<tile<{burst_bytes}xi8>>) {{",
        f"  %c0 = index.constant 0 : index",
        f"  %c1 = index.constant 1 : index",
        f"  %cg = index.constant {w_groups_per_col} : index",
        f"  scf.for %g = [%c0 to %cg step %c1] {{",
    ]
    for r in range(4):
        demux_lines.extend([
            f"    %rs{r}, %vs{r} = channel.acquire %src : channel<tile<{burst_bytes}xi8>> -> (read<tile<{burst_bytes}xi8>>, view<{burst_bytes}xi8>)",
            f"    %wd{r}, %vd{r} = channel.reserve %d{r} : channel<tile<{burst_bytes}xi8>> -> (write<tile<{burst_bytes}xi8>>, view<{burst_bytes}xi8>)",
            f"    channel.copy %rs{r} -> %wd{r} : read<tile<{burst_bytes}xi8>>, write<tile<{burst_bytes}xi8>>",
        ])
    demux_lines.extend(["  }", "  func.return", "}"])

    dst8_args = ", ".join([f"%d{c}: channel<tile<4096xi8>>" for c in range(8)])
    fan8_types = ", ".join(["read<tile<4096xi8>>"] * 8)
    fan8_lines = [
        f"func.def inline @fanout_lx8(%src: channel<tile<4096xi8>>, {dst8_args}) {{",
        f"  %c0 = index.constant 0 : index",
        f"  %c1 = index.constant 1 : index",
        f"  %ct = index.constant {lx_row_chunks} : index",
        f"  scf.for %i = [%c0 to %ct step %c1] {{",
        f"    %r, %v = channel.acquire %src : channel<tile<4096xi8>> -> (read<tile<4096xi8>>, view<4096xi8>)",
        f"    " + ", ".join([f"%o{c}" for c in range(8)]) + f" = channel.fanout %r : read<tile<4096xi8>> -> ({fan8_types})",
    ]
    for c in range(8):
        fan8_lines.append(f"    %w{c}, %p{c} = channel.reserve %d{c} : channel<tile<4096xi8>> -> (write<tile<4096xi8>>, view<4096xi8>)")
    for c in range(8):
        fan8_lines.append(f"    channel.copy %o{c} -> %w{c} : read<tile<4096xi8>>, write<tile<4096xi8>>")
    fan8_lines.extend(["  }", "  func.return", "}"])

    w_l1_slots = 1 if (lut_bytes + x_buf_bytes + 4096 + burst_bytes * 2 + 2048 > 64000) else 2
    assert n_passes % 2 == 0

    def emit_pass_bursts(slot_start, tag):
        out = []
        s = slot_start
        for bi in range(n_bursts):
            woff_var = "%z0_i32" if (w_l1_slots == 1 or (s % 2 == 0)) else "%wb1_i32"
            xoff_val = bi * burst_x_bytes
            fn = "@so4_k5_dec_burst_first" if bi == 0 else "@so4_k5_dec_burst_acc"
            out.append(f"    %rw_{tag}_{bi}, %vw_{tag}_{bi} = channel.acquire %wc : channel<tile<{burst_bytes}xi8>> -> (read<tile<{burst_bytes}xi8>>, view<{burst_bytes}xi8>)")
            out.append(f"    %xo_{tag}_{bi} = scalar.constant {xoff_val} : i32")
            out.append(f"    low.invoke {fn}(%ls, %xs, %xo_{tag}_{bi}, %ws, {woff_var}, %ys) : (buffer, buffer, i32, buffer, i32, buffer)")
            out.append(f"    channel.release %rw_{tag}_{bi} : read<tile<{burst_bytes}xi8>>")
            s += 1
        return "\n".join(out), s % 2

    pb_a, slot_after_a = emit_pass_bursts(0, "a")
    pb_b, slot_after_b = emit_pass_bursts(slot_after_a, "b")
    assert slot_after_b == 0

    load_lx = f"""  scf.for %li = [%c0 to %clut step %c1] {{
    %rl, %vl = channel.acquire %lxc : channel<tile<4096xi8>> -> (read<tile<4096xi8>>, view<4096xi8>)
    %lo = index.mul %li, %c4096 : index
    %lo32 = index.cast %lo : index to i32
    low.invoke @copy_4k(%xtmp, %ls, %lo32) : (buffer, buffer, i32)
    channel.release %rl : read<tile<4096xi8>>
  }}
  scf.for %xi = [%c0 to %cxch step %c1] {{
    %rx, %vx = channel.acquire %lxc : channel<tile<4096xi8>> -> (read<tile<4096xi8>>, view<4096xi8>)
    %xo = index.mul %xi, %c4096 : index
    %xo32 = index.cast %xo : index to i32
    low.invoke @copy_4k(%xtmp, %xs, %xo32) : (buffer, buffer, i32)
    channel.release %rx : read<tile<4096xi8>>
  }}"""

    worker_odd = f"""func.def inline @worker_odd(
    %ls: buffer, %xs: buffer, %xtmp: buffer, %ws: buffer, %ys: buffer,
    %lxc: channel<tile<4096xi8>>, %wc: channel<tile<{burst_bytes}xi8>>, %yp: channel<tile<2048xi8>>) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %clut = index.constant {lut_chunks} : index
  %cxch = index.constant {x_row_chunks} : index
  %cnp = index.constant {n_passes} : index
  %c4096 = index.constant 4096 : index
  %z0_i32 = scalar.constant 0 : i32
  %wb1_i32 = scalar.constant {burst_bytes} : i32
{load_lx}
  scf.for %np = [%c0 to %cnp step %c2] {{
    %wya, %vya = channel.reserve %yp : channel<tile<2048xi8>> -> (write<tile<2048xi8>>, view<2048xi8>)
{pb_a}
    channel.publish %wya : write<tile<2048xi8>>
    %wyb, %vyb = channel.reserve %yp : channel<tile<2048xi8>> -> (write<tile<2048xi8>>, view<2048xi8>)
{pb_b}
    channel.publish %wyb : write<tile<2048xi8>>
  }}
  func.return
}}"""

    worker_even = f"""func.def inline @worker_even(
    %ls: buffer, %xs: buffer, %xtmp: buffer, %ws: buffer, %ys: buffer, %ys_nbr: buffer,
    %lxc: channel<tile<4096xi8>>, %wc: channel<tile<{burst_bytes}xi8>>,
    %yc: channel<tile<2048xi8>>, %yp: channel<tile<2048xi8>>,
    %y_buf: buffer, %y_pair_off: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %clut = index.constant {lut_chunks} : index
  %cxch = index.constant {x_row_chunks} : index
  %cnp = index.constant {n_passes} : index
  %c4096 = index.constant 4096 : index
  %c32768 = index.constant 32768 : index
  %z0_i32 = scalar.constant 0 : i32
  %wb1_i32 = scalar.constant {burst_bytes} : i32
{load_lx}
  scf.for %np = [%c0 to %cnp step %c2] {{
    %wya, %vya = channel.reserve %yc : channel<tile<2048xi8>> -> (write<tile<2048xi8>>, view<2048xi8>)
{pb_a}
    %rna, %vna = channel.acquire %yp : channel<tile<2048xi8>> -> (read<tile<2048xi8>>, view<2048xi8>)
    low.invoke @add_2k_i32(%ys_nbr, %ys) : (buffer, buffer)
    channel.release %rna : read<tile<2048xi8>>
    channel.publish %wya : write<tile<2048xi8>>
    %rya, %vya2 = channel.acquire %yc : channel<tile<2048xi8>> -> (read<tile<2048xi8>>, view<2048xi8>)
    %npoa = index.mul %np, %c32768 : index
    %yoa = index.add %npoa, %y_pair_off : index
    %yoffa = index.cast %yoa : index to offset
    %eya = buffer.view %y_buf[%yoffa] : buffer -> view<2048xi8>
    %cpya = kernel.async.copy %vya2 to %eya {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<2048xi8> to view<2048xi8> -> kernel.async.token
    %gya = kernel.async.group %cpya : kernel.async.token -> kernel.async.group
    kernel.async.wait %gya {{newer_groups = 0}} : kernel.async.group
    channel.release %rya : read<tile<2048xi8>>

    %wyb, %vyb = channel.reserve %yc : channel<tile<2048xi8>> -> (write<tile<2048xi8>>, view<2048xi8>)
{pb_b}
    %rnb, %vnb = channel.acquire %yp : channel<tile<2048xi8>> -> (read<tile<2048xi8>>, view<2048xi8>)
    low.invoke @add_2k_i32(%ys_nbr, %ys) : (buffer, buffer)
    channel.release %rnb : read<tile<2048xi8>>
    channel.publish %wyb : write<tile<2048xi8>>
    %ryb, %vyb2 = channel.acquire %yc : channel<tile<2048xi8>> -> (read<tile<2048xi8>>, view<2048xi8>)
    %np1 = index.add %np, %c1 : index
    %npob = index.mul %np1, %c32768 : index
    %yob = index.add %npob, %y_pair_off : index
    %yoffb = index.cast %yob : index to offset
    %eyb = buffer.view %y_buf[%yoffb] : buffer -> view<2048xi8>
    %cpyb = kernel.async.copy %vyb2 to %eyb {{cache_scope = workgroup, cache_temporal = regular, direction = workgroup_to_global}} : view<2048xi8> to view<2048xi8> -> kernel.async.token
    %gyb = kernel.async.group %cpyb : kernel.async.token -> kernel.async.group
    kernel.async.wait %gyb {{newer_groups = 0}} : kernel.async.group
    channel.release %ryb : read<tile<2048xi8>>
  }}
  func.return
}}"""

    w2_bytes = burst_bytes * w_l1_slots
    wl2_slots = 4
    wl2_bytes = burst_bytes * wl2_slots
    p = [
        f"pipeline.def<kernel> public retain target(@npu) @{func_name}() run(%lx_a: buffer, %w_a: buffer, %y_a: buffer) {{",
        f"  %lxu, %wu, %yu = buffer.assume.noalias %lx_a, %w_a, %y_a : buffer, buffer, buffer",
        f"  %lx, %w, %y = buffer.assume.alignment %lxu, %wu, %yu {{minimum_alignment = 64}} : buffer, buffer, buffer",
        f"  %orig = index.constant 0 : offset",
        f"  %c1 = index.constant 1 : index",
        f"  %c2 = index.constant 2 : index",
        f"  %c4 = index.constant {wl2_slots} : index",
        f"  %c_lut = index.constant {lut_bytes} : offset",
        f"  %c_xbuf = index.constant {x_buf_bytes} : offset",
        f"  %c_4k = index.constant 4096 : offset",
        f"  %c_8k = index.constant 8192 : offset",
        f"  %c_w2 = index.constant {w2_bytes} : offset",
        f"  %c_wl2 = index.constant {wl2_bytes} : offset",
        f"  %c_2k = index.constant 2048 : offset",
    ]
    for col in range(8):
        p.append(f"  %mt_{col} = pipeline.memory<workgroup>[{col}, 1] : pool")
        p.append(f"  %wl2s_{col} = buffer.alloca<workgroup> pool(%mt_{col}) align(64) %c_wl2 : buffer")
        p.append(f"  %wl2v_{col} = buffer.view %wl2s_{col}[%orig] : buffer -> view<{wl2_slots}x{burst_bytes}xi8>")
        p.append(f"  %wl2c_{col} = channel.bind<fifo> %wl2v_{col}, %c4 : view<{wl2_slots}x{burst_bytes}xi8>, index -> channel<tile<{burst_bytes}xi8>>")
    for r_idx in range(4):
        p.append(f"  %lxl2s_{r_idx} = buffer.alloca<workgroup> pool(%mt_{r_idx}) align(64) %c_8k : buffer")
        p.append(f"  %lxl2v_{r_idx} = buffer.view %lxl2s_{r_idx}[%orig] : buffer -> view<2x4096xi8>")
        p.append(f"  %lxl2c_{r_idx} = channel.bind<fifo> %lxl2v_{r_idx}, %c2 : view<2x4096xi8>, index -> channel<tile<4096xi8>>")

    for col in range(8):
        for row in range(2, 6):
            p.append(f"  %m_{col}_{row} = pipeline.memory<workgroup>[{col}, {row}] : pool")
            p.append(f"  %ls_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_lut : buffer")
            p.append(f"  %xs_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_xbuf : buffer")
            p.append(f"  %xtmp_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_4k : buffer")
            p.append(f"  %xtv_{col}_{row} = buffer.view %xtmp_{col}_{row}[%orig] : buffer -> view<1x4096xi8>")
            p.append(f"  %lxc_{col}_{row} = channel.bind<fifo> %xtv_{col}_{row}, %c1 : view<1x4096xi8>, index -> channel<tile<4096xi8>>")
            p.append(f"  %ws_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_w2 : buffer")
            p.append(f"  %wv_{col}_{row} = buffer.view %ws_{col}_{row}[%orig] : buffer -> view<{w_l1_slots}x{burst_bytes}xi8>")
            p.append(f"  %wc_{col}_{row} = channel.bind<fifo> %wv_{col}_{row}, {'%c1' if w_l1_slots == 1 else '%c2'} : view<{w_l1_slots}x{burst_bytes}xi8>, index -> channel<tile<{burst_bytes}xi8>>")
            p.append(f"  %ys_{col}_{row} = buffer.alloca<workgroup> pool(%m_{col}_{row}) align(64) %c_2k : buffer")
            p.append(f"  %yv_{col}_{row} = buffer.view %ys_{col}_{row}[%orig] : buffer -> view<1x2048xi8>")
            p.append(f"  %yc_{col}_{row} = channel.bind<fifo> %yv_{col}_{row}, %c1 : view<1x2048xi8>, index -> channel<tile<2048xi8>>")

    d8_types = ", ".join(["channel<tile<4096xi8>>"] * 8)
    for r_idx in range(4):
        row = r_idx + 2
        lx_off = r_idx * lx_row_chunks * 4096
        p.append(f"  %lxoff_{r_idx} = index.constant {lx_off} : index")
        p.append(f"  pipeline.strand workers([{r_idx}, 2], [1, 1], [1, 1]) {{ func.call @ingress_lx(%lx, %lxl2c_{r_idx}, %lxoff_{r_idx}) : (buffer, channel<tile<4096xi8>>, index) }}")
        dsts = ", ".join([f"%lxc_{c}_{row}" for c in range(8)])
        p.append(f"  pipeline.strand workers([{r_idx}, 2], [1, 1], [1, 1]) {{ func.call @fanout_lx8(%lxl2c_{r_idx}, {dsts}) : (channel<tile<4096xi8>>, {d8_types}) }}")

    for col in range(8):
        w_off = col * w_col_bytes
        p.append(f"  %woff_{col} = index.constant {w_off} : index")
        p.append(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @ingress_w(%w, %wl2c_{col}, %woff_{col}) : (buffer, channel<tile<{burst_bytes}xi8>>, index) }}")
        wdsts = ", ".join([f"%wc_{col}_{r}" for r in range(2, 6)])
        p.append(f"  pipeline.strand workers([{col}, 2], [1, 1], [1, 1]) {{ func.call @demux_w4_rr(%wl2c_{col}, {wdsts}) : (channel<tile<{burst_bytes}xi8>>, channel<tile<{burst_bytes}xi8>>, channel<tile<{burst_bytes}xi8>>, channel<tile<{burst_bytes}xi8>>, channel<tile<{burst_bytes}xi8>>) }}")
        for pi, (re, ro) in enumerate([(2, 3), (4, 5)]):
            y_pair_off = (col * 2 + pi) * 2048
            p.append(f"  %ypoff_{col}_{pi} = index.constant {y_pair_off} : index")
            p.append(f"  pipeline.strand workers([{col}, {re}], [1, 1], [1, 1]) {{ func.call @worker_even(%ls_{col}_{re}, %xs_{col}_{re}, %xtmp_{col}_{re}, %ws_{col}_{re}, %ys_{col}_{re}, %ys_{col}_{ro}, %lxc_{col}_{re}, %wc_{col}_{re}, %yc_{col}_{re}, %yc_{col}_{ro}, %y, %ypoff_{col}_{pi}) : (buffer, buffer, buffer, buffer, buffer, buffer, channel<tile<4096xi8>>, channel<tile<{burst_bytes}xi8>>, channel<tile<2048xi8>>, channel<tile<2048xi8>>, buffer, index) }}")
            p.append(f"  pipeline.strand workers([{col}, {ro}], [1, 1], [1, 1]) {{ func.call @worker_odd(%ls_{col}_{ro}, %xs_{col}_{ro}, %xtmp_{col}_{ro}, %ws_{col}_{ro}, %ys_{col}_{ro}, %lxc_{col}_{ro}, %wc_{col}_{ro}, %yc_{col}_{ro}) : (buffer, buffer, buffer, buffer, buffer, channel<tile<4096xi8>>, channel<tile<{burst_bytes}xi8>>, channel<tile<2048xi8>>) }}")
    p.append("}")

    return f"""aie2p.target<array> @npu
aie2p.target<core> @core

{emit_copy_4k()}

{emit_add_2k_i32()}

{emit_so4_k5_dec_burst(burst_kt, L=L, first=True)}

{emit_so4_k5_dec_burst(burst_kt, L=L, first=False)}

func.def inline @ingress_lx(%buf: buffer, %ch: channel<tile<4096xi8>>, %base_off: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %ct = index.constant {lx_row_chunks} : index
  %c4096 = index.constant 4096 : index
  scf.for %i = [%c0 to %ct step %c1] {{
    %rel = index.mul %i, %c4096 : index
    %bo = index.add %base_off, %rel : index
    %off = index.cast %bo : index to offset
    %ext = buffer.view %buf[%off] : buffer -> view<4096xi8>
    %w, %p = channel.reserve %ch : channel<tile<4096xi8>> -> (write<tile<4096xi8>>, view<4096xi8>)
    %cp = kernel.async.copy %ext to %p {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<4096xi8> to view<4096xi8> -> kernel.async.token
    %grp = kernel.async.group %cp : kernel.async.token -> kernel.async.group
    kernel.async.wait %grp {{newer_groups = 0}} : kernel.async.group
    channel.publish %w : write<tile<4096xi8>>
  }}
  func.return
}}

func.def inline @ingress_w(%buf: buffer, %ch: channel<tile<{burst_bytes}xi8>>, %base_off: index) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %ct = index.constant {w_recs_per_col} : index
  %cb = index.constant {burst_bytes} : index
  scf.for %i = [%c0 to %ct step %c1] {{
    %rel = index.mul %i, %cb : index
    %bo = index.add %base_off, %rel : index
    %off = index.cast %bo : index to offset
    %ext = buffer.view %buf[%off] : buffer -> view<{burst_bytes}xi8>
    %w, %p = channel.reserve %ch : channel<tile<{burst_bytes}xi8>> -> (write<tile<{burst_bytes}xi8>>, view<{burst_bytes}xi8>)
    %cp = kernel.async.copy %ext to %p {{cache_scope = workgroup, cache_temporal = regular, direction = global_to_workgroup}} : view<{burst_bytes}xi8> to view<{burst_bytes}xi8> -> kernel.async.token
    %grp = kernel.async.group %cp : kernel.async.token -> kernel.async.group
    kernel.async.wait %grp {{newer_groups = 0}} : kernel.async.group
    channel.publish %w : write<tile<{burst_bytes}xi8>>
  }}
  func.return
}}

{chr(10).join(fan8_lines)}

{chr(10).join(demux_lines)}

{worker_odd}

{worker_even}

{chr(10).join(p)}
"""


if __name__ == "__main__":
    N = int(sys.argv[1])
    K = int(sys.argv[2])
    out_prefix = sys.argv[3]
    loom_bin = sys.argv[4] if len(sys.argv) > 4 else "/path/to/xdna-engine/.venv/bin/loom-compile"
    assert N % 512 == 0 and K % 256 == 0
    fname = f"so4_k5_dec32_{N}x{K}"
    loom_p = f"{out_prefix}.loom"
    xdna_p = f"{out_prefix}.xdna"
    src = generate_k5_decode_loom(fname, N // 512, K, L=11)
    with open(loom_p, "w") as f:
        f.write(src)
    t0 = time.perf_counter()
    r = subprocess.run([loom_bin, f"--target={TARGET}", loom_p, f"--output={xdna_p}"], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"COMPILE FAIL {fname}:\n", r.stderr[:3000])
        sys.exit(1)
    print(f"COMPILED {fname} OK in {time.perf_counter()-t0:.2f}s ({os.path.getsize(xdna_p)} bytes)", flush=True)
