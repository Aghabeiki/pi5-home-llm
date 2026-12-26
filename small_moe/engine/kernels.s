// Matrix kernels for Cortex-A76: 4 rows of weights times int8 inputs.
//
//   out[row] = sum over blocks of sw[block][row] * sa[block] * sum(w * a)
//
// A block is 4 rows x 32 columns. sw: 4 x f16 per block. a: 32 x int8 per block.
// sa: f32 per block. out is overwritten. Procedure call standard.
//
// q4: 64 bytes per block, signed 4-bit weights. Four groups k = 0..3 of 16
// bytes. Byte i of group k:
//   low nibble:  row i/4, column      4k + i%4
//   high nibble: row i/4, column 16 + 4k + i%4
//
// q3: 48 bytes per block, 3-bit indices into 8 signed int8 levels.
//   index = 2-bit part | third bit << 2
//   bytes 0..15  P0, bytes 16..31 P1, bytes 32..47 H
//   byte i belongs to row i/4; "lo" = column 4k + i%4, "hi" = column 16 + 4k + i%4
//   P0[i] bits 0..7: k0 lo (2 bits), k1 lo, k0 hi, k1 hi
//   P1[i] bits 0..7: k2 lo (2 bits), k3 lo, k2 hi, k3 hi
//   H[i]  bits 0..7: third bit of k2lo k3lo k0lo k1lo k2hi k3hi k0hi k1hi
//   So P0, P0>>2, P1, P1>>2 plus one BIT each give the same nibble layout as q4.

        .text

// void q4_gemv(n, w, sw, a, sa, float out[4], prefetch_bytes)
//              x0 x1 x2  x3 x4  x5            x6
        .global q4_gemv
        .type q4_gemv, %function
        .p2align 5
q4_gemv:
        movi    v31.16b, #0xf0
        movi    v30.2d, #0
        cbz     x0, 2f
        .p2align 5
1:      ldp     q0, q1, [x1]
        prfm    pldl1strm, [x1, x6]
        ldp     q2, q3, [x1, #32]
        add     x1, x1, #64
        ldp     q4, q5, [x3], #32
        // both nibbles become 16 x their value
        shl     v16.16b, v0.16b, #4
        shl     v17.16b, v1.16b, #4
        shl     v18.16b, v2.16b, #4
        shl     v19.16b, v3.16b, #4
        and     v0.16b, v0.16b, v31.16b
        and     v1.16b, v1.16b, v31.16b
        and     v2.16b, v2.16b, v31.16b
        and     v3.16b, v3.16b, v31.16b
        movi    v20.2d, #0
        movi    v21.2d, #0
        sdot    v20.4s, v16.16b, v4.4b[0]
        sdot    v21.4s, v0.16b, v5.4b[0]
        sdot    v20.4s, v17.16b, v4.4b[1]
        sdot    v21.4s, v1.16b, v5.4b[1]
        sdot    v20.4s, v18.16b, v4.4b[2]
        sdot    v21.4s, v2.16b, v5.4b[2]
        sdot    v20.4s, v19.16b, v4.4b[3]
        sdot    v21.4s, v3.16b, v5.4b[3]
        ldr     d22, [x2], #8
        ldr     s23, [x4], #4
        add     v20.4s, v20.4s, v21.4s
        fcvtl   v22.4s, v22.4h
        scvtf   v20.4s, v20.4s, #4              // /16
        fmul    v22.4s, v22.4s, v23.s[0]
        fmla    v30.4s, v20.4s, v22.4s
        subs    x0, x0, #1
        b.ne    1b
2:      str     q30, [x5]
        ret
        .size q4_gemv, . - q4_gemv

// Table lookup of both nibbles of \x, then the dot products of group \k.
        .macro  q3group x, lo, k
        and     \lo\().16b, \x\().16b, v27.16b
        ushr    \x\().16b, \x\().16b, #4
        tbl     \lo\().16b, {v29.16b}, \lo\().16b
        tbl     \x\().16b, {v29.16b}, \x\().16b
        sdot    v20.4s, \lo\().16b, v4.4b[\k]
        sdot    v21.4s, \x\().16b, v5.4b[\k]
        .endm

// void q3_gemv(n, w, sw, a, sa, float out[4], const int8 levels[8], prefetch_bytes)
//              x0 x1 x2  x3 x4  x5            x6                   x7
        .global q3_gemv
        .type q3_gemv, %function
        .p2align 5
q3_gemv:
        ldr     d29, [x6]
        ins     v29.d[1], v29.d[0]              // levels twice: index bit 3 is ignored
        movi    v28.16b, #0x44
        movi    v27.16b, #0x0f
        movi    v30.2d, #0
        cbz     x0, 2f
        .p2align 5
1:      ldp     q0, q1, [x1]                    // P0, P1
        ldr     q2, [x1, #32]                   // H
        prfm    pldl1strm, [x1, x7]
        add     x1, x1, #48
        ldp     q4, q5, [x3], #32
        ushr    v16.16b, v0.16b, #2
        ushr    v18.16b, v1.16b, #2
        ushr    v3.16b, v2.16b, #1
        shl     v6.16b, v2.16b, #2
        shl     v7.16b, v2.16b, #1
        bit     v0.16b, v2.16b, v28.16b         // group 0
        bit     v16.16b, v3.16b, v28.16b        // group 1
        bit     v1.16b, v6.16b, v28.16b         // group 2
        bit     v18.16b, v7.16b, v28.16b        // group 3
        movi    v20.2d, #0
        movi    v21.2d, #0
        q3group v0, v17, 0
        q3group v16, v19, 1
        q3group v1, v22, 2
        q3group v18, v23, 3
        ldr     d24, [x2], #8
        ldr     s25, [x4], #4
        add     v20.4s, v20.4s, v21.4s
        fcvtl   v24.4s, v24.4h
        scvtf   v20.4s, v20.4s
        fmul    v24.4s, v24.4s, v25.s[0]
        fmla    v30.4s, v20.4s, v24.4s
        subs    x0, x0, #1
        b.ne    1b
2:      str     q30, [x5]
        ret
        .size q3_gemv, . - q3_gemv

// 16 dot products: weight group \k (decoded in v2/v0 or v3/v1) with 4 inputs.
        .macro  q4four lo, hi, k
        sdot    v24.4s, \lo\().16b, v16.4b[\k]
        sdot    v25.4s, \hi\().16b, v17.4b[\k]
        sdot    v26.4s, \lo\().16b, v18.4b[\k]
        sdot    v27.4s, \hi\().16b, v19.4b[\k]
        sdot    v28.4s, \lo\().16b, v20.4b[\k]
        sdot    v29.4s, \hi\().16b, v21.4b[\k]
        sdot    v30.4s, \lo\().16b, v22.4b[\k]
        sdot    v31.4s, \hi\().16b, v23.4b[\k]
        .endm

// Scale the two sums of one input and add them to its output.
        .macro  finish acc, acc2, out, j
        add     \acc\().4s, \acc\().4s, \acc2\().4s
        scvtf   \acc\().4s, \acc\().4s, #4
        fmul    \acc\().4s, \acc\().4s, v9.4s
        fmla    \out\().4s, \acc\().4s, v10.s[\j]
        .endm

// void q4_gemm4(n, w, sw, a, sa, float out[4][4], prefetch_bytes)
// 4 input vectors, block by block: int8 a[n][4][32], float sa[n][4].
// out[j][row] is the result for input j.
        .global q4_gemm4
        .type q4_gemm4, %function
        .p2align 5
q4_gemm4:
        stp     d8, d9, [sp, #-32]!
        str     d10, [sp, #16]
        movi    v8.16b, #0xf0
        movi    v4.2d, #0
        movi    v5.2d, #0
        movi    v6.2d, #0
        movi    v7.2d, #0
        cbz     x0, 2f
        .p2align 5
1:      ldp     q0, q1, [x1]
        prfm    pldl1strm, [x1, x6]
        ldp     q16, q17, [x3]
        ldp     q18, q19, [x3, #32]
        ldp     q20, q21, [x3, #64]
        ldp     q22, q23, [x3, #96]
        add     x3, x3, #128
        shl     v2.16b, v0.16b, #4
        shl     v3.16b, v1.16b, #4
        and     v0.16b, v0.16b, v8.16b
        and     v1.16b, v1.16b, v8.16b
        movi    v24.2d, #0
        movi    v25.2d, #0
        movi    v26.2d, #0
        movi    v27.2d, #0
        movi    v28.2d, #0
        movi    v29.2d, #0
        movi    v30.2d, #0
        movi    v31.2d, #0
        q4four  v2, v0, 0
        q4four  v3, v1, 1
        ldp     q0, q1, [x1, #32]
        add     x1, x1, #64
        shl     v2.16b, v0.16b, #4
        shl     v3.16b, v1.16b, #4
        and     v0.16b, v0.16b, v8.16b
        and     v1.16b, v1.16b, v8.16b
        q4four  v2, v0, 2
        q4four  v3, v1, 3
        ldr     d9, [x2], #8
        ldr     q10, [x4], #16
        fcvtl   v9.4s, v9.4h
        finish  v24, v25, v4, 0
        finish  v26, v27, v5, 1
        finish  v28, v29, v6, 2
        finish  v30, v31, v7, 3
        subs    x0, x0, #1
        b.ne    1b
2:      stp     q4, q5, [x5]
        stp     q6, q7, [x5, #32]
        ldr     d10, [sp, #16]
        ldp     d8, d9, [sp], #32
        ret
        .size q4_gemm4, . - q4_gemm4
