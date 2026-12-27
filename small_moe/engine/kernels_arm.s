// The kernels of kernels.h for Cortex-A76 (dot product, FP16 conversions).
// Procedure call standard; x18 is never touched.

        .arch   armv8.2-a+dotprod+fp16
        .text

        .macro  func name
        .global \name
        .type \name, %function
        .p2align 5
\name:
        .endm
        .macro  endfunc name
        .size \name, . - \name
        .endm
        .macro  const reg, hex                  // one f32 bit pattern in all lanes
        movz    w16, #(\hex & 0xffff)
        movk    w16, #(\hex >> 16), lsl #16
        dup     \reg\().4s, w16
        .endm

// ---- matrix q4x4 ------------------------------------------------------------
// k_q4_gemm(x0 nblk, x1 w, x2 sw, x3 a, x4 sa, w5 nin, x6 out, x7 prefetch)
// Both nibbles become 16 x their value (v4..v7 low, v0..v3 high), once per
// block for all inputs; the sum is divided by 16 again in scvtf.

        .macro  decode
        ldp     q0, q1, [x1], #32
        ldp     q2, q3, [x1], #32
        prfm    pldl1strm, [x1, x7]
        shl     v4.16b, v0.16b, #4
        shl     v5.16b, v1.16b, #4
        shl     v6.16b, v2.16b, #4
        shl     v7.16b, v3.16b, #4
        and     v0.16b, v0.16b, v31.16b
        and     v1.16b, v1.16b, v31.16b
        and     v2.16b, v2.16b, v31.16b
        and     v3.16b, v3.16b, v31.16b
        .endm

        // one input (32 int8) into two accumulators (nin 3, 4)
        .macro  dot2 a, b
        ldp     q16, q17, [x3], #32
        movi    \a\().2d, #0
        movi    \b\().2d, #0
        sdot    \a\().4s, v4.16b, v16.4b[0]
        sdot    \b\().4s, v0.16b, v17.4b[0]
        sdot    \a\().4s, v5.16b, v16.4b[1]
        sdot    \b\().4s, v1.16b, v17.4b[1]
        sdot    \a\().4s, v6.16b, v16.4b[2]
        sdot    \b\().4s, v2.16b, v17.4b[2]
        sdot    \a\().4s, v7.16b, v16.4b[3]
        sdot    \b\().4s, v3.16b, v17.4b[3]
        add     \a\().4s, \a\().4s, \b\().4s
        .endm

        // the same with four accumulators: shorter chains (nin 1, 2)
        .macro  dot4 a, b, c, d
        ldp     q16, q17, [x3], #32
        movi    \a\().2d, #0
        movi    \b\().2d, #0
        movi    \c\().2d, #0
        movi    \d\().2d, #0
        sdot    \a\().4s, v4.16b, v16.4b[0]
        sdot    \b\().4s, v0.16b, v17.4b[0]
        sdot    \c\().4s, v5.16b, v16.4b[1]
        sdot    \d\().4s, v1.16b, v17.4b[1]
        sdot    \a\().4s, v6.16b, v16.4b[2]
        sdot    \b\().4s, v2.16b, v17.4b[2]
        sdot    \c\().4s, v7.16b, v16.4b[3]
        sdot    \d\().4s, v3.16b, v17.4b[3]
        add     \a\().4s, \a\().4s, \b\().4s
        add     \c\().4s, \c\().4s, \d\().4s
        add     \a\().4s, \a\().4s, \c\().4s
        .endm

        // out += sum * (row scales v27 * input scale)
        .macro  addin out, acc, lane
        scvtf   \acc\().4s, \acc\().4s, #4
        fmul    v28.4s, v27.4s, v26.s[\lane]
        fmla    \out\().4s, \acc\().4s, v28.4s
        .endm

func k_q4_gemm
        movi    v31.16b, #0xf0
        movi    v29.2d, #0
        movi    v30.2d, #0
        stp     d8, d9, [sp, #-16]!
        movi    v8.2d, #0
        movi    v9.2d, #0
        sxtw    x0, w0
        cmp     w5, #2
        b.eq    20f
        cmp     w5, #3
        b.eq    30f
        b.hi    40f

        cbz     x0, 19f
        .p2align 5
10:     decode
        ldr     d27, [x2], #8
        ldr     s26, [x4], #4
        fcvtl   v27.4s, v27.4h
        dot4    v18, v19, v20, v21
        addin   v29, v18, 0
        subs    x0, x0, #1
        b.ne    10b
19:     str     q29, [x6]
        b       99f

20:     cbz     x0, 29f
        .p2align 5
21:     decode
        ldr     d27, [x2], #8
        ldr     d26, [x4], #8
        fcvtl   v27.4s, v27.4h
        dot4    v18, v19, v20, v21
        dot4    v22, v23, v24, v25
        addin   v29, v18, 0
        addin   v30, v22, 1
        subs    x0, x0, #1
        b.ne    21b
29:     stp     q29, q30, [x6]
        b       99f

30:     cbz     x0, 39f
        .p2align 5
31:     decode
        ldr     d27, [x2], #8
        ldr     d26, [x4], #8
        ld1     {v26.s}[2], [x4], #4
        fcvtl   v27.4s, v27.4h
        dot2    v18, v19
        dot2    v20, v21
        dot2    v22, v23
        addin   v29, v18, 0
        addin   v30, v20, 1
        addin   v8, v22, 2
        subs    x0, x0, #1
        b.ne    31b
39:     stp     q29, q30, [x6]
        str     q8, [x6, #32]
        b       99f

40:     cbz     x0, 49f
        .p2align 5
41:     decode
        ldr     d27, [x2], #8
        ldr     q26, [x4], #16
        fcvtl   v27.4s, v27.4h
        dot2    v18, v19
        dot2    v20, v21
        dot2    v22, v23
        dot2    v24, v25
        addin   v29, v18, 0
        addin   v30, v20, 1
        addin   v8, v22, 2
        addin   v9, v24, 3
        subs    x0, x0, #1
        b.ne    41b
49:     stp     q29, q30, [x6]
        stp     q8, q9, [x6, #32]
99:     ldp     d8, d9, [sp], #16
        ret
endfunc k_q4_gemm

// ---- quantizing -------------------------------------------------------------
// k_quant_rows(x0 x, w1 nin, w2 cols, x3 a, x4 sa)
func k_quant_rows
        movz    w9, #0x42fe, lsl #16            // 127.0
        fmov    s7, w9
        sxtw    x1, w1
        sxtw    x2, w2
        lsr     x10, x2, #5                     // blocks
        cbz     x10, 9f
        mov     x9, #0                          // input j
1:      mul     x11, x9, x2
        add     x11, x0, x11, lsl #2            // &x[j][0]
        add     x12, x3, x9, lsl #5             // &a[0][j]
        add     x13, x4, x9, lsl #2             // &sa[0][j]
        mov     x14, x10
2:      ldp     q0, q1, [x11], #32
        ldp     q2, q3, [x11], #32
        ldp     q4, q5, [x11], #32
        ldp     q16, q17, [x11], #32
        fabs    v18.4s, v0.4s
        fabs    v19.4s, v1.4s
        fabs    v20.4s, v2.4s
        fabs    v21.4s, v3.4s
        fabs    v22.4s, v4.4s
        fabs    v23.4s, v5.4s
        fabs    v24.4s, v16.4s
        fabs    v25.4s, v17.4s
        fmax    v18.4s, v18.4s, v19.4s
        fmax    v20.4s, v20.4s, v21.4s
        fmax    v22.4s, v22.4s, v23.4s
        fmax    v24.4s, v24.4s, v25.4s
        fmax    v18.4s, v18.4s, v20.4s
        fmax    v22.4s, v22.4s, v24.4s
        fmax    v18.4s, v18.4s, v22.4s
        fmaxv   s6, v18.4s
        fdiv    s19, s7, s6                     // 127 / max
        fdiv    s20, s6, s7                     // the scale
        fcmp    s6, #0.0
        fcsel   s19, s19, s6, gt                // all zero: factor 0
        str     s20, [x13]
        fmul    v0.4s, v0.4s, v19.s[0]
        fmul    v1.4s, v1.4s, v19.s[0]
        fmul    v2.4s, v2.4s, v19.s[0]
        fmul    v3.4s, v3.4s, v19.s[0]
        fmul    v4.4s, v4.4s, v19.s[0]
        fmul    v5.4s, v5.4s, v19.s[0]
        fmul    v16.4s, v16.4s, v19.s[0]
        fmul    v17.4s, v17.4s, v19.s[0]
        fcvtns  v0.4s, v0.4s
        fcvtns  v1.4s, v1.4s
        fcvtns  v2.4s, v2.4s
        fcvtns  v3.4s, v3.4s
        fcvtns  v4.4s, v4.4s
        fcvtns  v5.4s, v5.4s
        fcvtns  v16.4s, v16.4s
        fcvtns  v17.4s, v17.4s
        uzp1    v0.8h, v0.8h, v1.8h
        uzp1    v2.8h, v2.8h, v3.8h
        uzp1    v4.8h, v4.8h, v5.8h
        uzp1    v16.8h, v16.8h, v17.8h
        uzp1    v0.16b, v0.16b, v2.16b
        uzp1    v4.16b, v4.16b, v16.16b
        stp     q0, q4, [x12]
        add     x12, x12, x1, lsl #5
        add     x13, x13, x1, lsl #2
        subs    x14, x14, #1
        b.ne    2b
        add     x9, x9, #1
        cmp     x9, x1
        b.lo    1b
9:      ret
endfunc k_quant_rows

// float k_quant_vec(x0 x, w1 n, x2 a)
func k_quant_vec
        sxtw    x1, w1
        movi    v18.2d, #0
        mov     x9, x0
        lsr     x10, x1, #4
        cbz     x10, 2f
1:      ldp     q0, q1, [x9], #32
        ldp     q2, q3, [x9], #32
        fabs    v0.4s, v0.4s
        fabs    v1.4s, v1.4s
        fabs    v2.4s, v2.4s
        fabs    v3.4s, v3.4s
        fmax    v0.4s, v0.4s, v1.4s
        fmax    v2.4s, v2.4s, v3.4s
        fmax    v0.4s, v0.4s, v2.4s
        fmax    v18.4s, v18.4s, v0.4s
        subs    x10, x10, #1
        b.ne    1b
2:      fmaxv   s6, v18.4s
        ands    x10, x1, #15
        b.eq    4f
3:      ldr     s0, [x9], #4
        fabs    s0, s0
        fmax    s6, s6, s0
        subs    x10, x10, #1
        b.ne    3b
4:      movz    w9, #0x42fe, lsl #16            // 127.0
        fmov    s7, w9
        fdiv    s19, s7, s6
        fcmp    s6, #0.0
        fcsel   s19, s19, s6, gt
        lsr     x10, x1, #4
        cbz     x10, 6f
5:      ldp     q0, q1, [x0], #32
        ldp     q2, q3, [x0], #32
        fmul    v0.4s, v0.4s, v19.s[0]
        fmul    v1.4s, v1.4s, v19.s[0]
        fmul    v2.4s, v2.4s, v19.s[0]
        fmul    v3.4s, v3.4s, v19.s[0]
        fcvtns  v0.4s, v0.4s
        fcvtns  v1.4s, v1.4s
        fcvtns  v2.4s, v2.4s
        fcvtns  v3.4s, v3.4s
        uzp1    v0.8h, v0.8h, v1.8h
        uzp1    v2.8h, v2.8h, v3.8h
        uzp1    v0.16b, v0.16b, v2.16b
        str     q0, [x2], #16
        subs    x10, x10, #1
        b.ne    5b
6:      ands    x10, x1, #15
        b.eq    8f
7:      ldr     s0, [x0], #4
        fmul    s0, s0, s19
        fcvtns  w9, s0
        strb    w9, [x2], #1
        subs    x10, x10, #1
        b.ne    7b
8:      fdiv    s0, s6, s7
        ret
endfunc k_quant_vec

// ---- output list ------------------------------------------------------------
// k_q8_rows(w0 nrows, w1 cols, x2 w, x3 sw, x4 a, s0 sa, x5 out)
func k_q8_rows
        dup     v30.4s, v0.s[0]                 // sa
        sxtw    x0, w0
        sxtw    x1, w1
        lsr     x9, x0, #2                      // groups of 4 rows
        cbz     x9, 5f
1:      mov     x10, x2                         // the four rows
        add     x11, x2, x1
        add     x12, x11, x1
        add     x13, x12, x1
        add     x2, x13, x1
        mov     x14, x4
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
        lsr     x15, x1, #5
        cbz     x15, 3f
2:      ldp     q0, q1, [x14], #32
        ldp     q2, q3, [x10], #32
        ldp     q4, q5, [x11], #32
        ldp     q6, q7, [x12], #32
        ldp     q24, q25, [x13], #32
        prfm    pldl1strm, [x10, #512]
        prfm    pldl1strm, [x11, #512]
        prfm    pldl1strm, [x12, #512]
        prfm    pldl1strm, [x13, #512]
        sdot    v16.4s, v2.16b, v0.16b
        sdot    v17.4s, v4.16b, v0.16b
        sdot    v18.4s, v6.16b, v0.16b
        sdot    v19.4s, v24.16b, v0.16b
        sdot    v20.4s, v3.16b, v1.16b
        sdot    v21.4s, v5.16b, v1.16b
        sdot    v22.4s, v7.16b, v1.16b
        sdot    v23.4s, v25.16b, v1.16b
        subs    x15, x15, #1
        b.ne    2b
3:      tbz     x1, #4, 4f
        ldr     q0, [x14]
        ldr     q2, [x10]
        ldr     q4, [x11]
        ldr     q6, [x12]
        ldr     q24, [x13]
        sdot    v16.4s, v2.16b, v0.16b
        sdot    v17.4s, v4.16b, v0.16b
        sdot    v18.4s, v6.16b, v0.16b
        sdot    v19.4s, v24.16b, v0.16b
4:      add     v16.4s, v16.4s, v20.4s
        add     v17.4s, v17.4s, v21.4s
        add     v18.4s, v18.4s, v22.4s
        add     v19.4s, v19.4s, v23.4s
        addp    v16.4s, v16.4s, v17.4s
        addp    v18.4s, v18.4s, v19.4s
        addp    v16.4s, v16.4s, v18.4s
        ldr     q1, [x3], #16
        fmul    v1.4s, v1.4s, v30.4s
        scvtf   v16.4s, v16.4s
        fmul    v16.4s, v16.4s, v1.4s
        str     q16, [x5], #16
        subs    x9, x9, #1
        b.ne    1b
5:      ands    x9, x0, #3
        b.eq    9f
6:      mov     x14, x4
        movi    v16.2d, #0
        lsr     x15, x1, #4
        cbz     x15, 8f
7:      ldr     q0, [x14], #16
        ldr     q2, [x2], #16
        sdot    v16.4s, v2.16b, v0.16b
        subs    x15, x15, #1
        b.ne    7b
8:      addv    s16, v16.4s
        ldr     s1, [x3], #4
        fmul    s1, s1, s30
        scvtf   s16, s16
        fmul    s16, s16, s1
        str     s16, [x5], #4
        subs    x9, x9, #1
        b.ne    6b
9:      ret
endfunc k_q8_rows

// ---- vectors ----------------------------------------------------------------
// float k_rms(x0 x, w1 n)
func k_rms
        sxtw    x1, w1
        cbz     x1, 8f
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
        lsr     x9, x1, #5
        cbz     x9, 2f
1:      ldp     q0, q1, [x0], #32
        ldp     q2, q3, [x0], #32
        ldp     q4, q5, [x0], #32
        ldp     q6, q7, [x0], #32
        fmla    v16.4s, v0.4s, v0.4s
        fmla    v17.4s, v1.4s, v1.4s
        fmla    v18.4s, v2.4s, v2.4s
        fmla    v19.4s, v3.4s, v3.4s
        fmla    v20.4s, v4.4s, v4.4s
        fmla    v21.4s, v5.4s, v5.4s
        fmla    v22.4s, v6.4s, v6.4s
        fmla    v23.4s, v7.4s, v7.4s
        subs    x9, x9, #1
        b.ne    1b
2:      and     x9, x1, #31
        lsr     x9, x9, #2
        cbz     x9, 4f
3:      ldr     q0, [x0], #16
        fmla    v16.4s, v0.4s, v0.4s
        subs    x9, x9, #1
        b.ne    3b
4:      fadd    v16.4s, v16.4s, v17.4s
        fadd    v18.4s, v18.4s, v19.4s
        fadd    v20.4s, v20.4s, v21.4s
        fadd    v22.4s, v22.4s, v23.4s
        fadd    v16.4s, v16.4s, v18.4s
        fadd    v20.4s, v20.4s, v22.4s
        fadd    v16.4s, v16.4s, v20.4s
        faddp   v16.4s, v16.4s, v16.4s
        faddp   s16, v16.2s
        ands    x9, x1, #3
        b.eq    6f
5:      ldr     s0, [x0], #4
        fmadd   s16, s0, s0, s16
        subs    x9, x9, #1
        b.ne    5b
6:      scvtf   s0, x1
        fdiv    s16, s16, s0
        fsqrt   s0, s16
        ret
8:      fmov    s0, wzr
        ret
endfunc k_rms

// k_scale_mul(x0 y, x1 x, x2 w, s0 s, w3 n)
func k_scale_mul
        sxtw    x3, w3
        lsr     x9, x3, #4
        cbz     x9, 2f
1:      ldp     q16, q17, [x1], #32
        ldp     q18, q19, [x1], #32
        ldp     q20, q21, [x2], #32
        ldp     q22, q23, [x2], #32
        fmul    v16.4s, v16.4s, v20.4s
        fmul    v17.4s, v17.4s, v21.4s
        fmul    v18.4s, v18.4s, v22.4s
        fmul    v19.4s, v19.4s, v23.4s
        fmul    v16.4s, v16.4s, v0.s[0]
        fmul    v17.4s, v17.4s, v0.s[0]
        fmul    v18.4s, v18.4s, v0.s[0]
        fmul    v19.4s, v19.4s, v0.s[0]
        stp     q16, q17, [x0], #32
        stp     q18, q19, [x0], #32
        subs    x9, x9, #1
        b.ne    1b
2:      ands    x9, x3, #15
        b.eq    4f
3:      ldr     s16, [x1], #4
        ldr     s20, [x2], #4
        fmul    s16, s16, s20
        fmul    s16, s16, s0
        str     s16, [x0], #4
        subs    x9, x9, #1
        b.ne    3b
4:      ret
endfunc k_scale_mul

// k_add(x0 y, x1 x, w2 n)
func k_add
        sxtw    x2, w2
        lsr     x9, x2, #4
        cbz     x9, 2f
1:      ldp     q0, q1, [x0]
        ldp     q2, q3, [x0, #32]
        ldp     q4, q5, [x1], #32
        ldp     q6, q7, [x1], #32
        fadd    v0.4s, v0.4s, v4.4s
        fadd    v1.4s, v1.4s, v5.4s
        fadd    v2.4s, v2.4s, v6.4s
        fadd    v3.4s, v3.4s, v7.4s
        stp     q0, q1, [x0]
        stp     q2, q3, [x0, #32]
        add     x0, x0, #64
        subs    x9, x9, #1
        b.ne    1b
2:      ands    x9, x2, #15
        b.eq    4f
3:      ldr     s0, [x0]
        ldr     s1, [x1], #4
        fadd    s0, s0, s1
        str     s0, [x0], #4
        subs    x9, x9, #1
        b.ne    3b
4:      ret
endfunc k_add

// k_rope(x0 x, x1 cos, x2 sin, w3 d)
func k_rope
        sxtw    x3, w3
        add     x4, x0, x3, lsl #1              // the second half: d/2 floats on
        lsr     x9, x3, #3
        cbz     x9, 2f
1:      ldr     q0, [x0]
        ldr     q1, [x4]
        ldr     q2, [x1], #16
        ldr     q3, [x2], #16
        fmul    v4.4s, v0.4s, v2.4s
        fmul    v5.4s, v0.4s, v3.4s
        fmls    v4.4s, v1.4s, v3.4s
        fmla    v5.4s, v1.4s, v2.4s
        str     q4, [x0], #16
        str     q5, [x4], #16
        subs    x9, x9, #1
        b.ne    1b
2:      ret
endfunc k_rope

// ---- exp, gelu, softmax -----------------------------------------------------
// e^x for |x| <= 87: x = n ln2 + r, e^r by its series up to r^5 (error 3e-6),
// times 2^n. Constants in v24..v31.
        .macro  expconsts
        const   v24, 0x3fb8aa3b                 // log2 e
        const   v25, 0x3f317200                 // ln 2, high part
        const   v26, 0x35bfbe8e                 // ln 2, low part
        const   v27, 0x3c088889                 // 1/120
        const   v28, 0x3d2aaaab                 // 1/24
        const   v29, 0x3e2aaaab                 // 1/6
        fmov    v30.4s, #0.5
        fmov    v31.4s, #1.0
        .endm
        .macro  vexp out, x, n, r, p
        fmul    \n\().4s, \x\().4s, v24.4s
        fcvtns  \n\().4s, \n\().4s
        scvtf   \r\().4s, \n\().4s
        fmls    \x\().4s, \r\().4s, v25.4s
        fmls    \x\().4s, \r\().4s, v26.4s      // x is now r
        mov     \out\().16b, v28.16b
        fmla    \out\().4s, v27.4s, \x\().4s
        mov     \p\().16b, v29.16b
        fmla    \p\().4s, \out\().4s, \x\().4s
        mov     \out\().16b, v30.16b
        fmla    \out\().4s, \p\().4s, \x\().4s
        mov     \p\().16b, v31.16b
        fmla    \p\().4s, \out\().4s, \x\().4s
        mov     \out\().16b, v31.16b
        fmla    \out\().4s, \p\().4s, \x\().4s
        shl     \n\().4s, \n\().4s, #23
        add     \out\().4s, \out\().4s, \n\().4s
        .endm

// gelu(v) = v / (1 + e^u), u = -2 sqrt(2/pi) v (1 + 0.044715 v^2)
// v0 = gate, v1 = up -> v0. Constants: v18 0.044715, v19 -2 sqrt(2/pi), v20 80,
// v21 -80.
        .macro  vgelu
        fmul    v2.4s, v0.4s, v0.4s
        mov     v3.16b, v31.16b
        fmla    v3.4s, v2.4s, v18.4s
        fmul    v3.4s, v3.4s, v0.4s
        fmul    v3.4s, v3.4s, v19.4s
        fmin    v3.4s, v3.4s, v20.4s
        fmax    v3.4s, v3.4s, v21.4s
        vexp    v4, v3, v5, v6, v7
        fadd    v4.4s, v4.4s, v31.4s
        frecpe  v5.4s, v4.4s
        frecps  v6.4s, v4.4s, v5.4s
        fmul    v5.4s, v5.4s, v6.4s
        frecps  v6.4s, v4.4s, v5.4s
        fmul    v5.4s, v5.4s, v6.4s
        fmul    v0.4s, v0.4s, v5.4s
        fmul    v0.4s, v0.4s, v1.4s
        .endm

// k_gelu_mul(x0 y, x1 gate, x2 up, w3 n)
func k_gelu_mul
        sxtw    x3, w3
        expconsts
        const   v18, 0x3d372713                 // 0.044715
        const   v19, 0xbfcc422a                 // -2 sqrt(2/pi)
        const   v20, 0x42a00000                 // 80
        const   v21, 0xc2a00000
        lsr     x9, x3, #2
        cbz     x9, 2f
        .p2align 4
1:      ldr     q0, [x1], #16
        ldr     q1, [x2], #16
        vgelu
        str     q0, [x0], #16
        subs    x9, x9, #1
        b.ne    1b
2:      ands    x9, x3, #3
        b.eq    4f
3:      ldr     s0, [x1], #4
        ldr     s1, [x2], #4
        vgelu
        str     s0, [x0], #4
        subs    x9, x9, #1
        b.ne    3b
4:      ret
endfunc k_gelu_mul

// values at v16 = max, v17 = -87: \v -> e^(\v - max), 0 below e^-87
        .macro  vsoft v, m
        fsub    \v\().4s, \v\().4s, v16.4s
        fcmgt   \m\().4s, \v\().4s, v17.4s
        fmax    \v\().4s, \v\().4s, v17.4s
        vexp    v5, \v, v6, v7, v18
        and     \v\().16b, v5.16b, \m\().16b
        .endm

// k_softmax(x0 x, w1 n)
func k_softmax
        sxtw    x1, w1
        cbz     x1, 9f
        const   v16, 0xff800000                 // -inf
        mov     v17.16b, v16.16b
        mov     v18.16b, v16.16b
        mov     v19.16b, v16.16b
        mov     x9, x0
        lsr     x10, x1, #4
        cbz     x10, 2f
1:      ldp     q0, q1, [x9], #32
        ldp     q2, q3, [x9], #32
        fmax    v16.4s, v16.4s, v0.4s
        fmax    v17.4s, v17.4s, v1.4s
        fmax    v18.4s, v18.4s, v2.4s
        fmax    v19.4s, v19.4s, v3.4s
        subs    x10, x10, #1
        b.ne    1b
2:      fmax    v16.4s, v16.4s, v17.4s
        fmax    v18.4s, v18.4s, v19.4s
        fmax    v16.4s, v16.4s, v18.4s
        fmaxv   s16, v16.4s
        ands    x10, x1, #15
        b.eq    4f
3:      ldr     s0, [x9], #4
        fmax    s16, s16, s0
        subs    x10, x10, #1
        b.ne    3b
4:      dup     v16.4s, v16.s[0]
        const   v17, 0xc2ae0000                 // -87
        expconsts
        movi    v20.2d, #0                      // four partial sums
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
        mov     x9, x0
        lsr     x10, x1, #4
        cbz     x10, 6f
        .p2align 4
5:      ldp     q0, q1, [x9]
        ldp     q2, q3, [x9, #32]
        vsoft   v0, v4
        vsoft   v1, v4
        vsoft   v2, v4
        vsoft   v3, v4
        fadd    v20.4s, v20.4s, v0.4s
        fadd    v21.4s, v21.4s, v1.4s
        fadd    v22.4s, v22.4s, v2.4s
        fadd    v23.4s, v23.4s, v3.4s
        stp     q0, q1, [x9]
        stp     q2, q3, [x9, #32]
        add     x9, x9, #64
        subs    x10, x10, #1
        b.ne    5b
6:      fadd    v20.4s, v20.4s, v21.4s
        fadd    v22.4s, v22.4s, v23.4s
        fadd    v20.4s, v20.4s, v22.4s
        faddp   v20.4s, v20.4s, v20.4s
        faddp   s20, v20.2s
        ands    x10, x1, #15
        b.eq    8f
7:      ldr     s0, [x9]
        vsoft   v0, v4
        str     s0, [x9], #4
        fadd    s20, s20, s0
        subs    x10, x10, #1
        b.ne    7b
8:      fmov    s21, #1.0
        fdiv    s20, s21, s20
        lsr     x10, x1, #4
        cbz     x10, 11f
10:     ldp     q0, q1, [x0]
        ldp     q2, q3, [x0, #32]
        fmul    v0.4s, v0.4s, v20.s[0]
        fmul    v1.4s, v1.4s, v20.s[0]
        fmul    v2.4s, v2.4s, v20.s[0]
        fmul    v3.4s, v3.4s, v20.s[0]
        stp     q0, q1, [x0]
        stp     q2, q3, [x0, #32]
        add     x0, x0, #64
        subs    x10, x10, #1
        b.ne    10b
11:     ands    x10, x1, #15
        b.eq    9f
12:     ldr     s0, [x0]
        fmul    s0, s0, s20
        str     s0, [x0], #4
        subs    x10, x10, #1
        b.ne    12b
9:      ret
endfunc k_softmax

// ---- attention ----------------------------------------------------------------
// k_attn_scores(x0 q, w1 nq, x2 k, x3 stride, w4 nkeys, w5 d, x6 out)
// Four queries x four keys at a time; then the rest one query at a time.

func k_attn_scores
        sxtw    x1, w1
        sxtw    x4, w4
        sxtw    x5, w5
        cbz     x4, 99f
10:     cmp     x1, #4
        b.lo    50f
        mov     x7, #0                          // key
11:     sub     x9, x4, x7
        cmp     x9, #4
        b.lo    20f
        mul     x14, x7, x3
        add     x14, x2, x14
        add     x15, x14, x3
        add     x16, x15, x3
        add     x17, x16, x3
        mov     x9, x0
        add     x10, x9, x5
        add     x11, x10, x5
        add     x12, x11, x5
        .irp    r, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        movi    v\r\().2d, #0
        .endr
        mov     x13, x5
12:     ldr     q0, [x9], #16
        ldr     q1, [x10], #16
        ldr     q2, [x11], #16
        ldr     q3, [x12], #16
        ldr     q4, [x14], #16
        ldr     q5, [x15], #16
        ldr     q6, [x16], #16
        ldr     q7, [x17], #16
        sdot    v16.4s, v0.16b, v4.16b
        sdot    v17.4s, v0.16b, v5.16b
        sdot    v18.4s, v0.16b, v6.16b
        sdot    v19.4s, v0.16b, v7.16b
        sdot    v20.4s, v1.16b, v4.16b
        sdot    v21.4s, v1.16b, v5.16b
        sdot    v22.4s, v1.16b, v6.16b
        sdot    v23.4s, v1.16b, v7.16b
        sdot    v24.4s, v2.16b, v4.16b
        sdot    v25.4s, v2.16b, v5.16b
        sdot    v26.4s, v2.16b, v6.16b
        sdot    v27.4s, v2.16b, v7.16b
        sdot    v28.4s, v3.16b, v4.16b
        sdot    v29.4s, v3.16b, v5.16b
        sdot    v30.4s, v3.16b, v6.16b
        sdot    v31.4s, v3.16b, v7.16b
        subs    x13, x13, #16
        b.ne    12b
        addp    v16.4s, v16.4s, v17.4s
        addp    v18.4s, v18.4s, v19.4s
        addp    v20.4s, v20.4s, v21.4s
        addp    v22.4s, v22.4s, v23.4s
        addp    v24.4s, v24.4s, v25.4s
        addp    v26.4s, v26.4s, v27.4s
        addp    v28.4s, v28.4s, v29.4s
        addp    v30.4s, v30.4s, v31.4s
        addp    v16.4s, v16.4s, v18.4s
        addp    v20.4s, v20.4s, v22.4s
        addp    v24.4s, v24.4s, v26.4s
        addp    v28.4s, v28.4s, v30.4s
        add     x9, x6, x7, lsl #2
        str     q16, [x9]
        add     x9, x9, x4, lsl #2
        str     q20, [x9]
        add     x9, x9, x4, lsl #2
        str     q24, [x9]
        add     x9, x9, x4, lsl #2
        str     q28, [x9]
        add     x7, x7, #4
        b       11b
        // the last keys, one pair at a time
20:     cmp     x7, x4
        b.hs    30f
        mov     x8, #0                          // query of this group
21:     madd    x9, x8, x5, x0
        madd    x10, x7, x3, x2
        movi    v16.2d, #0
        mov     x13, x5
22:     ldr     q0, [x9], #16
        ldr     q4, [x10], #16
        sdot    v16.4s, v0.16b, v4.16b
        subs    x13, x13, #16
        b.ne    22b
        addv    s16, v16.4s
        madd    x9, x8, x4, x7
        str     s16, [x6, x9, lsl #2]
        add     x8, x8, #1
        cmp     x8, #4
        b.lo    21b
        add     x7, x7, #1
        b       20b
30:     add     x0, x0, x5, lsl #2
        add     x9, x4, x4
        add     x6, x6, x9, lsl #3              // 4 rows of nkeys int32
        sub     x1, x1, #4
        b       10b

        // one query (also the path of writing): 4 keys, 32 bytes a step
50:     cbz     x1, 99f
        mov     x14, x2                         // key pointer
        mov     x8, x6                          // out
        mov     x7, x4                          // keys left
51:     cmp     x7, #4
        b.lo    60f
        mov     x10, x14
        add     x11, x10, x3
        add     x12, x11, x3
        add     x15, x12, x3
        add     x14, x15, x3
        prfm    pldl1keep, [x14]
        mov     x9, x0
        .irp    r, 16,17,18,19,20,21,22,23
        movi    v\r\().2d, #0
        .endr
        lsr     x13, x5, #5
        cbz     x13, 53f
52:     ldp     q0, q1, [x9], #32
        ldp     q2, q3, [x10], #32
        ldp     q4, q5, [x11], #32
        ldp     q6, q7, [x12], #32
        ldp     q24, q25, [x15], #32
        sdot    v16.4s, v0.16b, v2.16b
        sdot    v17.4s, v0.16b, v4.16b
        sdot    v18.4s, v0.16b, v6.16b
        sdot    v19.4s, v0.16b, v24.16b
        sdot    v20.4s, v1.16b, v3.16b
        sdot    v21.4s, v1.16b, v5.16b
        sdot    v22.4s, v1.16b, v7.16b
        sdot    v23.4s, v1.16b, v25.16b
        subs    x13, x13, #1
        b.ne    52b
53:     tbz     x5, #4, 54f
        ldr     q0, [x9]
        ldr     q2, [x10]
        ldr     q4, [x11]
        ldr     q6, [x12]
        ldr     q24, [x15]
        sdot    v16.4s, v0.16b, v2.16b
        sdot    v17.4s, v0.16b, v4.16b
        sdot    v18.4s, v0.16b, v6.16b
        sdot    v19.4s, v0.16b, v24.16b
54:     add     v16.4s, v16.4s, v20.4s
        add     v17.4s, v17.4s, v21.4s
        add     v18.4s, v18.4s, v22.4s
        add     v19.4s, v19.4s, v23.4s
        addp    v16.4s, v16.4s, v17.4s
        addp    v18.4s, v18.4s, v19.4s
        addp    v16.4s, v16.4s, v18.4s
        str     q16, [x8], #16
        sub     x7, x7, #4
        b       51b
60:     cbz     x7, 70f
        mov     x9, x0
        mov     x10, x14
        add     x14, x14, x3
        movi    v16.2d, #0
        mov     x13, x5
61:     ldr     q0, [x9], #16
        ldr     q4, [x10], #16
        sdot    v16.4s, v0.16b, v4.16b
        subs    x13, x13, #16
        b.ne    61b
        addv    s16, v16.4s
        str     s16, [x8], #4
        sub     x7, x7, #1
        b       60b
70:     add     x0, x0, x5
        add     x6, x6, x4, lsl #2
        sub     x1, x1, #1
        b       50b
99:     ret
endfunc k_attn_scores

// k_add_values(x0 y, x1 v, x2 stride, x3 weight, w4 n, w5 d)
// 64 columns at a time stay in v16..v31 while all vectors are added.

        .macro  add16 bytes, y0, y1, y2, y3
        sxtl    v5.8h, \bytes\().8b
        sxtl2   v6.8h, \bytes\().16b
        scvtf   v5.8h, v5.8h                    // int8 is exact in half precision
        scvtf   v6.8h, v6.8h
        fcvtl   v7.4s, v5.4h
        fcvtl2  v5.4s, v5.8h
        fmla    \y0\().4s, v7.4s, v0.4s
        fmla    \y1\().4s, v5.4s, v0.4s
        fcvtl   v7.4s, v6.4h
        fcvtl2  v6.4s, v6.8h
        fmla    \y2\().4s, v7.4s, v0.4s
        fmla    \y3\().4s, v6.4s, v0.4s
        .endm

func k_add_values
        sxtw    x4, w4
        sxtw    x5, w5
        cbz     x4, 9f
        mov     x9, #0                          // column
1:      sub     x10, x5, x9
        cmp     x10, #64
        b.lt    4f
        add     x11, x0, x9, lsl #2
        ldp     q16, q17, [x11]
        ldp     q18, q19, [x11, #32]
        ldp     q20, q21, [x11, #64]
        ldp     q22, q23, [x11, #96]
        ldp     q24, q25, [x11, #128]
        ldp     q26, q27, [x11, #160]
        ldp     q28, q29, [x11, #192]
        ldp     q30, q31, [x11, #224]
        add     x12, x1, x9
        mov     x13, x3
        mov     x14, x4
2:      ld1r    {v0.4s}, [x13], #4
        ldp     q1, q2, [x12]
        ldp     q3, q4, [x12, #32]
        add     x12, x12, x2
        add16   v1, v16, v17, v18, v19
        add16   v2, v20, v21, v22, v23
        add16   v3, v24, v25, v26, v27
        add16   v4, v28, v29, v30, v31
        subs    x14, x14, #1
        b.ne    2b
        stp     q16, q17, [x11]
        stp     q18, q19, [x11, #32]
        stp     q20, q21, [x11, #64]
        stp     q22, q23, [x11, #96]
        stp     q24, q25, [x11, #128]
        stp     q26, q27, [x11, #160]
        stp     q28, q29, [x11, #192]
        stp     q30, q31, [x11, #224]
        add     x9, x9, #64
        b       1b
4:      cmp     x9, x5
        b.ge    9f
        add     x11, x0, x9, lsl #2
        ldp     q16, q17, [x11]
        ldp     q18, q19, [x11, #32]
        add     x12, x1, x9
        mov     x13, x3
        mov     x14, x4
5:      ld1r    {v0.4s}, [x13], #4
        ldr     q1, [x12]
        add     x12, x12, x2
        add16   v1, v16, v17, v18, v19
        subs    x14, x14, #1
        b.ne    5b
        stp     q16, q17, [x11]
        stp     q18, q19, [x11, #32]
        add     x9, x9, #16
        b       4b
9:      ret
endfunc k_add_values
// k_add_heads(x0 y, x1 ystride, w2 nh, x3 v, x4 stride, x5 w, w6 n, w7 d)
// 16 columns at a time: their sums for all heads stay in v16..v31 while all
// vectors are added. A vector is turned into floats (v0..v3) once for all heads.
// v4: its weights. The sums are fused like those of k_add_values.

        // load or store the 4 registers of one head; x9 = its place, x1 = step
        .macro  heads op, nh
        add     x9, x0, x14
        \op     q16, q17, [x9]
        \op     q18, q19, [x9, #32]
        .if \nh > 1
        add     x9, x9, x1
        \op     q20, q21, [x9]
        \op     q22, q23, [x9, #32]
        .endif
        .if \nh > 2
        add     x9, x9, x1
        \op     q24, q25, [x9]
        \op     q26, q27, [x9, #32]
        .endif
        .if \nh > 3
        add     x9, x9, x1
        \op     q28, q29, [x9]
        \op     q30, q31, [x9, #32]
        .endif
        .endm

        .macro  mixhead lane, a, b, c, d
        fmla    \a\().4s, v0.4s, v4.s[\lane]
        fmla    \b\().4s, v1.4s, v4.s[\lane]
        fmla    \c\().4s, v2.4s, v4.s[\lane]
        fmla    \d\().4s, v3.4s, v4.s[\lane]
        .endm

        .macro  mixloop nh
1:      heads   ldp, \nh
        add     x10, x3, x13                    // from column x13
        mov     x12, x5
        mov     x15, x6
        .p2align 5
2:      ldr     q6, [x10]
        add     x10, x10, x4
        ldr     q4, [x12], #16
        sxtl    v1.8h, v6.8b
        sxtl2   v3.8h, v6.16b
        sxtl    v0.4s, v1.4h
        sxtl2   v1.4s, v1.8h
        sxtl    v2.4s, v3.4h
        sxtl2   v3.4s, v3.8h
        scvtf   v0.4s, v0.4s
        scvtf   v1.4s, v1.4s
        scvtf   v2.4s, v2.4s
        scvtf   v3.4s, v3.4s
        mixhead 0, v16, v17, v18, v19
        .if \nh > 1
        mixhead 1, v20, v21, v22, v23
        .endif
        .if \nh > 2
        mixhead 2, v24, v25, v26, v27
        .endif
        .if \nh > 3
        mixhead 3, v28, v29, v30, v31
        .endif
        subs    x15, x15, #1
        b.ne    2b
        heads   stp, \nh
        add     x14, x14, #64
        add     x13, x13, #16
        cmp     x13, x7
        b.lo    1b
        ret
        .endm

func k_add_heads
        sxtw    x2, w2
        sxtw    x6, w6
        sxtw    x7, w7
        cbz     x6, 9f
        cbz     x7, 9f
        lsl     x1, x1, #2                      // bytes
        mov     x13, #0                         // column
        mov     x14, #0                         // its place in a row of y, bytes
        cmp     x2, #2
        b.lo    11f
        b.eq    12f
        cmp     x2, #3
        b.eq    13f
        mixloop 4
11:     mixloop 1
12:     mixloop 2
13:     mixloop 3
9:      ret
endfunc k_add_heads

// k_mix_heads(x0 y, x1 ystride, w2 nh, x3 v, x4 stride, x5 w, x6 scale, w7 n,
// [sp] d)
// 16 columns at a time: their int32 sums for all heads stay in v16..v31. Four
// vectors are turned (two zips) so that each 32-bit lane holds the 4 values of
// one column; SDOT by element takes the 4 weights of one head (lane h of v4).

        .macro  sdothead lane, a, b, c, d
        sdot    \a\().4s, v0.16b, v4.4b[\lane]
        sdot    \b\().4s, v1.16b, v4.4b[\lane]
        sdot    \c\().4s, v2.16b, v4.4b[\lane]
        sdot    \d\().4s, v3.16b, v4.4b[\lane]
        .endm

        .macro  zerohead a, b, c, d
        movi    \a\().2d, #0
        movi    \b\().2d, #0
        movi    \c\().2d, #0
        movi    \d\().2d, #0
        .endm

        // y[16 columns of head `head`] += scale[head] * its sums; x14 = its
        // place in y, x16 = where its scale is
        .macro  outhead a, b, c, d
        ld1r    {v4.4s}, [x16], #4
        scvtf   \a\().4s, \a\().4s
        scvtf   \b\().4s, \b\().4s
        scvtf   \c\().4s, \c\().4s
        scvtf   \d\().4s, \d\().4s
        ldp     q0, q1, [x14]
        ldp     q2, q3, [x14, #32]
        fmla    v0.4s, \a\().4s, v4.4s
        fmla    v1.4s, \b\().4s, v4.4s
        fmla    v2.4s, \c\().4s, v4.4s
        fmla    v3.4s, \d\().4s, v4.4s
        stp     q0, q1, [x14]
        stp     q2, q3, [x14, #32]
        add     x14, x14, x1
        .endm

        .macro  intloop nh
1:      zerohead v16, v17, v18, v19
        .if \nh > 1
        zerohead v20, v21, v22, v23
        .endif
        .if \nh > 2
        zerohead v24, v25, v26, v27
        .endif
        .if \nh > 3
        zerohead v28, v29, v30, v31
        .endif
        add     x10, x3, x9                     // vectors 0 and 1 of the four
        add     x11, x10, x4, lsl #1            // 2 and 3
        mov     x12, x5
        mov     x15, x7
        .p2align 5
2:      ldr     q0, [x10]
        ldr     q1, [x10, x4]
        ldr     q2, [x11]
        ldr     q3, [x11, x4]
        add     x10, x10, x8
        add     x11, x11, x8
        ldr     q4, [x12], #16
        zip1    v5.16b, v0.16b, v1.16b
        zip2    v6.16b, v0.16b, v1.16b
        zip1    v7.16b, v2.16b, v3.16b
        zip2    v3.16b, v2.16b, v3.16b
        zip1    v0.8h, v5.8h, v7.8h
        zip2    v1.8h, v5.8h, v7.8h
        zip1    v2.8h, v6.8h, v3.8h
        zip2    v3.8h, v6.8h, v3.8h
        sdothead 0, v16, v17, v18, v19
        .if \nh > 1
        sdothead 1, v20, v21, v22, v23
        .endif
        .if \nh > 2
        sdothead 2, v24, v25, v26, v27
        .endif
        .if \nh > 3
        sdothead 3, v28, v29, v30, v31
        .endif
        subs    x15, x15, #4
        b.ne    2b
        add     x14, x0, x9, lsl #2
        mov     x16, x6
        outhead v16, v17, v18, v19
        .if \nh > 1
        outhead v20, v21, v22, v23
        .endif
        .if \nh > 2
        outhead v24, v25, v26, v27
        .endif
        .if \nh > 3
        outhead v28, v29, v30, v31
        .endif
        add     x9, x9, #16
        cmp     x9, x13
        b.lo    1b
        ret
        .endm

func k_mix_heads
        ldrsw   x13, [sp]                       // d
        sxtw    x2, w2
        sxtw    x7, w7
        cbz     x7, 9f
        cbz     x13, 9f
        lsl     x1, x1, #2                      // bytes
        lsl     x8, x4, #2                      // four vectors
        mov     x9, #0                          // column
        cmp     x2, #2
        b.lo    11f
        b.eq    12f
        cmp     x2, #3
        b.eq    13f
        intloop 4
11:     intloop 1
12:     intloop 2
13:     intloop 3
9:      ret
endfunc k_mix_heads

// float k_mix_round(x0 g, s0 mul, w1 n, x2 w)
// The largest first, then 16 values at a time into 4 groups of 4 bytes.
func k_mix_round
        sxtw    x1, w1
        movi    v16.4s, #0
        mov     x9, x0
        mov     x10, x1
        cbz     x10, 9f
1:      ldr     q1, [x9], #16
        fmul    v1.4s, v1.4s, v0.s[0]
        fmax    v16.4s, v16.4s, v1.4s
        subs    x10, x10, #4
        b.ne    1b
        fmaxv   s16, v16.4s                     // top
        const   v17, 0x0da24260                 // 1e-30
        fcmp    s16, s17
        b.lt    7f
        const   v18, 0x42fe0000                 // 127.0
        fdiv    s19, s18, s16                   // back = 127 / top
        fdiv    s20, s16, s18                   // the scale
        mov     x11, #16
        cmp     x1, #16
        b.lo    3f
2:      ldp     q1, q2, [x0], #32
        ldp     q3, q4, [x0], #32
        fmul    v1.4s, v1.4s, v0.s[0]
        fmul    v2.4s, v2.4s, v0.s[0]
        fmul    v3.4s, v3.4s, v0.s[0]
        fmul    v4.4s, v4.4s, v0.s[0]
        fmul    v1.4s, v1.4s, v19.s[0]
        fmul    v2.4s, v2.4s, v19.s[0]
        fmul    v3.4s, v3.4s, v19.s[0]
        fmul    v4.4s, v4.4s, v19.s[0]
        fcvtns  v1.4s, v1.4s
        fcvtns  v2.4s, v2.4s
        fcvtns  v3.4s, v3.4s
        fcvtns  v4.4s, v4.4s
        sqxtn   v5.4h, v1.4s
        sqxtn2  v5.8h, v2.4s
        sqxtn   v6.4h, v3.4s
        sqxtn2  v6.8h, v4.4s
        sqxtn   v7.8b, v5.8h
        sqxtn2  v7.16b, v6.8h
        st1     {v7.s}[0], [x2], x11
        st1     {v7.s}[1], [x2], x11
        st1     {v7.s}[2], [x2], x11
        st1     {v7.s}[3], [x2], x11
        sub     x1, x1, #16
        cmp     x1, #16
        b.hs    2b
3:      cbz     x1, 5f
4:      ldr     q1, [x0], #16
        fmul    v1.4s, v1.4s, v0.s[0]
        fmul    v1.4s, v1.4s, v19.s[0]
        fcvtns  v1.4s, v1.4s
        sqxtn   v5.4h, v1.4s
        sqxtn   v7.8b, v5.8h
        st1     {v7.s}[0], [x2], x11
        subs    x1, x1, #4
        b.ne    4b
5:      fmov    s0, s20
        ret
7:      str     wzr, [x2], #16                  // nothing to add: zeros
        subs    x1, x1, #4
        b.ne    7b
9:      fmov    s0, wzr
        ret
endfunc k_mix_round

// float k_top_of(x0 x, w1 n)
func k_top_of
        sxtw    x1, w1
        movi    v0.4s, #0
        movi    v1.4s, #0
        subs    x1, x1, #16
        b.lt    2f
1:      ldp     q2, q3, [x0], #32
        ldp     q4, q5, [x0], #32
        fmax    v2.4s, v2.4s, v3.4s
        fmax    v4.4s, v4.4s, v5.4s
        fmax    v0.4s, v0.4s, v2.4s
        fmax    v1.4s, v1.4s, v4.4s
        subs    x1, x1, #16
        b.ge    1b
2:      fmax    v0.4s, v0.4s, v1.4s
        fmaxv   s0, v0.4s
        ands    x1, x1, #15
        b.eq    9f
3:      ldr     s1, [x0], #4
        fmax    s0, s0, s1
        subs    x1, x1, #1
        b.ne    3b
9:      ret
endfunc k_top_of

// ---- the sketch of the output list ------------------------------------------
// k_sketch(x0 ngroup, x1 bits, w2 nh, x3 tab, x4 out, w5 places)
// Two places a step: their bytes are split into nibbles once (v0..v3), then per
// state four TBL look-ups, the two places added in 8 bits (127 + 127 fits; with
// 640 places entries are at most 102) and widened into the 16-bit sums, which
// stay in registers for all places (384 or 640, at most 65,280).
// Sums: state 0 v16..v19, 1 v20..v23, 2 v24..v27, 3 v28..v31, 4 v8..v11
// (words 0-7, 8-15, 16-23, 24-31). Table pointers x5..x9, nibble mask v12,
// x13 bytes of one table or group, x14 steps of a group (places / 2).

        .macro  sketchstate ptr, s0, s1, s2, s3
        ldp     q4, q5, [\ptr], #32
        tbl     v6.16b, {v4.16b}, v0.16b        // place j, low nibbles
        tbl     v7.16b, {v5.16b}, v2.16b        // place j+1, low
        tbl     v4.16b, {v4.16b}, v1.16b        // place j, high
        tbl     v5.16b, {v5.16b}, v3.16b        // place j+1, high
        add     v6.16b, v6.16b, v7.16b
        add     v4.16b, v4.16b, v5.16b
        uaddw   \s0\().8h, \s0\().8h, v6.8b
        uaddw2  \s1\().8h, \s1\().8h, v6.16b
        uaddw   \s2\().8h, \s2\().8h, v4.8b
        uaddw2  \s3\().8h, \s3\().8h, v4.16b
        .endm

        .macro  zero4 a, b, c, d
        movi    \a\().2d, #0
        movi    \b\().2d, #0
        movi    \c\().2d, #0
        movi    \d\().2d, #0
        .endm

        .macro  store4 a, b, c, d
        stp     q\a, q\b, [x12]
        stp     q\c, q\d, [x12, #32]
        add     x12, x12, x10                   // same group, next state
        .endm

        .macro  sketchloop nh
1:      mov     x5, x3
        zero4   v16, v17, v18, v19
        .if \nh > 1
        add     x6, x3, x13
        zero4   v20, v21, v22, v23
        .endif
        .if \nh > 2
        add     x7, x6, x13
        zero4   v24, v25, v26, v27
        .endif
        .if \nh > 3
        add     x8, x7, x13
        zero4   v28, v29, v30, v31
        .endif
        .if \nh > 4
        add     x9, x8, x13
        zero4   v8, v9, v10, v11
        .endif
        mov     x11, x14
        .p2align 5
2:      ldp     q0, q2, [x1], #32
        prfm    pldl1strm, [x1, x13]            // one group ahead
        ushr    v1.16b, v0.16b, #4
        ushr    v3.16b, v2.16b, #4
        and     v0.16b, v0.16b, v12.16b
        and     v2.16b, v2.16b, v12.16b
        sketchstate x5, v16, v17, v18, v19
        .if \nh > 1
        sketchstate x6, v20, v21, v22, v23
        .endif
        .if \nh > 2
        sketchstate x7, v24, v25, v26, v27
        .endif
        .if \nh > 3
        sketchstate x8, v28, v29, v30, v31
        .endif
        .if \nh > 4
        sketchstate x9, v8, v9, v10, v11
        .endif
        subs    x11, x11, #1
        b.ne    2b
        mov     x12, x4
        store4  16, 17, 18, 19
        .if \nh > 1
        store4  20, 21, 22, 23
        .endif
        .if \nh > 2
        store4  24, 25, 26, 27
        .endif
        .if \nh > 3
        store4  28, 29, 30, 31
        .endif
        .if \nh > 4
        store4  8, 9, 10, 11
        .endif
        add     x4, x4, #64
        subs    x0, x0, #1
        b.ne    1b
        b       9f
        .endm

func k_sketch
        stp     d8, d9, [sp, #-48]!
        stp     d10, d11, [sp, #16]
        str     d12, [sp, #32]
        sxtw    x0, w0
        cmp     x0, #0
        b.le    9f
        lsl     x10, x0, #6                     // bytes of one state's sums
        sxtw    x13, w5                         // before x5 is used for a table
        lsl     x13, x13, #4                    // bytes of one table, one group
        lsr     x14, x13, #5                    // two places a step
        movi    v12.16b, #0x0f
        cmp     w2, #2
        b.eq    20f
        cmp     w2, #3
        b.eq    30f
        cmp     w2, #4
        b.eq    40f
        cmp     w2, #5
        b.eq    50f
        cmp     w2, #1
        b.ne    9f
        sketchloop 1
20:     sketchloop 2
30:     sketchloop 3
40:     sketchloop 4
50:     sketchloop 5
9:      ldp     d10, d11, [sp, #16]
        ldr     d12, [sp, #32]
        ldp     d8, d9, [sp], #48
        ret
endfunc k_sketch

// ---- the rotation -----------------------------------------------------------
// k_turn(x0 x, x1 sign1, x2 sign2, w3 parts). The additions are the ones of the
// C code in the same order, so the results are the same to the last bit.

        .macro  bf a, b, sum, dif
        fadd    v\sum\().4s, v\a\().4s, v\b\().4s
        fsub    v\dif\().4s, v\a\().4s, v\b\().4s
        .endm

        // Hadamard stages 1 and 2 inside register \r, through register \t
        // (v24 = 1,-1,1,-1 and v25 = 1,1,-1,-1)
        .macro  within r, t
        rev64   v\t\().4s, v\r\().4s
        fmla    v\t\().4s, v\r\().4s, v24.4s
        ext     v\r\().16b, v\t\().16b, v\t\().16b, #8
        fmla    v\r\().4s, v\t\().4s, v25.4s
        .endm

// 512 * x3 values, x14 -> x16, times the signs at x15: stages 1..16 in blocks of
// 32 (x3 = 3 or 5 pieces of 512)
turn_first:
        lsl     x17, x3, #4                     // 16 blocks a piece
1:      ldp     q0, q1, [x14], #32
        ldp     q2, q3, [x14], #32
        ldp     q4, q5, [x14], #32
        ldp     q6, q7, [x14], #32
        ldp     q16, q17, [x15], #32
        ldp     q18, q19, [x15], #32
        ldp     q20, q21, [x15], #32
        ldp     q22, q23, [x15], #32
        fmul    v0.4s, v0.4s, v16.4s
        fmul    v1.4s, v1.4s, v17.4s
        fmul    v2.4s, v2.4s, v18.4s
        fmul    v3.4s, v3.4s, v19.4s
        fmul    v4.4s, v4.4s, v20.4s
        fmul    v5.4s, v5.4s, v21.4s
        fmul    v6.4s, v6.4s, v22.4s
        fmul    v7.4s, v7.4s, v23.4s
        within  0, 16
        within  1, 17
        within  2, 18
        within  3, 19
        within  4, 20
        within  5, 21
        within  6, 22
        within  7, 23
        bf      0, 1, 16, 17                    // stage 4
        bf      2, 3, 18, 19
        bf      4, 5, 20, 21
        bf      6, 7, 22, 23
        bf      16, 18, 0, 2                    // stage 8
        bf      17, 19, 1, 3
        bf      20, 22, 4, 6
        bf      21, 23, 5, 7
        bf      0, 4, 16, 20                    // stage 16
        bf      1, 5, 17, 21
        bf      2, 6, 18, 22
        bf      3, 7, 19, 23
        stp     q16, q17, [x16], #32
        stp     q18, q19, [x16], #32
        stp     q20, q21, [x16], #32
        stp     q22, q23, [x16], #32
        subs    x17, x17, #1
        b.ne    1b
        ret

// stages 32..256 of the x3 pieces at x14, then times the f32 bits in w10
turn_rest:
        mov     x16, x3
1:      mov     x17, #8
2:      .irp    m, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        ldr     q\m, [x14, #128 * \m]
        .endr
        bf      0, 1, 16, 17                    // stage 32
        bf      2, 3, 18, 19
        bf      4, 5, 20, 21
        bf      6, 7, 22, 23
        bf      8, 9, 24, 25
        bf      10, 11, 26, 27
        bf      12, 13, 28, 29
        bf      14, 15, 30, 31
        bf      16, 18, 0, 2                    // stage 64
        bf      17, 19, 1, 3
        bf      20, 22, 4, 6
        bf      21, 23, 5, 7
        bf      24, 26, 8, 10
        bf      25, 27, 9, 11
        bf      28, 30, 12, 14
        bf      29, 31, 13, 15
        bf      0, 4, 16, 20                    // stage 128
        bf      1, 5, 17, 21
        bf      2, 6, 18, 22
        bf      3, 7, 19, 23
        bf      8, 12, 24, 28
        bf      9, 13, 25, 29
        bf      10, 14, 26, 30
        bf      11, 15, 27, 31
        bf      16, 24, 0, 8                    // stage 256
        bf      17, 25, 1, 9
        bf      18, 26, 2, 10
        bf      19, 27, 3, 11
        bf      20, 28, 4, 12
        bf      21, 29, 5, 13
        bf      22, 30, 6, 14
        bf      23, 31, 7, 15
        dup     v16.4s, w10
        .irp    m, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        fmul    v\m\().4s, v\m\().4s, v16.4s
        str     q\m, [x14, #128 * \m]
        .endr
        add     x14, x14, #16
        subs    x17, x17, #1
        b.ne    2b
        add     x14, x14, #2048 - 128           // next piece
        subs    x16, x16, #1
        b.ne    1b
        ret

func k_turn
        stp     x29, x30, [sp, #-80]!
        stp     d8, d9, [sp, #16]
        stp     d10, d11, [sp, #32]
        stp     d12, d13, [sp, #48]
        stp     d14, d15, [sp, #64]
        mov     x29, sp
        sxtw    x3, w3                          // parts; nothing below changes x3
        lsl     x9, x3, #11
        sub     sp, sp, x9                      // y: 6144 or 10240 bytes, written
        movz    w9, #0x3f80, lsl #16            // 1.0
        movz    w10, #0xbf80, lsl #16           // -1.0
        dup     v24.4s, w9
        mov     v24.s[1], w10
        mov     v24.s[3], w10
        dup     v25.4s, w9
        mov     v25.s[2], w10
        mov     v25.s[3], w10
        mov     x14, x0
        mov     x15, x1
        mov     x16, x0
        bl      turn_first
        mov     x14, x0
        movz    w10, #0x3f80, lsl #16
        bl      turn_rest
        mov     x9, x0                          // y[parts * i + p] = x[512p + i]
        cmp     x3, #5
        b.eq    2f
        add     x10, x0, #2048
        add     x11, x0, #4096
        mov     x12, sp
        mov     x13, #128
1:      ldr     q0, [x9], #16
        ldr     q1, [x10], #16
        ldr     q2, [x11], #16
        st3     {v0.4s, v1.4s, v2.4s}, [x12], #48
        subs    x13, x13, #1
        b.ne    1b
        b       4f
2:      mov     x12, sp                         // five pieces: i, i+1, i+2, i+3
        mov     x13, #128
3:      ldr     q0, [x9]
        ldr     q1, [x9, #2048]
        ldr     q2, [x9, #4096]
        ldr     q3, [x9, #6144]
        ldr     q4, [x9, #8192]
        add     x9, x9, #16
        .irp    l, 0,1,2,3
        st4     {v0.s, v1.s, v2.s, v3.s}[\l], [x12], #16
        st1     {v4.s}[\l], [x12], #4
        .endr
        subs    x13, x13, #1
        b.ne    3b
4:
        movz    w9, #0x3f80, lsl #16            // turn_rest used v24, v25
        movz    w10, #0xbf80, lsl #16
        dup     v24.4s, w9
        mov     v24.s[1], w10
        mov     v24.s[3], w10
        dup     v25.4s, w9
        mov     v25.s[2], w10
        mov     v25.s[3], w10
        mov     x14, sp
        mov     x15, x2
        mov     x16, x0
        bl      turn_first
        mov     x14, x0
        movz    w10, #0x3b00, lsl #16           // 1/512
        bl      turn_rest
        mov     sp, x29
        ldp     d8, d9, [sp, #16]
        ldp     d10, d11, [sp, #32]
        ldp     d12, d13, [sp, #48]
        ldp     d14, d15, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret
endfunc k_turn

// ---- the best k -------------------------------------------------------------
// int k_best(x0 score, w1 n, w2 k, x3 idx): a heap of k places in idx, lowest
// on top (s16, in all lanes of v16). Runs of 16 scores with nothing above it
// are passed over at once.

        // if score[x4] > threshold: replace the top and sink it
best_one:
        ldr     s0, [x0, x4, lsl #2]
        fcmp    s0, s16
        b.le    4f
        mov     x5, #0                          // at
1:      add     x6, x5, x5
        add     x6, x6, #1                      // child
        cmp     x6, x2
        b.ge    3f
        ldr     w7, [x3, x6, lsl #2]
        ldr     s1, [x0, x7, lsl #2]
        add     x8, x6, #1
        cmp     x8, x2
        b.ge    2f
        ldr     w9, [x3, x8, lsl #2]
        ldr     s2, [x0, x9, lsl #2]
        fcmp    s2, s1
        b.pl    2f
        mov     x6, x8
        mov     x7, x9
        fmov    s1, s2
2:      fcmp    s1, s0
        b.pl    3f
        str     w7, [x3, x5, lsl #2]
        mov     x5, x6
        b       1b
3:      str     w4, [x3, x5, lsl #2]
        ldr     w7, [x3]
        ldr     s16, [x0, x7, lsl #2]
        dup     v16.4s, v16.s[0]
4:      ret

func k_best
        sxtw    x1, w1
        sxtw    x2, w2
        cmp     x2, x1
        csel    x2, x1, x2, gt
        cmp     x2, #0
        b.le    9f
        mov     x14, x30
        mov     x4, #0                          // the first k move up
1:      ldr     s0, [x0, x4, lsl #2]
        mov     x5, x4
2:      cbz     x5, 3f
        sub     x6, x5, #1
        lsr     x6, x6, #1
        ldr     w7, [x3, x6, lsl #2]
        ldr     s1, [x0, x7, lsl #2]
        fcmp    s0, s1
        b.pl    3f
        str     w7, [x3, x5, lsl #2]
        mov     x5, x6
        b       2b
3:      str     w4, [x3, x5, lsl #2]
        add     x4, x4, #1
        cmp     x4, x2
        b.lt    1b
        ldr     w7, [x3]
        ldr     s16, [x0, x7, lsl #2]
        dup     v16.4s, v16.s[0]
4:      add     x10, x4, #16
        cmp     x10, x1
        b.gt    7f
        add     x11, x0, x4, lsl #2
        ldp     q0, q1, [x11]
        ldp     q2, q3, [x11, #32]
        fcmgt   v0.4s, v0.4s, v16.4s
        fcmgt   v1.4s, v1.4s, v16.4s
        fcmgt   v2.4s, v2.4s, v16.4s
        fcmgt   v3.4s, v3.4s, v16.4s
        orr     v0.16b, v0.16b, v1.16b
        orr     v2.16b, v2.16b, v3.16b
        orr     v0.16b, v0.16b, v2.16b
        umaxv   s0, v0.4s
        fmov    w11, s0
        cbnz    w11, 5f
        mov     x4, x10
        b       4b
5:      bl      best_one                        // one of these is higher
        add     x4, x4, #1
        cmp     x4, x10
        b.lt    5b
        b       4b
7:      cmp     x4, x1
        b.ge    8f
        bl      best_one
        add     x4, x4, #1
        b       7b
8:      mov     x30, x14
9:      cmp     x2, #0
        csel    x0, x2, xzr, gt
        ret
endfunc k_best
// ---- matrices with fixed ranges ---------------------------------------------
// k_quant_fixed(x0 x, w1 nin, w2 cols, s0 si, x3 a, x4 sum)
// fcvtns saturates to int32 and the two sqxtn saturate on to -128..127, which
// is the clamp of the C code; a NaN becomes 0.
func k_quant_fixed
        sxtw    x1, w1
        sxtw    x2, w2
        dup     v30.4s, v0.s[0]                 // si
        lsl     x10, x1, #6                     // bytes from block to block in a
        lsr     x11, x2, #6                     // blocks
        mov     x9, #0                          // input j
1:      mul     x12, x9, x2
        add     x12, x0, x12, lsl #2            // &x[j][0]
        add     x13, x3, x9, lsl #6             // &a[0][j][0]
        movi    v31.4s, #0                      // the sum
        mov     x14, x11
        cbz     x14, 3f
2:      .irp    part, 0,1,2,3
        ldp     q0, q1, [x12], #32
        ldp     q2, q3, [x12], #32
        fdiv    v0.4s, v0.4s, v30.4s
        fdiv    v1.4s, v1.4s, v30.4s
        fdiv    v2.4s, v2.4s, v30.4s
        fdiv    v3.4s, v3.4s, v30.4s
        fcvtns  v0.4s, v0.4s
        fcvtns  v1.4s, v1.4s
        fcvtns  v2.4s, v2.4s
        fcvtns  v3.4s, v3.4s
        sqxtn   v4.4h, v0.4s
        sqxtn2  v4.8h, v1.4s
        sqxtn   v5.4h, v2.4s
        sqxtn2  v5.8h, v3.4s
        sqxtn   v6.8b, v4.8h
        sqxtn2  v6.16b, v5.8h
        saddlp  v7.8h, v6.16b
        sadalp  v31.4s, v7.8h
        str     q6, [x13, #16 * \part]
        .endr
        add     x13, x13, x10
        subs    x14, x14, #1
        b.ne    2b
3:      addv    s31, v31.4s
        str     s31, [x4], #4
        add     x9, x9, #1
        cmp     x9, x1
        b.lo    1b
        ret
endfunc k_quant_fixed

// k_n4_gemm(w0 nblk, x1 w, x2 a, w3 nin, x4 out, x5 prefetch)
// One half block: the 64 weight bytes become v0..v3 (low nibbles) and v4..v7
// (high), register k = columns 4k..4k+3 (high: 16 on) of the four rows. Each is
// multiplied with those 4 columns of a of every input. The sums stay whole
// numbers in registers over all blocks.

        .macro  n4half
        ldp     q0, q1, [x1], #32
        ldp     q2, q3, [x1], #32
        prfm    pldl1strm, [x1, x5]
        ushr    v4.16b, v0.16b, #4
        ushr    v5.16b, v1.16b, #4
        ushr    v6.16b, v2.16b, #4
        ushr    v7.16b, v3.16b, #4
        and     v0.16b, v0.16b, v31.16b
        and     v1.16b, v1.16b, v31.16b
        and     v2.16b, v2.16b, v31.16b
        and     v3.16b, v3.16b, v31.16b
        .endm

        // one input, one half: a (32 bytes) in \lo, \hi; the eight products go
        // to the accumulators \s0..\s7 (names may repeat)
        .macro  n4dot lo, hi, s0, s1, s2, s3, s4, s5, s6, s7
        sdot    \s0\().4s, v0.16b, \lo\().4b[0]
        sdot    \s1\().4s, v4.16b, \hi\().4b[0]
        sdot    \s2\().4s, v1.16b, \lo\().4b[1]
        sdot    \s3\().4s, v5.16b, \hi\().4b[1]
        sdot    \s4\().4s, v2.16b, \lo\().4b[2]
        sdot    \s5\().4s, v6.16b, \hi\().4b[2]
        sdot    \s6\().4s, v3.16b, \lo\().4b[3]
        sdot    \s7\().4s, v7.16b, \hi\().4b[3]
        .endm

        .macro  zeroacc
        movi    v8.4s, #0
        movi    v9.4s, #0
        movi    v10.4s, #0
        movi    v11.4s, #0
        movi    v12.4s, #0
        movi    v13.4s, #0
        movi    v14.4s, #0
        movi    v15.4s, #0
        movi    v16.4s, #0
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v19.4s, #0
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        .endm

        .macro  savelow
        stp     d8, d9, [sp, #-64]!
        stp     d10, d11, [sp, #16]
        stp     d12, d13, [sp, #32]
        stp     d14, d15, [sp, #48]
        .endm
        .macro  restorelow
        ldp     d10, d11, [sp, #16]
        ldp     d12, d13, [sp, #32]
        ldp     d14, d15, [sp, #48]
        ldp     d8, d9, [sp], #64
        .endm

        // v\d += v\s
        .macro  into d, s
        add     v\d\().4s, v\d\().4s, v\s\().4s
        .endm

func k_n4_gemm
        savelow
        sxtw    x0, w0
        movi    v31.16b, #0x0f
        zeroacc
        cmp     w3, #2
        b.eq    20f
        cmp     w3, #3
        b.eq    30f
        b.hi    40f

        // 1 input: 8 accumulators v8..v15
        cbz     x0, 19f
        .p2align 5
10:     .irp    off, 0,32
        ldp     q24, q25, [x2, #\off]
        n4half
        n4dot   v24, v25, v8, v9, v10, v11, v12, v13, v14, v15
        .endr
        add     x2, x2, #64
        subs    x0, x0, #1
        b.ne    10b
19:     into    8, 9
        into    10, 11
        into    12, 13
        into    14, 15
        into    8, 10
        into    12, 14
        into    8, 12
        str     q8, [x4]
        b       99f

        // 2 inputs: 8 accumulators each, v8..v15 and v16..v23
20:     cbz     x0, 29f
        .p2align 5
21:     .irp    off, 0,32
        ldp     q24, q25, [x2, #\off]
        ldp     q26, q27, [x2, #64 + \off]
        n4half
        n4dot   v24, v25, v8, v9, v10, v11, v12, v13, v14, v15
        n4dot   v26, v27, v16, v17, v18, v19, v20, v21, v22, v23
        .endr
        add     x2, x2, #128
        subs    x0, x0, #1
        b.ne    21b
29:     into    8, 9
        into    10, 11
        into    12, 13
        into    14, 15
        into    8, 10
        into    12, 14
        into    8, 12
        into    16, 17
        into    18, 19
        into    20, 21
        into    22, 23
        into    16, 18
        into    20, 22
        into    16, 20
        stp     q8, q16, [x4]
        b       99f

        // 3 inputs: 4 accumulators each, v8..v11, v12..v15, v16..v19
30:     cbz     x0, 39f
        .p2align 5
31:     .irp    off, 0,32
        ldp     q24, q25, [x2, #\off]
        ldp     q26, q27, [x2, #64 + \off]
        ldp     q28, q29, [x2, #128 + \off]
        n4half
        n4dot   v24, v25, v8, v9, v10, v11, v8, v9, v10, v11
        n4dot   v26, v27, v12, v13, v14, v15, v12, v13, v14, v15
        n4dot   v28, v29, v16, v17, v18, v19, v16, v17, v18, v19
        .endr
        add     x2, x2, #192
        subs    x0, x0, #1
        b.ne    31b
39:     into    8, 9
        into    10, 11
        into    8, 10
        into    12, 13
        into    14, 15
        into    12, 14
        into    16, 17
        into    18, 19
        into    16, 18
        stp     q8, q12, [x4]
        str     q16, [x4, #32]
        b       99f

        // 4 inputs: 3 accumulators each, v8..v19
40:     cbz     x0, 49f
        .p2align 5
41:     .irp    off, 0,32
        ldp     q23, q24, [x2, #\off]
        ldp     q25, q26, [x2, #64 + \off]
        ldp     q27, q28, [x2, #128 + \off]
        ldp     q29, q30, [x2, #192 + \off]
        n4half
        n4dot   v23, v24, v8, v9, v10, v8, v9, v10, v8, v9
        n4dot   v25, v26, v11, v12, v13, v11, v12, v13, v11, v12
        n4dot   v27, v28, v14, v15, v16, v14, v15, v16, v14, v15
        n4dot   v29, v30, v17, v18, v19, v17, v18, v19, v17, v18
        .endr
        add     x2, x2, #256
        subs    x0, x0, #1
        b.ne    41b
49:     into    8, 9
        into    8, 10
        into    11, 12
        into    11, 13
        into    14, 15
        into    14, 16
        into    17, 18
        into    17, 19
        stp     q8, q11, [x4]
        stp     q14, q17, [x4, #32]
99:     restorelow
        ret
endfunc k_n4_gemm

// k_n2_gemm(w0 nblk, x1 w, x2 a, w3 nin, x4 out, x5 prefetch)
// The 64 weight bytes stay in v0..v3. For field b (columns 16b..16b+15) they
// are cut into v4..v7: fields 0..2 by AND only, so they stand 1, 4 and 16 times
// too high (all at most 48, fine as signed); field 3 by USHR. Every field has
// its own accumulators; at the end those of fields 1, 2 are shifted back.

        .macro  n2cut b
        .if \b == 3
        ushr    v4.16b, v0.16b, #6
        ushr    v5.16b, v1.16b, #6
        ushr    v6.16b, v2.16b, #6
        ushr    v7.16b, v3.16b, #6
        .else
        .if \b == 0
        and     v4.16b, v0.16b, v28.16b
        and     v5.16b, v1.16b, v28.16b
        and     v6.16b, v2.16b, v28.16b
        and     v7.16b, v3.16b, v28.16b
        .elseif \b == 1
        and     v4.16b, v0.16b, v29.16b
        and     v5.16b, v1.16b, v29.16b
        and     v6.16b, v2.16b, v29.16b
        and     v7.16b, v3.16b, v29.16b
        .else
        and     v4.16b, v0.16b, v30.16b
        and     v5.16b, v1.16b, v30.16b
        and     v6.16b, v2.16b, v30.16b
        and     v7.16b, v3.16b, v30.16b
        .endif
        .endif
        .endm

        // the field times its 16 columns of one input, into two accumulators
        .macro  n2dot a, s0, s1
        sdot    \s0\().4s, v4.16b, \a\().4b[0]
        sdot    \s1\().4s, v5.16b, \a\().4b[1]
        sdot    \s0\().4s, v6.16b, \a\().4b[2]
        sdot    \s1\().4s, v7.16b, \a\().4b[3]
        .endm

        .macro  n2load
        ldp     q0, q1, [x1], #32
        ldp     q2, q3, [x1], #32
        prfm    pldl1strm, [x1, x5]
        .endm

        // v\d = v\s0 + v\s1/4 + v\s2/16 + v\s3, exact
        .macro  fields d, s0, s1, s2, s3
        ssra    v\s0\().4s, v\s1\().4s, #2
        ssra    v\s0\().4s, v\s2\().4s, #4
        add     v\d\().4s, v\s0\().4s, v\s3\().4s
        .endm

func k_n2_gemm
        savelow
        sxtw    x0, w0
        movi    v28.16b, #0x03
        movi    v29.16b, #0x0c
        movi    v30.16b, #0x30
        zeroacc
        cmp     w3, #2
        b.eq    20f
        cmp     w3, #3
        b.eq    30f
        b.hi    40f

        // 1 input: per field 2 accumulators, v8..v15
        cbz     x0, 19f
        .p2align 5
10:     ldp     q24, q25, [x2]
        ldp     q26, q27, [x2, #32]
        n2load
        n2cut   0
        n2dot   v24, v8, v9
        n2cut   1
        n2dot   v25, v10, v11
        n2cut   2
        n2dot   v26, v12, v13
        n2cut   3
        n2dot   v27, v14, v15
        add     x2, x2, #64
        subs    x0, x0, #1
        b.ne    10b
19:     into    8, 9
        into    10, 11
        into    12, 13
        into    14, 15
        fields  8, 8, 10, 12, 14
        str     q8, [x4]
        b       99f

        // 2 inputs: per field and input 2 accumulators, v8..v15 and v16..v23
20:     cbz     x0, 29f
        .p2align 5
21:     ldp     q24, q25, [x2]                  // input 0, fields 0, 1
        ldp     q26, q27, [x2, #64]             // input 1
        n2load
        n2cut   0
        n2dot   v24, v8, v9
        n2dot   v26, v16, v17
        n2cut   1
        n2dot   v25, v10, v11
        n2dot   v27, v18, v19
        ldp     q24, q25, [x2, #32]             // fields 2, 3
        ldp     q26, q27, [x2, #96]
        n2cut   2
        n2dot   v24, v12, v13
        n2dot   v26, v20, v21
        n2cut   3
        n2dot   v25, v14, v15
        n2dot   v27, v22, v23
        add     x2, x2, #128
        subs    x0, x0, #1
        b.ne    21b
29:     into    8, 9
        into    10, 11
        into    12, 13
        into    14, 15
        into    16, 17
        into    18, 19
        into    20, 21
        into    22, 23
        fields  8, 8, 10, 12, 14
        fields  16, 16, 18, 20, 22
        stp     q8, q16, [x4]
        b       99f

        // 3 inputs: one accumulator per field and input, v8..v19
30:     cbz     x0, 39f
        .p2align 5
31:     ldp     q20, q21, [x2]                  // fields 0, 1 of inputs 0..2
        ldp     q22, q23, [x2, #64]
        ldp     q24, q25, [x2, #128]
        n2load
        n2cut   0
        n2dot   v20, v8, v8
        n2dot   v22, v12, v12
        n2dot   v24, v16, v16
        n2cut   1
        n2dot   v21, v9, v9
        n2dot   v23, v13, v13
        n2dot   v25, v17, v17
        ldp     q20, q21, [x2, #32]             // fields 2, 3
        ldp     q22, q23, [x2, #96]
        ldp     q24, q25, [x2, #160]
        n2cut   2
        n2dot   v20, v10, v10
        n2dot   v22, v14, v14
        n2dot   v24, v18, v18
        n2cut   3
        n2dot   v21, v11, v11
        n2dot   v23, v15, v15
        n2dot   v25, v19, v19
        add     x2, x2, #192
        subs    x0, x0, #1
        b.ne    31b
39:     fields  8, 8, 9, 10, 11
        fields  12, 12, 13, 14, 15
        fields  16, 16, 17, 18, 19
        stp     q8, q12, [x4]
        str     q16, [x4, #32]
        b       99f

        // 4 inputs: one accumulator per field and input, v8..v23
40:     cbz     x0, 49f
        .p2align 5
41:     n2load
        .irp    b, 0,1,2,3
        ldr     q24, [x2, #16 * \b]
        ldr     q25, [x2, #64 + 16 * \b]
        ldr     q26, [x2, #128 + 16 * \b]
        ldr     q27, [x2, #192 + 16 * \b]
        n2cut   \b
        .if \b == 0
        n2dot   v24, v8, v8
        n2dot   v25, v12, v12
        n2dot   v26, v16, v16
        n2dot   v27, v20, v20
        .elseif \b == 1
        n2dot   v24, v9, v9
        n2dot   v25, v13, v13
        n2dot   v26, v17, v17
        n2dot   v27, v21, v21
        .elseif \b == 2
        n2dot   v24, v10, v10
        n2dot   v25, v14, v14
        n2dot   v26, v18, v18
        n2dot   v27, v22, v22
        .else
        n2dot   v24, v11, v11
        n2dot   v25, v15, v15
        n2dot   v26, v19, v19
        n2dot   v27, v23, v23
        .endif
        .endr
        add     x2, x2, #256
        subs    x0, x0, #1
        b.ne    41b
49:     fields  8, 8, 9, 10, 11
        fields  12, 12, 13, 14, 15
        fields  16, 16, 17, 18, 19
        fields  20, 20, 21, 22, 23
        stp     q8, q12, [x4]
        stp     q16, q20, [x4, #32]
99:     restorelow
        ret
endfunc k_n2_gemm

// k_fixed_out(x0 acc, w1 off, x2 f, s0 so, x3 y, w4 n)
// k_fixed_round(x0 y, w1 n, s0 so)
// Rounding and clamping go through whole numbers, as in C: -0 becomes +0 and a
// NaN 0. v28 = -128, v29 = 127 (int32), v30 = so.

        .macro  toint8 v
        fcvtns  \v\().4s, \v\().4s
        smax    \v\().4s, \v\().4s, v28.4s
        smin    \v\().4s, \v\().4s, v29.4s
        scvtf   \v\().4s, \v\().4s
        fmul    \v\().4s, \v\().4s, v30.4s
        .endm
        .macro  limits
        dup     v30.4s, v0.s[0]
        mvni    v28.4s, #127                    // -128
        movi    v29.4s, #127
        .endm

func k_fixed_out
        sxtw    x4, w4
        limits
        dup     v31.4s, w1                      // off
        lsr     x9, x4, #3
        cbz     x9, 2f
1:      ldp     q0, q1, [x0], #32
        ldp     q2, q3, [x2], #32
        sub     v0.4s, v0.4s, v31.4s
        sub     v1.4s, v1.4s, v31.4s
        scvtf   v0.4s, v0.4s
        scvtf   v1.4s, v1.4s
        fmul    v0.4s, v0.4s, v2.4s
        fmul    v1.4s, v1.4s, v3.4s
        toint8  v0
        toint8  v1
        stp     q0, q1, [x3], #32
        subs    x9, x9, #1
        b.ne    1b
2:      ands    x9, x4, #7
        b.eq    4f
3:      ldr     s0, [x0], #4
        ldr     s2, [x2], #4
        sub     v0.4s, v0.4s, v31.4s
        scvtf   v0.4s, v0.4s
        fmul    v0.4s, v0.4s, v2.4s
        toint8  v0
        str     s0, [x3], #4
        subs    x9, x9, #1
        b.ne    3b
4:      ret
endfunc k_fixed_out

func k_fixed_round
        sxtw    x1, w1
        limits
        lsr     x9, x1, #3
        cbz     x9, 2f
1:      ldp     q0, q1, [x0]
        fdiv    v0.4s, v0.4s, v30.4s
        fdiv    v1.4s, v1.4s, v30.4s
        toint8  v0
        toint8  v1
        stp     q0, q1, [x0], #32
        subs    x9, x9, #1
        b.ne    1b
2:      ands    x9, x1, #7
        b.eq    4f
3:      ldr     s0, [x0]
        fdiv    v0.4s, v0.4s, v30.4s           // (upper lanes are 0, so > 0)
        toint8  v0
        str     s0, [x0], #4
        subs    x9, x9, #1
        b.ne    3b
4:      ret
endfunc k_fixed_round

// k_n2_rows(w0 nrows, x1 stride, x2 w, x3 a, w4 cols, x5 out)
// Four rows at a time, then single rows. a of one piece: v0..v3 (fields 0..3).
// Fields are cut as in k_n2_gemm (masks v5..v7), each with its own sums:
// row r, field b in v(16 + 4r + b).

        .macro  rowdot b, s0, s1, s2, s3
        .if \b == 3
        ushr    v12.16b, v8.16b, #6
        ushr    v13.16b, v9.16b, #6
        ushr    v14.16b, v10.16b, #6
        ushr    v15.16b, v11.16b, #6
        .else
        .if \b == 0
        and     v12.16b, v8.16b, v5.16b
        and     v13.16b, v9.16b, v5.16b
        and     v14.16b, v10.16b, v5.16b
        and     v15.16b, v11.16b, v5.16b
        .elseif \b == 1
        and     v12.16b, v8.16b, v6.16b
        and     v13.16b, v9.16b, v6.16b
        and     v14.16b, v10.16b, v6.16b
        and     v15.16b, v11.16b, v6.16b
        .else
        and     v12.16b, v8.16b, v7.16b
        and     v13.16b, v9.16b, v7.16b
        and     v14.16b, v10.16b, v7.16b
        and     v15.16b, v11.16b, v7.16b
        .endif
        .endif
        sdot    \s0\().4s, v12.16b, v\b\().16b
        sdot    \s1\().4s, v13.16b, v\b\().16b
        sdot    \s2\().4s, v14.16b, v\b\().16b
        sdot    \s3\().4s, v15.16b, v\b\().16b
        .endm

func k_n2_rows
        savelow
        sxtw    x0, w0
        sxtw    x4, w4
        lsr     x4, x4, #6                      // pieces
        movi    v5.16b, #0x03
        movi    v6.16b, #0x0c
        movi    v7.16b, #0x30
        cmp     x0, #4
        b.lt    5f
1:      mov     x10, x2                         // the four rows
        add     x11, x10, x1
        add     x12, x11, x1
        add     x13, x12, x1
        add     x2, x13, x1
        mov     x14, x3
        mov     x15, x2                         // the next four, for prefetch
        .irp    r, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        movi    v\r\().4s, #0
        .endr
        mov     x9, x4
        cbz     x9, 3f
        .p2align 5
2:      ldp     q0, q1, [x14], #32
        ldp     q2, q3, [x14], #32
        ldr     q8, [x10], #16
        ldr     q9, [x11], #16
        ldr     q10, [x12], #16
        ldr     q11, [x13], #16
        prfm    pldl1strm, [x15]
        add     x15, x15, #64
        rowdot  0, v16, v20, v24, v28
        rowdot  1, v17, v21, v25, v29
        rowdot  2, v18, v22, v26, v30
        rowdot  3, v19, v23, v27, v31
        subs    x9, x9, #1
        b.ne    2b
3:      fields  16, 16, 17, 18, 19
        fields  20, 20, 21, 22, 23
        fields  24, 24, 25, 26, 27
        fields  28, 28, 29, 30, 31
        addp    v16.4s, v16.4s, v20.4s
        addp    v24.4s, v24.4s, v28.4s
        addp    v16.4s, v16.4s, v24.4s
        str     q16, [x5], #16
        sub     x0, x0, #4
        cmp     x0, #4
        b.ge    1b
5:      cmp     x0, #0
        b.le    9f
6:      mov     x10, x2
        add     x2, x2, x1
        mov     x14, x3
        movi    v16.4s, #0
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v19.4s, #0
        mov     x9, x4
        cbz     x9, 8f
7:      ldp     q0, q1, [x14], #32
        ldp     q2, q3, [x14], #32
        ldr     q8, [x10], #16
        and     v12.16b, v8.16b, v5.16b
        and     v13.16b, v8.16b, v6.16b
        and     v14.16b, v8.16b, v7.16b
        ushr    v15.16b, v8.16b, #6
        sdot    v16.4s, v12.16b, v0.16b
        sdot    v17.4s, v13.16b, v1.16b
        sdot    v18.4s, v14.16b, v2.16b
        sdot    v19.4s, v15.16b, v3.16b
        subs    x9, x9, #1
        b.ne    7b
8:      fields  16, 16, 17, 18, 19
        addv    s16, v16.4s
        str     s16, [x5], #4
        subs    x0, x0, #1
        b.ne    6b
9:      restorelow
        ret
endfunc k_n2_rows

// ---- the model with experts --------------------------------------------------
// All of these give the same bits as kernels_ref.c, floats too: the same steps
// in the same order, fused where the C code says fmaf.

// k_q8_gemm(w0 nblk, x1 w, x2 sw, x3 a, x4 sa, w5 nin, x6 out, x7 prefetch)
// Register g of a block (16 bytes) is columns 4g..4g+3 of the four rows, ready
// for SDOT by element: 8 per input and block, no unpacking. A block is two
// cache lines, both asked for ahead.

        .macro  q8load
        ldp     q0, q1, [x1], #32
        ldp     q2, q3, [x1], #32
        ldp     q4, q5, [x1], #32
        ldp     q6, q7, [x1], #32
        prfm    pldl1strm, [x1, x7]
        prfm    pldl1strm, [x1, x8]
        .endm

        // one input into four accumulators (nin 1, 2)
        .macro  q8dot4 a, b, c, d
        ldp     q16, q17, [x3], #32
        movi    \a\().2d, #0
        movi    \b\().2d, #0
        movi    \c\().2d, #0
        movi    \d\().2d, #0
        sdot    \a\().4s, v0.16b, v16.4b[0]
        sdot    \b\().4s, v1.16b, v16.4b[1]
        sdot    \c\().4s, v2.16b, v16.4b[2]
        sdot    \d\().4s, v3.16b, v16.4b[3]
        sdot    \a\().4s, v4.16b, v17.4b[0]
        sdot    \b\().4s, v5.16b, v17.4b[1]
        sdot    \c\().4s, v6.16b, v17.4b[2]
        sdot    \d\().4s, v7.16b, v17.4b[3]
        add     \a\().4s, \a\().4s, \b\().4s
        add     \c\().4s, \c\().4s, \d\().4s
        add     \a\().4s, \a\().4s, \c\().4s
        .endm

        // into two (nin 3, 4: enough chains together)
        .macro  q8dot2 a, b
        ldp     q16, q17, [x3], #32
        movi    \a\().2d, #0
        movi    \b\().2d, #0
        sdot    \a\().4s, v0.16b, v16.4b[0]
        sdot    \b\().4s, v1.16b, v16.4b[1]
        sdot    \a\().4s, v2.16b, v16.4b[2]
        sdot    \b\().4s, v3.16b, v16.4b[3]
        sdot    \a\().4s, v4.16b, v17.4b[0]
        sdot    \b\().4s, v5.16b, v17.4b[1]
        sdot    \a\().4s, v6.16b, v17.4b[2]
        sdot    \b\().4s, v7.16b, v17.4b[3]
        add     \a\().4s, \a\().4s, \b\().4s
        .endm

        .macro  q8add out, acc, lane
        scvtf   \acc\().4s, \acc\().4s
        fmul    v28.4s, v27.4s, v26.s[\lane]
        fmla    \out\().4s, \acc\().4s, v28.4s
        .endm

func k_q8_gemm
        movi    v29.2d, #0
        movi    v30.2d, #0
        stp     d8, d9, [sp, #-16]!
        movi    v8.2d, #0
        movi    v9.2d, #0
        sxtw    x0, w0
        add     x8, x7, #64
        cmp     w5, #2
        b.eq    20f
        cmp     w5, #3
        b.eq    30f
        b.hi    40f

        cbz     x0, 19f
        .p2align 5
10:     q8load
        ldr     d27, [x2], #8
        ldr     s26, [x4], #4
        fcvtl   v27.4s, v27.4h
        q8dot4  v18, v19, v20, v21
        q8add   v29, v18, 0
        subs    x0, x0, #1
        b.ne    10b
19:     str     q29, [x6]
        b       99f

20:     cbz     x0, 29f
        .p2align 5
21:     q8load
        ldr     d27, [x2], #8
        ldr     d26, [x4], #8
        fcvtl   v27.4s, v27.4h
        q8dot4  v18, v19, v20, v21
        q8dot4  v22, v23, v24, v25
        q8add   v29, v18, 0
        q8add   v30, v22, 1
        subs    x0, x0, #1
        b.ne    21b
29:     stp     q29, q30, [x6]
        b       99f

30:     cbz     x0, 39f
        .p2align 5
31:     q8load
        ldr     d27, [x2], #8
        ldr     d26, [x4], #8
        ld1     {v26.s}[2], [x4], #4
        fcvtl   v27.4s, v27.4h
        q8dot2  v18, v19
        q8dot2  v20, v21
        q8dot2  v22, v23
        q8add   v29, v18, 0
        q8add   v30, v20, 1
        q8add   v8, v22, 2
        subs    x0, x0, #1
        b.ne    31b
39:     stp     q29, q30, [x6]
        str     q8, [x6, #32]
        b       99f

40:     cbz     x0, 49f
        .p2align 5
41:     q8load
        ldr     d27, [x2], #8
        ldr     q26, [x4], #16
        fcvtl   v27.4s, v27.4h
        q8dot2  v18, v19
        q8dot2  v20, v21
        q8dot2  v22, v23
        q8dot2  v24, v25
        q8add   v29, v18, 0
        q8add   v30, v20, 1
        q8add   v8, v22, 2
        q8add   v9, v24, 3
        subs    x0, x0, #1
        b.ne    41b
49:     stp     q29, q30, [x6]
        stp     q8, q9, [x6, #32]
99:     ldp     d8, d9, [sp], #16
        ret
endfunc k_q8_gemm

// k_block_sums(x0 a, x1 sa, w2 nblk, w3 nin, x4 sum): nblk * nin pieces of 32
// bytes, four at a time.
        .macro  sum32 d
        ldp     q0, q1, [x0], #32
        saddlp  \d\().8h, v0.16b
        sadalp  \d\().8h, v1.16b
        saddlp  \d\().4s, \d\().8h
        .endm

func k_block_sums
        smull   x9, w2, w3
        lsr     x10, x9, #2
        cbz     x10, 2f
1:      sum32   v16
        sum32   v17
        sum32   v18
        sum32   v19
        addp    v16.4s, v16.4s, v17.4s
        addp    v18.4s, v18.4s, v19.4s
        addp    v16.4s, v16.4s, v18.4s
        scvtf   v16.4s, v16.4s
        ldr     q1, [x1], #16
        fmul    v16.4s, v16.4s, v1.4s
        str     q16, [x4], #16
        subs    x10, x10, #1
        b.ne    1b
2:      ands    x10, x9, #3
        b.eq    4f
3:      sum32   v16
        addv    s16, v16.4s
        scvtf   s16, s16
        ldr     s1, [x1], #4
        fmul    s16, s16, s1
        str     s16, [x4], #4
        subs    x10, x10, #1
        b.ne    3b
4:      ret
endfunc k_block_sums

// k_offsets_add(w0 nblk, x1 off, x2 sum, w3 nin, x4 out)
func k_offsets_add
        sxtw    x0, w0
        cbz     x0, 9f
        cmp     w3, #2
        b.eq    20f
        cmp     w3, #3
        b.eq    30f
        b.hi    40f

        ldr     q16, [x4]
10:     ldr     d0, [x1], #8
        ldr     s1, [x2], #4
        fcvtl   v0.4s, v0.4h
        fmla    v16.4s, v0.4s, v1.s[0]
        subs    x0, x0, #1
        b.ne    10b
        str     q16, [x4]
        ret

20:     ldp     q16, q17, [x4]
21:     ldr     d0, [x1], #8
        ldr     d1, [x2], #8
        fcvtl   v0.4s, v0.4h
        fmla    v16.4s, v0.4s, v1.s[0]
        fmla    v17.4s, v0.4s, v1.s[1]
        subs    x0, x0, #1
        b.ne    21b
        stp     q16, q17, [x4]
        ret

30:     ldp     q16, q17, [x4]
        ldr     q18, [x4, #32]
31:     ldr     d0, [x1], #8
        ldr     d1, [x2], #8
        ld1     {v1.s}[2], [x2], #4
        fcvtl   v0.4s, v0.4h
        fmla    v16.4s, v0.4s, v1.s[0]
        fmla    v17.4s, v0.4s, v1.s[1]
        fmla    v18.4s, v0.4s, v1.s[2]
        subs    x0, x0, #1
        b.ne    31b
        stp     q16, q17, [x4]
        str     q18, [x4, #32]
        ret

40:     ldp     q16, q17, [x4]
        ldp     q18, q19, [x4, #32]
41:     ldr     d0, [x1], #8
        ldr     q1, [x2], #16
        fcvtl   v0.4s, v0.4h
        fmla    v16.4s, v0.4s, v1.s[0]
        fmla    v17.4s, v0.4s, v1.s[1]
        fmla    v18.4s, v0.4s, v1.s[2]
        fmla    v19.4s, v0.4s, v1.s[3]
        subs    x0, x0, #1
        b.ne    41b
        stp     q16, q17, [x4]
        stp     q18, q19, [x4, #32]
9:      ret
endfunc k_offsets_add

// The 8 lanes of a dot product (lanes 0-3 in \a, 4-7 in \b) added up in the
// order of kernels.h, into the scalar \s. \a and \t are lost.
        .macro  lanes s, a, b, t
        fadd    \a\().4s, \a\().4s, \b\().4s
        ext     \t\().16b, \a\().16b, \a\().16b, #8
        fadd    \a\().2s, \a\().2s, \t\().2s
        faddp   \s, \a\().2s
        .endm

// k_f32_rows(w0 nrows, w1 cols, x2 w, x3 x, x4 y)
// Four rows at a time: x is loaded once for them, and 8 chains of FMLA run
// side by side.
func k_f32_rows
        sxtw    x0, w0
        sxtw    x1, w1
        lsl     x5, x1, #2                      // bytes of a row
        lsr     x6, x1, #3                      // pieces of 8 columns
        lsr     x7, x0, #2
        cbz     x7, 5f
1:      mov     x9, x2
        add     x10, x9, x5
        add     x11, x10, x5
        add     x12, x11, x5
        mov     x13, x3
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
        movi    v24.2d, #0
        movi    v25.2d, #0
        mov     x14, x6
        cbz     x14, 3f
        .p2align 4
2:      ldp     q0, q1, [x13], #32
        ldp     q2, q3, [x9], #32
        ldp     q4, q5, [x10], #32
        ldp     q6, q7, [x11], #32
        ldp     q16, q17, [x12], #32
        fmla    v18.4s, v2.4s, v0.4s
        fmla    v19.4s, v3.4s, v1.4s
        fmla    v20.4s, v4.4s, v0.4s
        fmla    v21.4s, v5.4s, v1.4s
        fmla    v22.4s, v6.4s, v0.4s
        fmla    v23.4s, v7.4s, v1.4s
        fmla    v24.4s, v16.4s, v0.4s
        fmla    v25.4s, v17.4s, v1.4s
        subs    x14, x14, #1
        b.ne    2b
3:      lanes   s18, v18, v19, v0
        lanes   s20, v20, v21, v0
        lanes   s22, v22, v23, v0
        lanes   s24, v24, v25, v0
        stp     s18, s20, [x4], #8
        stp     s22, s24, [x4], #8
        add     x2, x2, x5, lsl #2
        subs    x7, x7, #1
        b.ne    1b
5:      ands    x7, x0, #3
        b.eq    9f
6:      mov     x13, x3
        movi    v18.2d, #0
        movi    v19.2d, #0
        mov     x14, x6
        cbz     x14, 8f
7:      ldp     q0, q1, [x13], #32
        ldp     q2, q3, [x2], #32
        fmla    v18.4s, v2.4s, v0.4s
        fmla    v19.4s, v3.4s, v1.4s
        subs    x14, x14, #1
        b.ne    7b
8:      lanes   s18, v18, v19, v0
        str     s18, [x4], #4
        subs    x7, x7, #1
        b.ne    6b
9:      ret
endfunc k_f32_rows

// k_kda_step(x0 m, x1 keep, x2 k, x3 v, x4 q, x5 out, s0 beta, s1 scale)
// Four rows (2 KB) at a time, so that the state is streamed from RAM once: the
// first pass reads them (dot with k), the second one, from L1, makes the new
// state, stores it and takes the dot with q. The kept state is not stored in
// between: multiplying again costs less than a store and a load.
// v0/v1 q, v2/v3 keep, v4/v5 k, the rows in v6/v7 and v24..v29, two sums per
// row in v16..v23, v8 = {beta, scale}, v9 = d of the four rows.

        .macro  kdarows
        mov     x9, x0
        add     x10, x0, #512
        add     x11, x0, #1024
        add     x12, x0, #1536
        mov     x13, x1
        mov     x14, x2
        movi    v16.2d, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.2d, #0
        movi    v20.2d, #0
        movi    v21.2d, #0
        movi    v22.2d, #0
        movi    v23.2d, #0
        mov     x15, #16                        // 16 x 8 columns
        .endm

        .macro  kdadot a, b, s0, s1
        fmul    \a\().4s, \a\().4s, v2.4s
        fmul    \b\().4s, \b\().4s, v3.4s
        fmla    \s0\().4s, \a\().4s, v4.4s
        fmla    \s1\().4s, \b\().4s, v5.4s
        .endm
        // the four dot products into v16.4s
        .macro  kdasums
        fadd    v16.4s, v16.4s, v17.4s
        fadd    v18.4s, v18.4s, v19.4s
        fadd    v20.4s, v20.4s, v21.4s
        fadd    v22.4s, v22.4s, v23.4s
        ext     v17.16b, v16.16b, v16.16b, #8
        ext     v19.16b, v18.16b, v18.16b, #8
        ext     v21.16b, v20.16b, v20.16b, #8
        ext     v23.16b, v22.16b, v22.16b, #8
        fadd    v16.4s, v16.4s, v17.4s
        fadd    v18.4s, v18.4s, v19.4s
        fadd    v20.4s, v20.4s, v21.4s
        fadd    v22.4s, v22.4s, v23.4s
        zip1    v16.2d, v16.2d, v18.2d
        zip1    v20.2d, v20.2d, v22.2d
        faddp   v16.4s, v16.4s, v20.4s
        .endm

func k_kda_step
        stp     d8, d9, [sp, #-16]!
        mov     v8.16b, v0.16b
        mov     v8.s[1], v1.s[0]
        mov     x16, #32                        // 32 x 4 rows
1:      kdarows
        .p2align 4
2:      ldp     q2, q3, [x13], #32
        ldp     q4, q5, [x14], #32
        prfm    pldl1keep, [x9, #2048]
        prfm    pldl1keep, [x10, #2048]
        prfm    pldl1keep, [x11, #2048]
        prfm    pldl1keep, [x12, #2048]
        ldp     q6, q7, [x9], #32
        ldp     q24, q25, [x10], #32
        ldp     q26, q27, [x11], #32
        ldp     q28, q29, [x12], #32
        kdadot  v6, v7, v16, v17
        kdadot  v24, v25, v18, v19
        kdadot  v26, v27, v20, v21
        kdadot  v28, v29, v22, v23
        subs    x15, x15, #1
        b.ne    2b
        kdasums
        ldr     q9, [x3], #16
        fsub    v9.4s, v9.4s, v16.4s
        fmul    v9.4s, v9.4s, v8.s[0]
        kdarows
        mov     x17, x4
        .p2align 4
3:      ldp     q2, q3, [x13], #32
        ldp     q4, q5, [x14], #32
        ldp     q0, q1, [x17], #32
        ldp     q6, q7, [x9]
        ldp     q24, q25, [x10]
        ldp     q26, q27, [x11]
        ldp     q28, q29, [x12]
        fmul    v6.4s, v6.4s, v2.4s
        fmul    v7.4s, v7.4s, v3.4s
        fmul    v24.4s, v24.4s, v2.4s
        fmul    v25.4s, v25.4s, v3.4s
        fmul    v26.4s, v26.4s, v2.4s
        fmul    v27.4s, v27.4s, v3.4s
        fmul    v28.4s, v28.4s, v2.4s
        fmul    v29.4s, v29.4s, v3.4s
        fmla    v6.4s, v4.4s, v9.s[0]
        fmla    v7.4s, v5.4s, v9.s[0]
        fmla    v24.4s, v4.4s, v9.s[1]
        fmla    v25.4s, v5.4s, v9.s[1]
        fmla    v26.4s, v4.4s, v9.s[2]
        fmla    v27.4s, v5.4s, v9.s[2]
        fmla    v28.4s, v4.4s, v9.s[3]
        fmla    v29.4s, v5.4s, v9.s[3]
        fmla    v16.4s, v6.4s, v0.4s
        fmla    v17.4s, v7.4s, v1.4s
        fmla    v18.4s, v24.4s, v0.4s
        fmla    v19.4s, v25.4s, v1.4s
        fmla    v20.4s, v26.4s, v0.4s
        fmla    v21.4s, v27.4s, v1.4s
        fmla    v22.4s, v28.4s, v0.4s
        fmla    v23.4s, v29.4s, v1.4s
        stp     q6, q7, [x9], #32
        stp     q24, q25, [x10], #32
        stp     q26, q27, [x11], #32
        stp     q28, q29, [x12], #32
        subs    x15, x15, #1
        b.ne    3b
        kdasums
        fmul    v16.4s, v16.4s, v8.s[1]
        str     q16, [x5], #16
        add     x0, x0, #2048
        subs    x16, x16, #1
        b.ne    1b
        ldp     d8, d9, [sp], #16
        ret
endfunc k_kda_step

// ---- our exp ----------------------------------------------------------------
// The steps of exp1() in kernels_ref.c. Constants: v22 88, v23 -87, v24 log2 e,
// v25/v26 ln 2 high/low, v27..v30 the polynomial (5th to 2nd power), v31 1.
        .macro  e1consts
        const   v22, 0x42b00000                 // 88
        const   v23, 0xc2ae0000                 // -87
        const   v24, 0x3fb8aa3b                 // log2 e
        const   v25, 0x3f317200                 // ln 2, high part
        const   v26, 0x35bfbe8e                 // ln 2, low part
        const   v27, 0x3c08310f
        const   v28, 0x3d2b956d
        const   v29, 0x3e2aabd8
        const   v30, 0x3efffefd
        fmov    v31.4s, #1.0
        .endm
        // out = e^x. x, v20 and v21 are lost.
        .macro  e1 out, x
        fmin    \x\().4s, \x\().4s, v22.4s
        fmax    \x\().4s, \x\().4s, v23.4s
        fmul    v20.4s, \x\().4s, v24.4s
        fcvtns  v20.4s, v20.4s
        scvtf   v21.4s, v20.4s
        fmls    \x\().4s, v21.4s, v25.4s
        fmls    \x\().4s, v21.4s, v26.4s        // x is now r
        mov     \out\().16b, v28.16b
        fmla    \out\().4s, v27.4s, \x\().4s
        mov     v21.16b, v29.16b
        fmla    v21.4s, \out\().4s, \x\().4s
        mov     \out\().16b, v30.16b
        fmla    \out\().4s, v21.4s, \x\().4s
        mov     v21.16b, v31.16b
        fmla    v21.4s, \out\().4s, \x\().4s
        mov     \out\().16b, v31.16b
        fmla    \out\().4s, v21.4s, \x\().4s
        shl     v20.4s, v20.4s, #23
        add     \out\().4s, \out\().4s, v20.4s
        .endm

// k_exp_mul(x0 y, x1 x, s0 mul, w2 n)
        .macro  expmul v, e
        fmul    \v\().4s, \v\().4s, v19.4s
        e1      \e, \v
        .endm
func k_exp_mul
        sxtw    x2, w2
        dup     v19.4s, v0.s[0]
        e1consts
        lsr     x9, x2, #4
        cbz     x9, 2f
1:      ldp     q0, q1, [x1], #32
        ldp     q2, q3, [x1], #32
        expmul  v0, v4
        expmul  v1, v5
        expmul  v2, v6
        expmul  v3, v7
        stp     q4, q5, [x0], #32
        stp     q6, q7, [x0], #32
        subs    x9, x9, #1
        b.ne    1b
2:      ands    x9, x2, #15
        b.eq    4f
3:      ldr     s0, [x1], #4                    // one value in lane 0
        expmul  v0, v4
        str     s4, [x0], #4
        subs    x9, x9, #1
        b.ne    3b
4:      ret
endfunc k_exp_mul

// k_silu_mul(x0 y, x1 gate, x2 up, w3 n): gate / (1 + e^-gate) * up
        .macro  silu g, neg, e, up
        fneg    \neg\().4s, \g\().4s
        e1      \e, \neg
        fadd    \e\().4s, \e\().4s, v31.4s
        fdiv    \g\().4s, \g\().4s, \e\().4s
        fmul    \g\().4s, \g\().4s, \up\().4s
        .endm
func k_silu_mul
        sxtw    x3, w3
        e1consts
        lsr     x9, x3, #4
        cbz     x9, 2f
        .p2align 4
1:      ldp     q0, q1, [x1], #32
        ldp     q2, q3, [x1], #32
        ldp     q16, q17, [x2], #32
        ldp     q18, q19, [x2], #32
        silu    v0, v4, v5, v16
        silu    v1, v6, v7, v17
        silu    v2, v4, v5, v18
        silu    v3, v6, v7, v19
        stp     q0, q1, [x0], #32
        stp     q2, q3, [x0], #32
        subs    x9, x9, #1
        b.ne    1b
2:      ands    x9, x3, #15
        b.eq    4f
3:      ldr     s0, [x1], #4
        ldr     s16, [x2], #4
        silu    v0, v4, v5, v16
        str     s0, [x0], #4
        subs    x9, x9, #1
        b.ne    3b
4:      ret
endfunc k_silu_mul

// k_sigmoid(x0 y, x1 x, w2 n)
        .macro  sigm v, e
        fneg    \v\().4s, \v\().4s
        e1      \e, \v
        fadd    \e\().4s, \e\().4s, v31.4s
        fdiv    \e\().4s, v31.4s, \e\().4s
        .endm
func k_sigmoid
        sxtw    x2, w2
        e1consts
        lsr     x9, x2, #4
        cbz     x9, 2f
        .p2align 4
1:      ldp     q0, q1, [x1], #32
        ldp     q2, q3, [x1], #32
        sigm    v0, v4
        sigm    v1, v5
        sigm    v2, v6
        sigm    v3, v7
        stp     q4, q5, [x0], #32
        stp     q6, q7, [x0], #32
        subs    x9, x9, #1
        b.ne    1b
2:      ands    x9, x2, #15
        b.eq    4f
3:      ldr     s0, [x1], #4
        sigm    v0, v4
        str     s4, [x0], #4
        subs    x9, x9, #1
        b.ne    3b
4:      ret
endfunc k_sigmoid

// k_conv_silu(x0 y, x1 a, x2 b, x3 c, x4 d, x5 w, w6 n): LD4 takes the four
// weights of each channel apart.
func k_conv_silu
        sxtw    x6, w6
        e1consts
        lsr     x6, x6, #2
        cbz     x6, 2f
        .p2align 4
1:      ld4     {v0.4s, v1.4s, v2.4s, v3.4s}, [x5], #64
        ldr     q4, [x1], #16
        ldr     q5, [x2], #16
        ldr     q6, [x3], #16
        ldr     q7, [x4], #16
        fmul    v16.4s, v4.4s, v0.4s
        fmla    v16.4s, v5.4s, v1.4s
        fmla    v16.4s, v6.4s, v2.4s
        fmla    v16.4s, v7.4s, v3.4s
        fneg    v17.4s, v16.4s
        e1      v18, v17
        fadd    v18.4s, v18.4s, v31.4s
        fdiv    v16.4s, v16.4s, v18.4s
        str     q16, [x0], #16
        subs    x6, x6, #1
        b.ne    1b
2:      ret
endfunc k_conv_silu

// k_l2_norm(x0 y, x1 x, s0 eps, w2 d)
func k_l2_norm
        sxtw    x2, w2
        movi    v1.2d, #0
        movi    v2.2d, #0
        lsr     x9, x2, #3
        cbz     x9, 5f
        mov     x10, x1
1:      ldp     q3, q4, [x10], #32
        fmla    v1.4s, v3.4s, v3.4s
        fmla    v2.4s, v4.4s, v4.4s
        subs    x9, x9, #1
        b.ne    1b
        lanes   s1, v1, v2, v3
        fadd    s1, s1, s0
        fsqrt   s1, s1
        fmov    s3, #1.0
        fdiv    s1, s3, s1
        lsr     x9, x2, #3
2:      ldp     q3, q4, [x1], #32
        fmul    v3.4s, v3.4s, v1.s[0]
        fmul    v4.4s, v4.4s, v1.s[0]
        stp     q3, q4, [x0], #32
        subs    x9, x9, #1
        b.ne    2b
5:      ret
endfunc k_l2_norm

// k_rope_pairs(x0 x, x1 cos, x2 sin, w3 d): products rounded one by one, as the
// C code does.
func k_rope_pairs
        sxtw    x3, w3
        lsr     x3, x3, #1                      // pairs
        lsr     x9, x3, #2
        cbz     x9, 2f
1:      ld2     {v0.4s, v1.4s}, [x0]
        ldr     q2, [x1], #16
        ldr     q3, [x2], #16
        fmul    v4.4s, v0.4s, v2.4s
        fmul    v6.4s, v1.4s, v3.4s
        fmul    v5.4s, v0.4s, v3.4s
        fmul    v7.4s, v1.4s, v2.4s
        fsub    v4.4s, v4.4s, v6.4s
        fadd    v5.4s, v5.4s, v7.4s
        st2     {v4.4s, v5.4s}, [x0], #32
        subs    x9, x9, #1
        b.ne    1b
2:      ands    x9, x3, #3
        b.eq    4f
3:      ldp     s0, s1, [x0]
        ldr     s2, [x1], #4
        ldr     s3, [x2], #4
        fmul    s4, s0, s2
        fmul    s6, s1, s3
        fmul    s5, s0, s3
        fmul    s7, s1, s2
        fsub    s4, s4, s6
        fadd    s5, s5, s7
        stp     s4, s5, [x0], #8
        subs    x9, x9, #1
        b.ne    3b
4:      ret
endfunc k_rope_pairs

// k_fix_add(x0 acc, x1 x, s0 weight, w2 n): x * (weight * 2^32) is exact in
// double, so only FCVTNS rounds.
func k_fix_add
        sxtw    x2, w2
        fcvt    d0, s0
        movz    x9, #0x41f0, lsl #48            // 2^32
        fmov    d1, x9
        fmul    d0, d0, d1
        dup     v16.2d, v0.d[0]
        lsr     x9, x2, #3
        cbz     x9, 2f
1:      ldp     q0, q1, [x1], #32
        ldp     q6, q7, [x0]
        ldp     q17, q18, [x0, #32]
        fcvtl   v2.2d, v0.2s
        fcvtl2  v3.2d, v0.4s
        fcvtl   v4.2d, v1.2s
        fcvtl2  v5.2d, v1.4s
        fmul    v2.2d, v2.2d, v16.2d
        fmul    v3.2d, v3.2d, v16.2d
        fmul    v4.2d, v4.2d, v16.2d
        fmul    v5.2d, v5.2d, v16.2d
        fcvtns  v2.2d, v2.2d
        fcvtns  v3.2d, v3.2d
        fcvtns  v4.2d, v4.2d
        fcvtns  v5.2d, v5.2d
        add     v6.2d, v6.2d, v2.2d
        add     v7.2d, v7.2d, v3.2d
        add     v17.2d, v17.2d, v4.2d
        add     v18.2d, v18.2d, v5.2d
        stp     q6, q7, [x0]
        stp     q17, q18, [x0, #32]
        add     x0, x0, #64
        subs    x9, x9, #1
        b.ne    1b
2:      ands    x9, x2, #7
        b.eq    4f
3:      ldr     s2, [x1], #4
        ldr     x10, [x0]
        fcvt    d2, s2
        fmul    d2, d2, d16
        fcvtns  x11, d2
        add     x10, x10, x11
        str     x10, [x0], #8
        subs    x9, x9, #1
        b.ne    3b
4:      ret
endfunc k_fix_add

// k_fix_out(x0 y, x1 acc, x2 add, w3 n)
func k_fix_out
        sxtw    x3, w3
        lsr     x9, x3, #3
        cbz     x9, 2f
1:      ldp     q0, q1, [x1], #32
        ldp     q2, q3, [x1], #32
        ldp     q4, q5, [x2], #32
        ldp     q6, q7, [x0]
        scvtf   v0.2d, v0.2d, #32
        scvtf   v1.2d, v1.2d, #32
        scvtf   v2.2d, v2.2d, #32
        scvtf   v3.2d, v3.2d, #32
        fcvtn   v0.2s, v0.2d
        fcvtn2  v0.4s, v1.2d
        fcvtn   v2.2s, v2.2d
        fcvtn2  v2.4s, v3.2d
        fadd    v0.4s, v0.4s, v4.4s
        fadd    v2.4s, v2.4s, v5.4s
        fadd    v0.4s, v0.4s, v6.4s
        fadd    v2.4s, v2.4s, v7.4s
        stp     q0, q2, [x0], #32
        subs    x9, x9, #1
        b.ne    1b
2:      ands    x9, x3, #7
        b.eq    4f
3:      ldr     x10, [x1], #8
        ldr     s4, [x2], #4
        ldr     s6, [x0]
        scvtf   d0, x10, #32
        fcvt    s0, d0
        fadd    s0, s0, s4
        fadd    s0, s0, s6
        str     s0, [x0], #4
        subs    x9, x9, #1
        b.ne    3b
4:      ret
endfunc k_fix_out

// k_repack_q4(x0 out, x1 src, w2 rows, w3 nblk, w4 step)
// The 16 nibble bytes of the 4 rows of a block are a 4 x 4 matrix of 32-bit
// words; turned over, word g of the rows stands together (group g of q4x4).
// Nibble n - 8 -> two's complement by flipping the top bit of each.
func k_repack_q4
        lsr     w2, w2, #2
        cbz     w2, 9f
        cbz     w3, 9f
        sxtw    x3, w3
        sxtw    x4, w4
        mul     x5, x4, x3                      // bytes of a row in the source
        sub     x6, x4, #16                     // where the nibbles start
        movi    v31.16b, #0x88
1:      mov     x9, x1
        add     x10, x9, x5
        add     x11, x10, x5
        add     x12, x11, x5
        add     x14, x0, x3, lsl #6             // the scales of these 4 rows
        mov     x15, x3
        .p2align 4
2:      ldr     q0, [x9, x6]
        ldr     q1, [x10, x6]
        ldr     q2, [x11, x6]
        ldr     q3, [x12, x6]
        ld1     {v16.h}[0], [x9], x4
        ld1     {v16.h}[1], [x10], x4
        ld1     {v16.h}[2], [x11], x4
        ld1     {v16.h}[3], [x12], x4
        trn1    v4.4s, v0.4s, v1.4s
        trn2    v5.4s, v0.4s, v1.4s
        trn1    v6.4s, v2.4s, v3.4s
        trn2    v7.4s, v2.4s, v3.4s
        trn1    v0.2d, v4.2d, v6.2d
        trn1    v1.2d, v5.2d, v7.2d
        trn2    v2.2d, v4.2d, v6.2d
        trn2    v3.2d, v5.2d, v7.2d
        eor     v0.16b, v0.16b, v31.16b
        eor     v1.16b, v1.16b, v31.16b
        eor     v2.16b, v2.16b, v31.16b
        eor     v3.16b, v3.16b, v31.16b
        stp     q0, q1, [x0], #32
        stp     q2, q3, [x0], #32
        str     d16, [x14], #8
        subs    x15, x15, #1
        b.ne    2b
        mov     x0, x14
        add     x1, x1, x5, lsl #2
        subs    w2, w2, #1
        b.ne    1b
9:      ret
endfunc k_repack_q4

        .section .note.GNU-stack, "", %progbits
