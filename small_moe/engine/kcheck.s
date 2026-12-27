// Runs one kernel call from stdin and writes back the memory (for the tests).
// Job: 128-byte header {u32 kernel, u32 pointers, u64 x0..x7, f32 s0, f32 s1,
// u64 ninth argument (on the stack), zeros},
// then a memory image. If bit i of "pointers" is set, xi is an offset into the
// image. Output: the 4 bytes of s0 after the call, then the whole image.
// Exit: 0 ok, 1 bad job, 3 the kernel broke a preserved register.

        .equ    SYS_read, 63
        .equ    SYS_write, 64
        .equ    SYS_exit_group, 94
        .equ    MAXJOB, 1 << 22
        .equ    HEADER, 128

        .macro  addr reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
        .endm

        .text
        .global _start
_start:
        addr    x19, job
        mov     x20, #0                         // bytes read
1:      mov     x0, #0
        add     x1, x19, x20
        mov     x2, #MAXJOB
        sub     x2, x2, x20
        cbz     x2, bad
        mov     x8, #SYS_read
        svc     #0
        cmp     x0, #0
        b.lt    bad
        b.eq    2f
        add     x20, x20, x0
        b       1b
2:      subs    x20, x20, #HEADER               // image bytes
        b.lo    bad
        addr    x9, imagesize
        str     x20, [x9]
        ldr     w21, [x19]                      // kernel
        cmp     w21, #(kernels_end - kernels) / 8
        b.hs    bad
        addr    x9, kernels
        ldr     x16, [x9, x21, lsl #3]
        ldr     w22, [x19, #4]                  // pointer mask
        add     x23, x19, #HEADER               // image
        .irp    r, 0,1,2,3,4,5,6,7
        ldr     x\r, [x19, #8 + 8 * \r]
        tbz     w22, #\r, 3f
        add     x\r, x\r, x23
3:
        .endr
        ldp     s0, s1, [x19, #72]
        ldr     x9, [x19, #80]                  // a ninth argument, on the stack
        str     x9, [sp, #-16]!

        // sentinels in every preserved register
        movz    x15, #0x5a5a, lsl #16
        .irp    r, 19,20,21,22,23,24,25,26,27,28,29
        add     x\r, x15, #\r
        .endr
        .irp    r, 8,9,10,11,12,13,14,15
        add     x14, x15, #\r
        fmov    d\r, x14
        .endr
        mov     x14, sp
        addr    x17, saved_sp
        str     x14, [x17]
        blr     x16
        movz    x15, #0x5a5a, lsl #16
        .irp    r, 19,20,21,22,23,24,25,26,27,28,29
        add     x14, x15, #\r
        cmp     x14, x\r
        b.ne    broke
        .endr
        .irp    r, 8,9,10,11,12,13,14,15
        add     x14, x15, #\r
        fmov    x13, d\r
        cmp     x14, x13
        b.ne    broke
        .endr
        addr    x17, saved_sp
        ldr     x16, [x17]
        mov     x14, sp
        cmp     x14, x16
        b.ne    broke

        addr    x19, job
        ldr     w9, [x19]                       // k_best returns an int
        cmp     w9, #17
        b.ne    5f
        fmov    s0, w0
5:      str     s0, [x19, #HEADER - 4]          // directly before the image
        add     x1, x19, #HEADER - 4
        addr    x9, imagesize
        ldr     x20, [x9]
        add     x20, x20, #4
4:      mov     x0, #1
        mov     x2, x20
        mov     x8, #SYS_write
        svc     #0
        cmp     x0, #0
        b.le    bad
        add     x1, x1, x0
        subs    x20, x20, x0
        b.ne    4b
        mov     x0, #0
        b       quit
bad:    mov     x0, #1
        b       quit
broke:  mov     x0, #3
quit:   mov     x8, #SYS_exit_group
        svc     #0

        .section .rodata
        .p2align 3
kernels:
        .quad   q4_gemv, q3_gemv, q4_gemm4                       // 0..2
        .quad   k_quant_rows, k_quant_vec, k_q4_gemm, k_q8_rows  // 3..6
        .quad   k_rms, k_scale_mul, k_gelu_mul, k_attn_scores    // 7..10
        .quad   k_softmax, k_add_values, k_rope, k_add           // 11..14
        .quad   k_sketch, k_turn, k_best, k_add_heads           // 15..18
        .quad   k_quant_fixed, k_n4_gemm, k_n2_gemm            // 19..21
        .quad   k_fixed_out, k_fixed_round, k_n2_rows           // 22..24
        .quad   k_mix_heads, k_mix_round, k_top_of              // 25..27
        .quad   k_q8_gemm, k_block_sums, k_offsets_add          // 28..30
        .quad   k_f32_rows, k_kda_step, k_exp_mul               // 31..33
        .quad   k_silu_mul, k_sigmoid, k_conv_silu              // 34..36
        .quad   k_l2_norm, k_rope_pairs, k_fix_add              // 37..39
        .quad   k_fix_out, k_repack_q4                          // 40..41
kernels_end:

        .bss
        .p2align 6
job:    .skip   MAXJOB
imagesize: .skip 8
saved_sp: .skip 8
        .section .note.GNU-stack, "", %progbits
