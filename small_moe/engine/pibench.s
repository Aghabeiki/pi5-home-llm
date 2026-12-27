// Measures the Pi with the kernels. One JSON object per line on stdout.
// "pibench quick" uses tiny sizes (for an emulator).
// Every number is the best of 3 runs.

        .equ    SYS_write, 64
        .equ    SYS_exit_group, 94
        .equ    SYS_futex, 98
        .equ    SYS_sched_setaffinity, 122
        .equ    SYS_clone, 220
        .equ    SYS_mmap, 222
        .equ    FUTEX_WAIT, 128                 // process private
        .equ    FUTEX_WAKE, 129
        .equ    CLONE_THREAD_FLAGS, 0x50f00     // VM FS FILES SIGHAND THREAD SYSVSEM
        .equ    HWCAP_NEEDED, (1 << 20) | (1 << 10)     // ASIMDDP, ASIMDHP

        .equ    THREADS, 4
        .equ    STACK, 1 << 16
        .equ    FULL_MB, 256                    // weights in the first half, scales after
        .equ    QUICK_MB, 8
        .equ    TILE_STEP, 1 << 20              // distance of the threads' tiles
        .equ    TILE_KB_RUN, 65536              // tile traffic of one thread in one run
        .equ    CHUNK, 32                       // blocks per call = 1024 columns
        .equ    PREFETCH, 1024
        .equ    GROUP_BYTES, 384 * 16           // sketch bits of 32 words
        .equ    LIST_GROUPS, 8192               // 262,144 words
        .equ    SKETCH_NH, 3                    // the most states measured

        .macro  addr reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
        .endm
        .macro  get reg, sym                    // load a variable (uses x16)
        adrp    x16, \sym
        ldr     \reg, [x16, :lo12:\sym]
        .endm
        .macro  put reg, sym
        adrp    x16, \sym
        str     \reg, [x16, :lo12:\sym]
        .endm
        .macro  text s                          // append a literal to the line
        .pushsection .rodata
777:    .asciz  "\s"
        .popsection
        addr    x0, 777b
        bl      puts
        .endm

        .text
        .global _start
_start:
        // stack: argc, argv..., 0, envp..., 0, auxv pairs
        ldr     x19, [sp]                       // argc
        add     x20, sp, #8                     // argv
        add     x1, x20, x19, lsl #3
        add     x1, x1, #8                      // envp
1:      ldr     x2, [x1], #8
        cbnz    x2, 1b
        mov     x3, #0                          // AT_HWCAP
2:      ldp     x4, x5, [x1], #16
        cbz     x4, 3f
        cmp     x4, #16
        csel    x3, x5, x3, eq
        b       2b
3:      addr    x28, line                       // x28 = end of the line, everywhere
        ldr     x4, =HWCAP_NEEDED
        bics    xzr, x4, x3
        b.eq    4f
        text    "{\"error\":\"this processor has no dot product or half precision instructions\"}"
        bl      emit
        mov     x0, #2
        b       quit

4:      mov     x21, #FULL_MB
        mov     x22, #TILE_KB_RUN
        cmp     x19, #2
        b.lo    6f
        ldr     x1, [x20, #8]                   // argv[1] == "quick"?
        addr    x2, s_quick
5:      ldrb    w3, [x1], #1
        ldrb    w4, [x2], #1
        cmp     w3, w4
        b.ne    6f
        cbnz    w3, 5b
        mov     x21, #QUICK_MB
        mov     x22, #0
6:      lsl     x21, x21, #20
        put     x21, size
        put     x22, tile_run
        mrs     x1, cntfrq_el0
        put     x1, freq

        mov     x0, #0
        mov     x1, x21
        mov     x2, #3                          // read, write
        mov     x3, #0x22                       // private, anonymous
        mov     x4, #-1
        mov     x5, #0
        mov     x8, #SYS_mmap
        svc     #0
        cmn     x0, #4095
        b.lo    7f
        text    "{\"error\":\"not enough free memory for the test\"}"
        bl      emit
        mov     x0, #1
        b       quit
7:      put     x0, buf

        mov     x0, #0
        bl      pin
        bl      fill
        bl      start_workers

        // ---- plain reading ----
        mov     x19, #1
10:     addr    x0, read_job
        mov     x1, x19
        bl      best
        mov     x20, x0
        text    "{\"test\":\"ram_read\",\"threads\":"
        mov     x0, x19
        bl      putu
        text    ",\"gbs\":"
        get     x0, size
        udiv    x0, x0, x19
        and     x0, x0, #~127
        mul     x0, x0, x19
        mov     x1, x20
        bl      putrate
        text    "}"
        bl      emit
        add     x19, x19, #1
        cmp     x19, #THREADS
        b.ls    10b

        // ---- weights streamed from RAM ----
        mov     x21, #1
        put     x21, nin
        mov     x21, #PREFETCH
        put     x21, prefetch
        mov     x21, #64                        // bytes per block: q4, then q3
11:     put     x21, blockbytes
        mov     x19, #1
12:     mov     x0, x19
        bl      write_run                       // x0 ticks, x1 bytes, x2 products
        mov     x20, x0
        mov     x22, x1
        mov     x23, x2
        cmp     x21, #64
        b.ne    13f
        text    "{\"test\":\"write_q4\",\"threads\":"
        b       14f
13:     text    "{\"test\":\"write_q3\",\"threads\":"
14:     mov     x0, x19
        bl      putu
        text    ",\"gbs\":"
        mov     x0, x22
        mov     x1, x20
        bl      putrate
        text    ",\"gmacs\":"
        mov     x0, x23
        mov     x1, x20
        bl      putrate
        text    "}"
        bl      emit
        add     x19, x19, #1
        cmp     x19, #THREADS
        b.ls    12b
        sub     x21, x21, #16
        cmp     x21, #48
        b.eq    11b

        // ---- one tile again and again ----
        addr    x21, tile_sizes
15:     ldr     x22, [x21], #8                  // KB
        cbz     x22, 18f
        lsr     x0, x22, #1
        put     x0, chunks                      // one chunk is 2 KB
        get     x23, tile_run
        udiv    x23, x23, x22
        cmp     x23, #0
        csinc   x23, x23, xzr, ne               // at least 1
        put     x23, reps
        mov     x19, #1
16:     addr    x0, tile_job
        mov     x1, x19
        bl      best
        mov     x20, x0
        text    "{\"test\":\"tile_q4\",\"kb\":"
        mov     x0, x22
        bl      putu
        text    ",\"threads\":"
        mov     x0, x19
        bl      putu
        text    ",\"gmacs\":"
        lsr     x0, x22, #1                     // chunks x blocks x 128 x 4 inputs
        mov     x1, #CHUNK * 128 * 4
        mul     x0, x0, x1
        mul     x0, x0, x23
        mul     x0, x0, x19
        mov     x1, x20
        bl      putrate
        text    "}"
        bl      emit
        cmp     x19, #1
        mov     x19, #THREADS
        b.eq    16b
        b       15b

        // ---- prefetch distance ----
18:     mov     x0, #64
        put     x0, blockbytes
        addr    x21, distances
19:     ldr     x22, [x21], #8
        cmn     x22, #1
        b.eq    20f
        put     x22, prefetch
        mov     x0, #2
        bl      write_run
        mov     x20, x0
        mov     x23, x1
        text    "{\"test\":\"prefetch\",\"bytes\":"
        mov     x0, x22
        bl      putu
        text    ",\"gbs\":"
        mov     x0, x23
        mov     x1, x20
        bl      putrate
        text    "}"
        bl      emit
        b       19b

        // ---- 1 to 4 inputs, 4 threads, weights from RAM ----
20:     mov     x0, #PREFETCH
        put     x0, prefetch
        mov     x21, #1
21:     put     x21, nin
        mov     x0, #THREADS
        bl      write_run
        mov     x20, x0
        mov     x22, x1
        mul     x23, x2, x21
        text    "{\"test\":\"gemm_nin\",\"threads\":4,\"nin\":"
        mov     x0, x21
        bl      putu
        text    ",\"gbs\":"
        mov     x0, x22
        mov     x1, x20
        bl      putrate
        text    ",\"gmacs\":"
        mov     x0, x23
        mov     x1, x20
        bl      putrate
        text    "}"
        bl      emit
        add     x21, x21, #1
        cmp     x21, #4
        b.ls    21b

        // ---- the sketch of the output list, 4 threads ----
        get     x1, size                        // groups: the list, or less
        lsr     x1, x1, #1
        mov     x2, #GROUP_BYTES
        udiv    x1, x1, x2
        mov     x2, #LIST_GROUPS
        cmp     x1, x2
        csel    x1, x1, x2, lo
        lsr     x1, x1, #2                      // per thread
        put     x1, sk_groups
        get     x0, buf                         // tables: entries 0..127
        addr    x1, sk_tab
        mov     x2, #SKETCH_NH * GROUP_BYTES
        movi    v1.16b, #0x7f
22:     ldr     q0, [x0], #16
        and     v0.16b, v0.16b, v1.16b
        str     q0, [x1], #16
        subs    x2, x2, #16
        b.ne    22b
        mov     x21, #1                         // nh 1, then 3
23:     put     x21, sk_nh
        addr    x0, sketch_job
        mov     x1, #THREADS
        bl      best
        mov     x20, x0
        get     x22, sk_groups
        lsl     x22, x22, #2                    // groups in all
        text    "{\"test\":\"sketch\",\"threads\":4,\"nh\":"
        mov     x0, x21
        bl      putu
        text    ",\"gbs\":"
        mov     x1, #GROUP_BYTES
        mul     x0, x22, x1
        mov     x1, x20
        bl      putrate
        text    ",\"mwords\":"                  // million list words a second
        mov     x1, #32 * 1000
        mul     x0, x22, x1
        mov     x1, x20
        bl      putrate
        text    ",\"lists\":"                   // whole lists a second
        ldr     x1, =1000000000
        mul     x0, x22, x1
        lsr     x0, x0, #13                     // 8192 groups a list
        mov     x1, x20
        bl      putrate
        text    "}"
        bl      emit
        add     x21, x21, #2
        cmp     x21, #SKETCH_NH
        b.ls    23b
        mov     x0, #0
quit:   mov     x8, #SYS_exit_group
        svc     #0

// ---- jobs: x0 = thread number ----

// Each thread reads its own part of the whole buffer.
read_job:
        get     x1, size
        get     x2, nthreads
        udiv    x1, x1, x2
        and     x1, x1, #~127
        get     x3, buf
        madd    x3, x0, x1, x3
        .p2align 5
1:      ldp     q0, q1, [x3]
        ldp     q2, q3, [x3, #32]
        ldp     q4, q5, [x3, #64]
        ldp     q6, q7, [x3, #96]
        add     x3, x3, #128
        subs    x1, x1, #128
        b.ne    1b
        ret

// x0 = threads. Uses blockbytes and prefetch.
// Returns x0 = ticks, x1 = weight bytes, x2 = products.
write_run:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        get     x1, blockbytes
        lsl     x20, x1, #5                     // bytes per chunk
        get     x2, size
        lsr     x2, x2, #1
        udiv    x2, x2, x20
        udiv    x2, x2, x19                     // chunks per thread
        put     x2, chunks
        mul     x3, x2, x19
        mul     x20, x20, x3                    // bytes in all
        mov     x1, x19                         // threads
        mov     x4, #CHUNK * 128
        mul     x19, x3, x4                     // products in all
        addr    x0, write_job
        bl      best
        mov     x1, x20
        mov     x2, x19
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

write_job:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        get     x19, chunks
        get     x1, blockbytes
        lsl     x22, x1, #5                     // bytes per chunk
        mul     x2, x0, x19                     // first chunk of this thread
        get     x20, buf
        get     x3, size
        add     x21, x20, x3, lsr #1
        add     x21, x21, x2, lsl #8            // scales: 32 blocks x 8 bytes
        madd    x20, x2, x22, x20               // weights
        addr    x23, outs
        add     x23, x23, x0, lsl #7
        get     x24, prefetch
1:      mov     x0, #CHUNK
        mov     x1, x20
        mov     x2, x21
        addr    x3, in1
        addr    x4, sa1
        mov     x5, x23
        cmp     x22, #64 * CHUNK
        b.ne    2f
        addr    x3, in4                         // the engine's kernel, 1..4 inputs
        addr    x4, sa4
        get     x5, nin
        mov     x6, x23
        mov     x7, x24
        bl      k_q4_gemm
        b       3f
2:      addr    x6, levels
        mov     x7, x24
        bl      q3_gemv
3:      add     x20, x20, x22
        add     x21, x21, #CHUNK * 8
        subs    x19, x19, #1
        b.ne    1b
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

// Each thread has its own tile of "chunks" x 2 KB and goes over it "reps" times.
tile_job:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        get     x19, reps
        get     x20, chunks
        get     x21, buf
        mov     x1, #TILE_STEP
        madd    x21, x0, x1, x21                // tile
        get     x22, buf
        get     x2, size
        add     x22, x22, x2, lsr #1
        lsr     x1, x1, #3
        madd    x22, x0, x1, x22                // its scales
        addr    x23, outs
        add     x23, x23, x0, lsl #7
1:      mov     x24, #0
2:      mov     x0, #CHUNK
        add     x1, x21, x24, lsl #11
        add     x2, x22, x24, lsl #8
        addr    x3, in4
        addr    x4, sa4
        mov     x5, #4                          // four inputs
        mov     x6, x23
        mov     x7, #0
        bl      k_q4_gemm
        add     x24, x24, #1
        cmp     x24, x20
        b.lo    2b
        subs    x19, x19, #1
        b.ne    1b
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

// Each thread sketches its own part of the list.
sketch_job:
        get     x9, sk_groups
        get     x1, buf
        mov     x10, #GROUP_BYTES
        mul     x11, x9, x10
        madd    x1, x0, x11, x1                 // its groups
        addr    x4, sk_out
        mov     x11, #LIST_GROUPS / 4 * SKETCH_NH * 64
        madd    x4, x0, x11, x4
        get     x2, sk_nh
        addr    x3, sk_tab
        mov     x0, x9
        mov     w5, #384                        // places
        b       k_sketch

// ---- threads ----
// "order" = sequence number << 8 | threads of this job. Workers sleep on it.
// A worker that takes part keeps the main thread from starting the next job
// until it has counted down "busy".

// x0 = job, x1 = threads. Returns x0 = best ticks of 3.
best:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        put     x0, job
        put     x1, nthreads
        mov     x19, #3
        mov     x20, #-1
1:      get     x1, nthreads
        sub     x2, x1, #1
        put     w2, busy
        get     w3, order
        and     w3, w3, #~255
        add     w3, w3, #256
        orr     w3, w3, w1
        isb
        mrs     x21, cntvct_el0
        addr    x0, order
        stlr    w3, [x0]
        mov     x1, #FUTEX_WAKE
        mov     x2, #THREADS
        mov     x8, #SYS_futex
        svc     #0
        get     x9, job
        mov     x0, #0
        blr     x9
2:      addr    x0, busy
        ldar    w2, [x0]
        cbz     w2, 3f
        mov     x1, #FUTEX_WAIT
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       2b
3:      isb
        mrs     x22, cntvct_el0
        sub     x22, x22, x21
        cmp     x22, x20
        csel    x20, x22, x20, lo
        subs    x19, x19, #1
        b.ne    1b
        cmp     x20, #0
        csinc   x0, x20, xzr, ne                // never divide by 0
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

worker:                                         // x19 = thread number
        mov     x0, x19
        bl      pin
        mov     w20, #0                         // last order seen
1:      addr    x0, order
        ldar    w2, [x0]
        cmp     w2, w20
        b.ne    2f
        mov     x1, #FUTEX_WAIT
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       1b
2:      mov     w20, w2
        and     w3, w2, #255
        cmp     x19, x3
        b.hs    1b
        get     x9, job
        mov     x0, x19
        blr     x9
        addr    x0, busy
        mov     w1, #-1
        ldaddal w1, w2, [x0]
        cmp     w2, #1
        b.ne    1b
        mov     x1, #FUTEX_WAKE
        mov     x2, #1
        mov     x8, #SYS_futex
        svc     #0
        b       1b

start_workers:
        mov     x19, #1
1:      ldr     x0, =CLONE_THREAD_FLAGS
        addr    x1, stacks
        mov     x2, #STACK
        madd    x1, x19, x2, x1                 // top of stack number x19 - 1
        mov     x2, #0
        mov     x3, #0
        mov     x4, #0
        mov     x8, #SYS_clone
        svc     #0
        cbz     x0, worker
        cmp     x0, #0
        b.lt    2f
        add     x19, x19, #1
        cmp     x19, #THREADS
        b.lo    1b
        ret
2:      text    "{\"error\":\"cannot start threads\"}"
        bl      emit
        mov     x0, #1
        b       quit

// Pin the calling thread to core x0. A refusal is ignored.
pin:    mov     x1, #1
        lsl     x1, x1, x0
        str     x1, [sp, #-16]!
        mov     x0, #0
        mov     x1, #8
        mov     x2, sp
        mov     x8, #SYS_sched_setaffinity
        svc     #0
        add     sp, sp, #16
        ret

// Random bytes everywhere (real pages, not the shared zero page), then small
// f16 scales in the second half and inputs for the kernels.
fill:   get     x0, buf
        get     x1, size
        add     x1, x0, x1
        ldr     x2, =0x9e3779b97f4a7c15
        mov     x3, x2
1:      eor     x3, x3, x3, lsl #13
        eor     x3, x3, x3, lsr #7
        eor     x3, x3, x3, lsl #17
        eor     x4, x3, x2
        stp     x3, x4, [x0], #16
        cmp     x0, x1
        b.lo    1b
        get     x0, size
        lsr     x0, x0, #1
        get     x1, buf
        add     x1, x1, x0                      // second half, x0 bytes
        movi    v0.8h, #0x14, lsl #8            // f16 2^-10
2:      stp     q0, q0, [x1], #32
        subs    x0, x0, #32
        b.ne    2b
        addr    x0, in4                         // in1 and in4: any int8 values
        mov     x1, #(CHUNK * 128 + CHUNK * 32) / 16
3:      eor     x3, x3, x3, lsl #13
        eor     x3, x3, x3, lsr #7
        eor     x3, x3, x3, lsl #17
        eor     x4, x3, x2
        stp     x3, x4, [x0], #16
        subs    x1, x1, #1
        b.ne    3b
        addr    x0, sa4                         // sa4 and sa1: 1/128
        mov     w1, #0x3c000000
        mov     x2, #CHUNK * 4 + CHUNK
4:      str     w1, [x0], #4
        subs    x2, x2, #1
        b.ne    4b
        ret

// ---- the output line ----
puts:   ldrb    w1, [x0], #1
        cbz     w1, 1f
        strb    w1, [x28], #1
        b       puts
1:      ret

putu:   sub     sp, sp, #32                     // x0 = unsigned number
        add     x1, sp, #31
        strb    wzr, [x1]
        mov     x2, #10
1:      udiv    x3, x0, x2
        msub    x4, x3, x2, x0
        add     w4, w4, #'0'
        strb    w4, [x1, #-1]!
        mov     x0, x3
        cbnz    x0, 1b
2:      ldrb    w4, [x1], #1
        cbz     w4, 3f
        strb    w4, [x28], #1
        b       2b
3:      add     sp, sp, #32
        ret

// Append x0 units in x1 ticks as billions per second, 2 decimals.
putrate:
        str     x30, [sp, #-16]!
        ucvtf   d0, x0
        get     x2, freq
        ucvtf   d1, x2
        fmul    d0, d0, d1
        ucvtf   d1, x1
        fdiv    d0, d0, d1
        ldr     x2, =10000000                   // x 100 / 1e9
        ucvtf   d1, x2
        fdiv    d0, d0, d1
        fcvtau  x0, d0
        mov     x1, #100
        udiv    x2, x0, x1
        msub    x3, x2, x1, x0
        str     x3, [sp, #8]
        mov     x0, x2
        bl      putu
        ldr     x3, [sp, #8]
        mov     x1, #10
        udiv    x2, x3, x1
        msub    x3, x2, x1, x3
        mov     w4, #'.'
        add     w2, w2, #'0'
        add     w3, w3, #'0'
        strb    w4, [x28], #1
        strb    w2, [x28], #1
        strb    w3, [x28], #1
        ldr     x30, [sp], #16
        ret

// Write the line (unbuffered) and start a new one.
emit:   mov     w0, #'\n'
        strb    w0, [x28], #1
        addr    x1, line
1:      sub     x2, x28, x1
        cbz     x2, 2f
        mov     x0, #1
        mov     x8, #SYS_write
        svc     #0
        cmp     x0, #0
        b.le    2f
        add     x1, x1, x0
        b       1b
2:      addr    x28, line
        ret

        .section .rodata
        .p2align 3
tile_sizes:
        .quad   32, 64, 96, 128, 160, 224, 320, 448, 640, 0
distances:
        .quad   0, 256, 512, 1024, 2048, -1
levels: .byte   -7, -5, -3, -1, 1, 3, 5, 7
s_quick: .asciz "quick"

        .bss
        .p2align 6
in4:    .skip   CHUNK * 128                     // int8 [32][4][32]
in1:    .skip   CHUNK * 32                      // int8 [32][32], directly after in4
sa4:    .skip   CHUNK * 16                      // float [32][4]
sa1:    .skip   CHUNK * 4                       // float [32], directly after sa4
        .p2align 7
outs:   .skip   THREADS * 128
        .p2align 6
order:  .skip   64                              // own cache lines
busy:   .skip   64
size:   .skip   8
tile_run: .skip 8
freq:   .skip   8
buf:    .skip   8
job:    .skip   8
nthreads: .skip 8
chunks: .skip   8
reps:   .skip   8
prefetch: .skip 8
blockbytes: .skip 8
line:   .skip   256
nin:    .skip   8
sk_groups: .skip 8
sk_nh:  .skip   8
        .p2align 6
sk_tab: .skip   SKETCH_NH * GROUP_BYTES
sk_out: .skip   LIST_GROUPS * SKETCH_NH * 64
        .p2align 4
stacks: .skip   (THREADS - 1) * STACK
        .section .note.GNU-stack, "", %progbits
