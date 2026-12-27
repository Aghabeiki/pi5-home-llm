# On the Pi (Alpine or Debian): make            -> sme, pibench, kcheck
# On x86 with the C kernels:    make REF=1      -> sme
# Cross build:     make AS=aarch64-linux-gnu-as LD=aarch64-linux-gnu-ld CC="$CC_ARM"
# OUT=dir puts objects and programs somewhere else.
OUT ?= .
SRC = convert.c convert_phone.c model.c engine.c tokenizer.c pool.c moe.c moe_store.c moe_list.c convert_moe.c
HDR = $(wildcard *.h)
BASIS = $(wildcard basis*.bin)          # built into the converters

CFLAGS = -std=c11 -O3 -Wall -Wextra -D_GNU_SOURCE=
LDLIBS = -lm -pthread
ASFLAGS = -march=armv8.2-a+dotprod+fp16 --fatal-warnings
LINK = -static -z noexecstack --fatal-warnings

ifdef REF
KERNELS = kernels_ref.c
ARCH = -march=native
PROGRAMS = sme
else
KERNELS = kernels_arm.s
ARCH = -mcpu=cortex-a76+fp16
PROGRAMS = sme pibench kcheck
SMELINK = -static
endif

# "sme" only once its sources are there
ifneq ($(words $(wildcard $(SRC))),$(words $(SRC)))
PROGRAMS := $(filter-out sme,$(PROGRAMS))
endif

all: $(addprefix $(OUT)/,$(PROGRAMS))
ifneq ($(OUT),.)
.PHONY: sme pibench kcheck
sme: $(OUT)/sme
pibench: $(OUT)/pibench
kcheck: $(OUT)/kcheck
endif

$(OUT):
	mkdir -p $@
$(OUT)/sme: $(SRC) $(KERNELS) $(HDR) $(BASIS) Makefile | $(OUT)
	$(CC) $(CFLAGS) $(ARCH) $(SMELINK) -o $@ $(SRC) $(KERNELS) $(LDLIBS)
$(OUT)/pibench: $(OUT)/pibench.o $(OUT)/kernels_arm.o
	$(LD) $(LINK) -o $@ $^
$(OUT)/kcheck: $(OUT)/kcheck.o $(OUT)/kernels_arm.o
	$(LD) $(LINK) -o $@ $^
$(OUT)/%.o: %.s Makefile | $(OUT)
	$(AS) $(ASFLAGS) -o $@ $<

clean:
	rm -f $(OUT)/sme $(OUT)/pibench $(OUT)/kcheck $(OUT)/*.o

.PHONY: all clean
