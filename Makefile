# The three forms of the program (gcc 11 or later).
CC ?= gcc
SRC = src/necklace_fc.c src/fc16.h src/v512.h

# AVX2 form: any x86-64 CPU with AVX2 and BMI2
necklace_fc: $(SRC)
	$(CC) -O3 -march=native -mno-avx512f -fopenmp -o $@ src/necklace_fc.c

# AVX-512 form, the one that made the count: needs AVX-512 BW, VL, VBMI2 and BITALG (Zen 4, Ice Lake or later)
necklace_fc_avx512: $(SRC)
	$(CC) -O3 -march=native -fopenmp -DFC_AVX512 -o $@ src/necklace_fc.c

# the AVX-512 form on an emulation of its instructions: slow, for checking its logic on any AVX2 machine
necklace_fc_emu: $(SRC)
	$(CC) -O3 -march=native -mno-avx512f -fopenmp -DFC_AVX512_EMU -o $@ src/necklace_fc.c

clean:
	rm -f necklace_fc necklace_fc_avx512 necklace_fc_emu
