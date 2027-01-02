# SPDX-License-Identifier: BSD-3-Clause
# make            the library, the command and the calibration tool in build/
# make check      tests without a GPU that has matrix units: CPU only, and an ordinary shader on any Vulkan device
# make check-gpu  the same tests on the matrix units
# make install    PREFIX, LIBDIR, MANDIR and DESTDIR as usual. make uninstall takes everything away again.
CC ?= cc
CFLAGS ?= -O3 -g
PREFIX ?= /usr/local
LIBDIR ?= $(PREFIX)/lib
MANDIR ?= $(PREFIX)/share/man
BLAS ?= -lopenblas
GLSLANG ?= $(shell command -v glslangValidator || command -v glslang)

FLAGS = -std=gnu17 -Wall -Wextra -Wshadow -fvisibility=hidden -fPIC -pthread -Isrc
CORE = config threads profile gemm gpu gpu64 rule jobs device
PLANES = 4 6 8 10 12 13 14 15 16 17 18 19 20 22 24 26 28 # variants of the shaders for DGEMM
TESTS = compare process fault numbers errors worker load traps
PRIVATE = $(LIBDIR)/liftblas

all: build/libliftblas.so build/liftblas-calibrate
TESTED = $(TESTS) loading plugin.so libwide.so libopenblas64_test.so names stub.so
tests: build/plain/libliftblas.so build/steady build/first build/steps build/plain/steps build/fault_loader/libvulkan.so.1 $(TESTED:%=build/single/%) $(TESTED:%=build/double/%)

build/%.h: shaders/%.comp
	@mkdir -p $(@D)
	$(GLSLANG) -V --quiet --target-env vulkan1.3 --vn $*_spirv $< -o $@
build/plain/%.h: shaders/%.comp
	@mkdir -p $(@D)
	$(GLSLANG) -V --quiet --target-env vulkan1.3 -DPLAIN --vn $*_spirv $< -o $@
# exact.h: the shaders of DGEMM, the same in both libraries
build/split_%.h build/join_%.h: shaders/split.comp shaders/join.comp shaders/fp64.glsl shaders/planes.glsl
	@mkdir -p $(@D)
	$(GLSLANG) -V --quiet --target-env vulkan1.3 -DPLANES=$* --vn split_$*_spirv shaders/split.comp -o build/split_$*.h
	$(GLSLANG) -V --quiet --target-env vulkan1.3 -DPLANES=$* --vn join_$*_spirv shaders/join.comp -o build/join_$*.h
build/scan.h build/merge.h build/multiply8.h: shaders/fp64.glsl shaders/facts.glsl
build/exact.h: Makefile build/scan.h build/merge.h build/multiply8.h $(PLANES:%=build/split_%.h) $(PLANES:%=build/join_%.h)
	@{ for f in scan merge multiply8 $(PLANES:%=split_%) $(PLANES:%=join_%); do echo "#include \"$$f.h\""; done; \
	echo "struct code { const uint32_t *words; size_t size; };"; \
	echo "enum { VARIANTS = $(words $(PLANES)) };"; \
	echo "static const struct { uint32_t planes; struct code split, join; } variants[VARIANTS] = {"; \
	for p in $(PLANES); do echo "	{$$p, {split_$${p}_spirv, sizeof(split_$${p}_spirv)}, {join_$${p}_spirv, sizeof(join_$${p}_spirv)}},"; done; echo "};"; } > $@
build/%.o: src/%.c src/liftblas.h src/jobs.h src/device.h src/model.h build/pack.h build/multiply.h build/exact.h
	$(CC) $(FLAGS) -Ibuild $(CPPFLAGS) $(CFLAGS) -c $< -o $@
build/plain/%.o: src/%.c src/liftblas.h src/jobs.h src/device.h src/model.h build/plain/pack.h build/plain/multiply.h build/exact.h
	$(CC) $(FLAGS) -Ibuild/plain -Ibuild -DLIFTBLAS_PLAIN $(CPPFLAGS) $(CFLAGS) -c $< -o $@

# nodelete: threads and exit handlers of the driver may still run when a program closes the library
build/libliftblas.so: $(CORE:%=build/%.o) build/blas.o
	$(CC) -shared -pthread -Wl,-z,nodelete $(CFLAGS) $(LDFLAGS) -o $@ $^ -ldl -lm
build/plain/libliftblas.so: $(CORE:%=build/plain/%.o) build/plain/blas.o
	$(CC) -shared -pthread -Wl,-z,nodelete $(CFLAGS) $(LDFLAGS) -o $@ $^ -ldl -lm
build/liftblas-calibrate: tools/calibrate.c $(CORE:%=build/%.o)
	$(CC) $(FLAGS) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -o $@ $^ -ldl -lm
build/steady build/first: build/%: tools/%.c $(CORE:%=build/%.o)
	$(CC) $(FLAGS) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -o $@ $^ -ldl -lm

# The tests of the library exist twice, for SGEMM and for DGEMM.
TEST_FLAGS = -std=gnu17 -Wall -Wextra -ffp-contract=off -pthread
define TEST_RULES
$(TESTS:%=build/$(1)/%): build/$(1)/%: tests/%.c tests/real.h tests/exact.h tests/software.h
	@mkdir -p $$(@D)
	$$(CC) $$(TEST_FLAGS) $(2) $$(SYMBOLS) $$(CFLAGS) $$(LDFLAGS) -o $$@ $$< $$(BLAS) -ldl -lm
build/$(1)/load: SYMBOLS = -rdynamic # the plugin uses some of the program
build/$(1)/plugin.so: tests/plugin.c tests/real.h tests/exact.h
	@mkdir -p $$(@D)
	$$(CC) $$(TEST_FLAGS) $(2) -fPIC -shared $$(CFLAGS) -o $$@ $$<
# not linked with a BLAS: LiftBLAS brings sgemm_ and dgemm_
build/$(1)/loading: tests/loading.c tests/real.h tests/exact.h tests/software.h
	@mkdir -p $$(@D)
	$$(CC) $$(TEST_FLAGS) $(2) -rdynamic -Wl,--unresolved-symbols=ignore-all $$(CFLAGS) $$(LDFLAGS) -o $$@ $$< -ldl
# the same library under a name that LiftBLAS does not know, and under one that it takes for 64 bits
build/$(1)/libwide.so build/$(1)/libopenblas64_test.so: tests/wide_blas.c tests/real.h
	@mkdir -p $$(@D)
	$$(CC) $$(TEST_FLAGS) $(2) -fPIC -shared $$(CFLAGS) -o $$@ $$<
build/$(1)/names: tests/names.c tests/real.h
	@mkdir -p $$(@D)
	$$(CC) $$(TEST_FLAGS) $(2) $$(CFLAGS) $$(LDFLAGS) -o $$@ $$< -ldl
build/$(1)/stub.so: tests/stub.c
	@mkdir -p $$(@D)
	$$(CC) $$(TEST_FLAGS) -fPIC -shared $$(CFLAGS) -o $$@ $$<
endef
$(eval $(call TEST_RULES,single,))
$(eval $(call TEST_RULES,double,-DDOUBLE))
# this one tests inner functions of the library
build/steps: tests/steps.c src/model.h $(CORE:%=build/%.o)
	$(CC) $(FLAGS) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -o $@ $(filter-out %.h,$^) -ldl -lm
build/plain/steps: tests/steps.c src/model.h $(CORE:%=build/plain/%.o)
	$(CC) $(FLAGS) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -o $@ $(filter-out %.h,$^) -ldl -lm
build/fault_loader/libvulkan.so.1: tests/fault_vulkan.c
	@mkdir -p $(@D)
	$(CC) -std=gnu17 -Wall -Wextra -fPIC -shared $(CFLAGS) -o $@ $< -ldl

check: all tests
	tests/run.sh build/plain/libliftblas.so
check-gpu: all tests
	NEED_GPU=1 tests/run.sh build/libliftblas.so

install: all
	install -Dm755 build/libliftblas.so $(DESTDIR)$(PRIVATE)/libliftblas.so
	install -d $(DESTDIR)$(PREFIX)/bin
	sed 's|@PRIVATE@|$(PRIVATE)|' tools/liftblas.in > $(DESTDIR)$(PREFIX)/bin/liftblas
	chmod 755 $(DESTDIR)$(PREFIX)/bin/liftblas
	install -Dm755 build/liftblas-calibrate $(DESTDIR)$(PREFIX)/bin/liftblas-calibrate
	install -Dm644 -t $(DESTDIR)$(MANDIR)/man1 man/liftblas.1 man/liftblas-calibrate.1
uninstall:
	rm -f $(DESTDIR)$(PRIVATE)/libliftblas.so $(DESTDIR)$(PREFIX)/bin/liftblas $(DESTDIR)$(PREFIX)/bin/liftblas-calibrate
	rm -f $(DESTDIR)$(MANDIR)/man1/liftblas.1 $(DESTDIR)$(MANDIR)/man1/liftblas-calibrate.1
	rmdir $(DESTDIR)$(PRIVATE) 2>/dev/null || true
clean:
	rm -rf build

.PHONY: all tests check check-gpu install uninstall clean
.SECONDARY:
