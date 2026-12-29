# Copyright (c) 2026 The air2 authors
# SPDX-License-Identifier: Apache-2.0

CARGO ?= cargo
CC ?= cc
PREFIX ?= /usr/local
VERSION := 0.1.0

LLVM_CONFIG ?= $(shell \
	if [ -n "$$AIR2_LLVM_CONFIG" ]; then echo "$$AIR2_LLVM_CONFIG"; \
	elif [ -x /opt/homebrew/opt/llvm/bin/llvm-config ]; then echo /opt/homebrew/opt/llvm/bin/llvm-config; \
	elif [ -x /usr/local/opt/llvm/bin/llvm-config ]; then echo /usr/local/opt/llvm/bin/llvm-config; \
	else command -v llvm-config-23 || command -v llvm-config-22 || command -v llvm-config-21 || command -v llvm-config-20 || command -v llvm-config-19 || command -v llvm-config; fi)

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  CXXSTDLIB := -lc++
  DYLIB_EXT := dylib
else
  CXXSTDLIB := -lstdc++ -ldl
  DYLIB_EXT := so
endif

LLVM_LINK_FLAGS := $(shell $(LLVM_CONFIG) --ldflags --libs core bitreader scalaropts transformutils analysis passes support)
LIBS_PRIVATE := $(LLVM_LINK_FLAGS) $(CXXSTDLIB) -lm -lpthread

.PHONY: all build release test clippy capi-test airn-c-test wasm-check install clean

all: build

build:
	$(CARGO) build --workspace

release:
	$(CARGO) build --workspace --release

clippy:
	$(CARGO) clippy --workspace --all-targets -- -D warnings

test:
	$(CARGO) test --workspace

wasm-check:
	$(CARGO) check -p air2-core -p air2-lower -p air2-spirv -p air2-nir -p air2-naga --target wasm32-unknown-unknown

airn-c-test:
	$(CARGO) build -p air2-cli
	mkdir -p target/debug/airn_test
	./target/debug/air2 compile crates/air2-naga/tests/fixtures/real_apple_kernels.metallib --kernel vec_add --target airn -o target/debug/airn_test/vec_add.airn
	./target/debug/air2 compile crates/air2-naga/tests/fixtures/real_apple_kernels.metallib --kernel saxpy_fc --target airn -o target/debug/airn_test/saxpy_fc.airn
	./target/debug/air2 compile crates/air2-naga/tests/fixtures/real_apple_kernels.metallib --kernel matmul_tiled --target airn -o target/debug/airn_test/matmul_tiled.airn
	./target/debug/air2 compile crates/air2-naga/tests/fixtures/real_apple_kernels.metallib --kernel mandelbrot --target airn -o target/debug/airn_test/mandelbrot.airn
	./target/debug/air2 compile crates/air2-naga/tests/fixtures/real_apple_kernels.metallib --kernel math_intrinsics --target airn -o target/debug/airn_test/math_intrinsics.airn
	./target/debug/air2 compile crates/air2-naga/tests/fixtures/real_apple_kernels.metallib --kernel half_scale_add --target airn -o target/debug/airn_test/half_scale_add.airn
	./target/debug/air2 compile crates/air2-naga/tests/fixtures/real_metal40_shaders.metallib --kernel atomics_tg_and_ballot --target airn -o target/debug/airn_test/atomics_tg_and_ballot.airn
	$(CC) -std=c11 -Wall -Wextra -Werror -Wtype-limits -fsanitize=address,undefined -Imesa \
		mesa/airn_to_nir.c mesa/airn_to_nir_test.c -o target/debug/airn_to_nir_test
	./target/debug/airn_to_nir_test \
		target/debug/airn_test/vec_add.airn \
		target/debug/airn_test/saxpy_fc.airn \
		target/debug/airn_test/matmul_tiled.airn \
		target/debug/airn_test/mandelbrot.airn \
		target/debug/airn_test/math_intrinsics.airn \
		target/debug/airn_test/half_scale_add.airn
	$(CC) -std=c11 -Wall -Wextra -Werror -Wtype-limits -fsanitize=address,undefined \
		-DAIRN_MESA_BUILD=1 -DAIRN_TEST_STUB_NIR=1 -Imesa \
		mesa/airn_to_nir.c mesa/airn_mesa_build_test.c -o target/debug/airn_mesa_build_test_m25
	./target/debug/airn_mesa_build_test_m25 \
		target/debug/airn_test/vec_add.airn \
		target/debug/airn_test/saxpy_fc.airn \
		target/debug/airn_test/matmul_tiled.airn \
		target/debug/airn_test/mandelbrot.airn \
		target/debug/airn_test/math_intrinsics.airn \
		target/debug/airn_test/half_scale_add.airn \
		target/debug/airn_test/atomics_tg_and_ballot.airn
	$(CC) -std=c11 -Wall -Wextra -Werror -Wtype-limits -fsanitize=address,undefined \
		-DAIRN_MESA_BUILD=1 -DAIRN_TEST_STUB_NIR=1 -DAIRN_USE_MESA_SHADER_STAGE=1 -DAIRN_MESA_26_SPEC=1 -Imesa \
		mesa/airn_to_nir.c mesa/airn_mesa_build_test.c -o target/debug/airn_mesa_build_test_m26
	./target/debug/airn_mesa_build_test_m26 \
		target/debug/airn_test/vec_add.airn \
		target/debug/airn_test/saxpy_fc.airn \
		target/debug/airn_test/matmul_tiled.airn \
		target/debug/airn_test/mandelbrot.airn \
		target/debug/airn_test/math_intrinsics.airn \
		target/debug/airn_test/half_scale_add.airn \
		target/debug/airn_test/atomics_tg_and_ballot.airn

capi-test:
	$(CARGO) build -p air2-capi
	$(CC) -std=c99 -Wall -Wextra -Werror -Iinclude tests/capi_test.c \
		target/debug/libair2.a $(LIBS_PRIVATE) -o target/debug/capi_test
	./target/debug/capi_test crates/air2-naga/tests/fixtures/real_apple_kernels.metallib

install: release
	install -d "$(DESTDIR)$(PREFIX)/include" "$(DESTDIR)$(PREFIX)/lib/pkgconfig" "$(DESTDIR)$(PREFIX)/bin"
	install -m 644 include/air2.h "$(DESTDIR)$(PREFIX)/include/air2.h"
	install -m 644 target/release/libair2.a "$(DESTDIR)$(PREFIX)/lib/libair2.a"
	install -m 755 target/release/libair2.$(DYLIB_EXT) "$(DESTDIR)$(PREFIX)/lib/libair2.$(DYLIB_EXT)"
	install -m 755 target/release/air2 "$(DESTDIR)$(PREFIX)/bin/air2"
	sed -e "s|@PREFIX@|$(PREFIX)|g" \
	    -e "s|@VERSION@|$(VERSION)|g" \
	    -e "s|@LIBS_PRIVATE@|$(LIBS_PRIVATE)|g" \
	    air2.pc.in > "$(DESTDIR)$(PREFIX)/lib/pkgconfig/air2.pc"

clean:
	$(CARGO) clean
