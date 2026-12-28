# make, make check, make install PREFIX=/usr DESTDIR=...
CC ?= cc
CFLAGS ?= -O3 -g
PREFIX ?= /usr/local
LIBDIR ?= $(PREFIX)/lib
GLSLANG ?= $(shell command -v glslangValidator || command -v glslang)
FLAGS = -std=gnu17 -Wall -Wextra -Wshadow -fvisibility=hidden -fPIC -pthread -Ibuild -Isrc
CORE = config threads profile gemm gpu device
CORE_OBJECTS = $(CORE:%=build/%.o)
