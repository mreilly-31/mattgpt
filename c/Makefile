CC ?= clang
CXX ?= clang++
UNAME_S := $(shell uname -s)

CFLAGS := -O3 -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -fno-math-errno
OBJCXXFLAGS := -O3 -std=c++17 -Wall -Wextra -fobjc-arc -fno-exceptions -fno-math-errno
LDFLAGS := -lm
METAL_OBJ :=

ifeq ($(UNAME_S),Darwin)
  CFLAGS += -DUSE_ACCELERATE -DACCELERATE_NEW_LAPACK -DUSE_GCD -DUSE_METAL -fblocks
  LDFLAGS += -lc++ -framework Accelerate -framework Foundation -framework Metal -framework MetalPerformanceShaders
  METAL_OBJ := metal_backend.o
  SHARED_EXT := dylib
else
  SHARED_EXT := so
  ifeq ($(USE_OPENBLAS),1)
    CFLAGS += -DUSE_OPENBLAS
    LDFLAGS += -lopenblas
  endif
endif

all: mattgpt bpe libbpe libglassbox

metal_backend.o: metal_backend.mm metal_backend.h
	$(CXX) $(OBJCXXFLAGS) -c metal_backend.mm -o metal_backend.o

mattgpt: mattgpt.c bpe.h metal_backend.h $(METAL_OBJ)
	$(CC) $(CFLAGS) mattgpt.c $(METAL_OBJ) -o mattgpt $(LDFLAGS)

bpe: bpe.c bpe.h
	$(CC) -O3 -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -fno-math-errno bpe.c -o bpe -lm

libbpe: bpe_lib.c bpe.h
	$(CC) -O3 -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -fno-math-errno -shared -fPIC bpe_lib.c -o libbpe.$(SHARED_EXT) -lm

libglassbox: glassbox_lib.c mattgpt.c bpe.h metal_backend.h $(METAL_OBJ)
	$(CC) $(CFLAGS) -Wno-unused-function -shared -fPIC glassbox_lib.c $(METAL_OBJ) -o libglassbox.$(SHARED_EXT) $(LDFLAGS)

test_grad: test_grad.c mattgpt.c bpe.h metal_backend.h $(METAL_OBJ)
	$(CC) $(CFLAGS) -Wno-unused-function test_grad.c $(METAL_OBJ) -o test_grad $(LDFLAGS)

test: test_grad
	./test_grad

clean:
	rm -f mattgpt bpe test_grad metal_backend.o libbpe.so libbpe.dylib libglassbox.so libglassbox.dylib

.PHONY: all libbpe libglassbox test clean
