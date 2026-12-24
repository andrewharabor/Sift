ARCH  ?= native
MODE  ?= release
NUMA ?= off

BUILD_DIR := build/$(ARCH)

ENGINE_SRCS := src/main.cpp src/pyrrhic/tbprobe.cpp
ENGINE_OBJS := $(ENGINE_SRCS:%.cpp=$(BUILD_DIR)/%.o)
ENGINE_DEPS := $(ENGINE_OBJS:%.o=%.d)

PERM_SRCS := tools/permute.cpp
PERM_OBJS := $(PERM_SRCS:%.cpp=$(BUILD_DIR)/%.o)
PERM_DEPS := $(PERM_OBJS:%.o=%.d)

recsearch = $(foreach d,$(wildcard $(1:=/*)),$(call recsearch,$d,$2) $(filter $(subst *,%,$2),$d))
FILE_DIRS := src tools
FILE_EXTS := cpp hpp c h
FILES := $(foreach dir,$(FILE_DIRS),$(foreach ext,$(FILE_EXTS),$(call recsearch,$(dir),*.$(ext))))

CPP_FLAGS := -MMD -MP -Isrc
CXX_FLAGS := -std=c++20 -pedantic -Wall -Wextra -Wshadow -Wconversion -fdiagnostics-color=always
LD_FLAGS :=

CXX ?= clang++
CXX_VERSION := $(shell $(CXX) --version)
ifeq ($(findstring clang,$(CXX_VERSION)),)
    $(info ==> WARNING: unsupported compiler, use clang++ instead!)
endif

ifeq ($(OS),Windows_NT)
    DETECTED_OS := Windows
else
    DETECTED_OS := $(shell uname)
endif

$(info ==> Detected OS: $(DETECTED_OS))

ifeq ($(DETECTED_OS),Windows)
    VERSION := $(shell type version.txt)
else
    VERSION := $(shell cat version.txt)
endif

CPP_FLAGS += -DVERSION=$(VERSION)

$(info ==> Build version: $(VERSION))
$(info ==> Build architecture: $(ARCH))
$(info ==> Build mode: $(MODE))
$(info ==> NUMA support: $(NUMA))

ifeq ($(DETECTED_OS),Windows)
    NETWORK_NAME := $(shell type network.txt)
else
    NETWORK_NAME := $(shell cat network.txt)
endif

NETWORK_FILE := $(NETWORK_NAME).nnue
PERMED_NETWORK_FILE := $(NETWORK_NAME)-$(ARCH).nnue

$(info ==> Network: $(NETWORK_NAME))

CPP_FLAGS += -DNETWORK_FILE=$(PERMED_NETWORK_FILE)

ifeq ($(DETECTED_OS),Windows)
    ENGINE_EXEC := Sift-$(VERSION)-$(ARCH).exe
    PERM_EXEC := permute-$(VERSION)-$(ARCH).exe
    MKDIR = mkdir
    RM_FILE = del /f /q
    RM_DIR = rmdir /s /q
    SEP = \\
else
    ENGINE_EXEC := Sift-$(VERSION)-$(ARCH)
    PERM_EXEC := permute-$(VERSION)-$(ARCH)
    MKDIR = mkdir -p
    RM_FILE = rm -f
    RM_DIR = rm -rf
    SEP = /
endif

ifneq ($(strip $(EXE)),)
    ENGINE_EXEC := $(EXE)
endif

PROPERTIES = $(shell echo | $(CXX) -march=native -E -dM -)
ifeq ($(ARCH),native)
    $(info ==> Detected architecture properties:)
    CXX_FLAGS += -march=native
    ifneq ($(findstring __AVX512F__, $(PROPERTIES)),)
        ifneq ($(findstring __AVX512BW__, $(PROPERTIES)),)
            $(info ==>     AVX-512)
            CPP_FLAGS += -DUSE_AVX512
        else ifneq ($(findstring __AVX512VNNI__, $(PROPERTIES)),)
        $(info ==>     AVX-512)
        CPP_FLAGS += -DUSE_AVX512
        endif
    endif
    ifneq ($(findstring __AVX512VNNI__, $(PROPERTIES)),)
        $(info ==>     AVX-512 VNNI)
        CPP_FLAGS += -DUSE_VNNI512
    endif
    ifneq ($(findstring __AVX512VBMI2__, $(PROPERTIES)),)
        $(info ==>     AVX-512 VBMI2)
        CPP_FLAGS += -DUSE_VBMI2
    endif
    ifneq ($(findstring __AVX512VBMI__, $(PROPERTIES)),)
        $(info ==>     AVX-512 VBMI)
        CPP_FLAGS += -DUSE_VBMI
    endif
    ifneq ($(findstring __AVX2__, $(PROPERTIES)),)
        $(info ==>     AVX2)
        CPP_FLAGS += -DUSE_AVX2
    endif
    ifneq ($(findstring __BMI2__, $(PROPERTIES)),)
        ifeq ($(findstring __znver1, $(PROPERTIES)),)
            ifeq ($(findstring __znver2, $(PROPERTIES)),)
                $(info ==>     BMI2)
                $(info ==>     PEXT)
                CPP_FLAGS += -DUSE_BMI2 -DUSE_PEXT
            endif
        endif
    endif
    ifneq ($(findstring __POPCNT__, $(PROPERTIES)),)
        $(info ==>     POPCNT)
        CPP_FLAGS += -DUSE_POPCNT
    endif
    ifneq ($(findstring __ARM_NEON, $(PROPERTIES)),)
        $(info ==>     ARM NEON)
        CPP_FLAGS += -DUSE_NEON
    endif
    ifneq ($(findstring __ARM_FEATURE_DOTPROD, $(PROPERTIES)),)
        $(info ==>     ARM NEON DOTPROD)
        CPP_FLAGS += -DUSE_NEON_DOTPROD
    endif
else ifeq ($(ARCH),avx512)
    CXX_FLAGS += -march=icelake-client -mtune=znver4
    CPP_FLAGS += -DUSE_AVX512 -DUSE_VNNI512 -DUSE_VBMI2 -DUSE_VBMI -DUSE_AVX2 -DUSE_BMI2 -DUSE_PEXT -DUSE_POPCNT
else ifeq ($(ARCH),avx2_bmi2)
    CXX_FLAGS += -march=haswell -mtune=znver3
    CPP_FLAGS +=  -DUSE_AVX2 -DUSE_BMI2 -DUSE_PEXT -DUSE_POPCNT
else ifeq ($(ARCH),zen2)
    CXX_FLAGS += -march=bdver4 -mno-tbm -mno-sse4a -mtune=znver2
    CPP_FLAGS += -DUSE_AVX2 -DUSE_POPCNT
else ifeq ($(ARCH),armv8_4)
    CXX_FLAGS += -march=armv8.4-a
    CPP_FLAGS += -DUSE_NEON -DUSE_NEON_DOTPROD
else ifeq ($(ARCH),apple_m1)
    CXX_FLAGS += -mcpu=apple-m1 --target=arm64-apple-macos11
    CPP_FLAGS += -DUSE_NEON -DUSE_NEON_DOTPROD
endif

ifeq ($(DETECTED_OS),Windows)
    CXX_FLAGS += -static
else
    CXX_FLAGS += -pthread
    LD_FLAGS  += -pthread
endif

ifeq ($(DETECTED_OS),Darwin)
    LD_FLAGS += -fuse-ld=lld
endif

ifeq ($(MODE),release)
    CXX_FLAGS += -O3 -DNDEBUG -funroll-loops
    ifneq ($(DETECTED_OS),Windows)
        CXX_FLAGS += -flto
        LD_FLAGS  += -flto
    endif
else ifeq ($(MODE),tune)
    CXX_FLAGS += -O3 -DNDEBUG -funroll-loops
    CPP_FLAGS += -DEXTERNAL_TUNE
    ifneq ($(DETECTED_OS),Windows)
        CXX_FLAGS += -flto
        LD_FLAGS  += -flto
    endif
else ifeq ($(MODE),debug)
    CXX_FLAGS += -O0 -g3 -fsanitize=undefined,address -fno-omit-frame-pointer
    LD_FLAGS  += -fsanitize=undefined,address
endif

ifeq ($(NUMA),on)
    CPP_FLAGS += -DUSE_NUMA
    LD_FLAGS  += -lnuma
endif

-include $(ENGINE_DEPS)
-include $(PERM_DEPS)

$(ENGINE_EXEC): $(PERMED_NETWORK_FILE) $(ENGINE_OBJS)
	$(CXX) $(CXX_FLAGS) $(ENGINE_OBJS) -o $@ $(LD_FLAGS)

$(PERMED_NETWORK_FILE): $(PERM_EXEC)
ifeq ($(DETECTED_OS),Windows)
	.\$(PERM_EXEC) $(NETWORK_FILE) $(PERMED_NETWORK_FILE)
else
	./$(PERM_EXEC) $(NETWORK_FILE) $(PERMED_NETWORK_FILE)
endif

$(PERM_EXEC): $(NETWORK_FILE) $(PERM_OBJS)
	$(CXX) $(CXX_FLAGS) $(PERM_OBJS) -o $@ $(LD_FLAGS)

$(NETWORK_FILE):
	curl -sOL https://github.com/andrewharabor/Sift-Nets/releases/download/$(NETWORK_NAME)/$(NETWORK_FILE)

$(BUILD_DIR)/src/main.o: $(PERMED_NETWORK_FILE)

$(BUILD_DIR)/src/pyrrhic/tbprobe.o: CXX_FLAGS += -Wno-conversion

$(BUILD_DIR)/%.o: %.cpp
ifeq ($(DETECTED_OS),Windows)
	if not exist "$(subst /,$(SEP),$(dir $@))" mkdir "$(subst /,$(SEP),$(dir $@))"
else
	$(MKDIR) "$(subst /,$(SEP),$(dir $@))"
endif
	$(CXX) $(CPP_FLAGS) $(CXX_FLAGS) -c $< -o $@

.DEFAULT_GOAL := engine

.PHONY: engine
engine: $(ENGINE_EXEC)

.PHONY: format
format: $(FILES)
	clang-format -i --verbose $^

.PHONY: clean
clean:
	$(RM_FILE) Sift-*
	$(RM_FILE) permute-*
	$(RM_DIR) build

.PHONY: help
help:
	@echo "Usage: make <TARGET> <ARCH=[native|avx512|avx2_bmi2|zen2|armv8_4|apple_m1]> <MODE=[release|tune|debug]> <NUMA=[off|on]>"
	@echo "Targets:"
	@echo "  engine"
	@echo "  format"
	@echo "  clean"
	@echo "  help"
