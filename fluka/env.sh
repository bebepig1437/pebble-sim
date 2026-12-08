#!/bin/sh
# Source this before running FLUKA on this machine:  . fluka/env.sh
#
# Why this file exists: the Homebrew gfortran-13 that matches the
# fluka-4-5.2.arm-Darwin-gfor13 package is not linked as plain `gfortran`,
# and Homebrew's GCC hardcodes a sysroot (/Library/Developer/CommandLineTools)
# that is not the one installed here. Without both fixes FLUKA's make fails on
# -lSystem, -lz and sys/cdefs.h, and its gfortran flag block is skipped.

# An externally set FLUPRO wins, so a second install can be selected.
FLUKA_ROOT="${FLUKA_ROOT:-${FLUPRO:-$HOME/fluka/fluka4-5.2}}"

# 1. `gfortran` must be the literal name, or config.mk skips every gfortran
#    flag (-ffixed-line-length-132, -fno-automatic, -finit-local-zero, ...).
FLUKA_SHIM="${FLUKA_SHIM:-$HOME/fluka/shim}"
if [ ! -x "$FLUKA_SHIM/gfortran" ]; then
    mkdir -p "$FLUKA_SHIM"
    ln -sf /opt/homebrew/bin/gfortran-13 "$FLUKA_SHIM/gfortran"
fi

# 2. Point the toolchain at the SDK that actually exists.
export SDKROOT="$(xcrun --show-sdk-path)"

export FLUPRO="$FLUKA_ROOT"
export FLUFOR=gfortran
export PATH="$FLUKA_SHIM:$FLUPRO/bin:$PATH"
