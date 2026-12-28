#!/bin/sh
# SPDX-License-Identifier: BSD-3-Clause
# measure.sh CPU_LIBRARY [NOTE]: compares the GPU with this CPU library and prints one raw file for results/.
# It names the model, the versions and the CPU library, and nothing that identifies the computer or its user.
cd "$(dirname "$0")/.." || exit 1
library=$1
[ -r "$library" ] || { echo "measure.sh CPU_LIBRARY [NOTE]" >&2; exit 2; }
echo "# model: $(tr -d '\0' < /sys/firmware/devicetree/base/model 2>/dev/null || cat /sys/class/dmi/id/product_name)"
echo "# kernel: $(uname -r)"
echo "# driver: $(rpm -qa 'mesa*vulkan-drivers' 2>/dev/null || dpkg-query -W mesa-vulkan-drivers)"
echo "# CPU library: ${2:-$(rpm -qf "$library" 2>/dev/null)}, sha256 $(sha256sum "$library" | cut -c1-16)"
echo "# LiftBLAS: $(git rev-parse --short HEAD 2>/dev/null || cat build/revision 2>/dev/null)"
build/liftblas-calibrate ${CALIBRATE:--n} -l "$library"
