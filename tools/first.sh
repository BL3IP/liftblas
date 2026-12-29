#!/bin/sh
# SPDX-License-Identifier: BSD-3-Clause
# first.sh: what the first products cost, in five programs with a filled shader cache of Mesa and in five without the cache
cd "$(dirname "$0")/.." || exit 1
echo "# LiftBLAS: $(git rev-parse --short HEAD 2>/dev/null || cat build/revision 2>/dev/null)"
echo "# driver: $(rpm -qa 'mesa*vulkan-drivers' 2>/dev/null || dpkg-query -W mesa-vulkan-drivers)"
build/first > /dev/null || exit 1 # fills the cache
for cache in filled off; do
	[ $cache = off ] && export MESA_SHADER_CACHE_DISABLE=true
	for program in 1 2 3 4 5; do
		echo "# shader cache $cache, program $program"
		build/first || exit 1
	done
done
