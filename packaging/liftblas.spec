# SPDX-License-Identifier: BSD-3-Clause
# loaded by its path, never linked: no package may depend on it
%global __provides_exclude_from ^%{_libdir}/liftblas/.*$
Name:           liftblas
Version:        0.2.1
Release:        1%{?dist}
Summary:        Large FP32 and FP64 matrix products on the GPU, behind the usual BLAS calls
License:        BSD-3-Clause
URL:            https://github.com/BL3IP/liftblas
Source0:        %{url}/archive/v%{version}/%{name}-%{version}.tar.gz

ExclusiveArch:  aarch64 x86_64
BuildRequires:  gcc
BuildRequires:  glslang
BuildRequires:  make
BuildRequires:  openblas-devel
BuildRequires:  vulkan-headers
# one test looks whether the library loads it
BuildRequires:  vulkan-loader%{?_isa}
# opened with dlopen() at the first large product
Requires:       vulkan-loader%{?_isa}

%description
LiftBLAS stands in front of the CPU BLAS of one program and runs its large
matrix products (SGEMM and DGEMM) on a GPU with Vulkan cooperative matrices.
The GPU needs no FP64.
Everything else goes to the CPU library as before. It is used for one command
at a time: liftblas COMMAND. Nothing on the system changes by installing it.

%prep
%autosetup

%build
# -O3 as in the Makefile: the measurements in the README were made with it
%make_build PREFIX=%{_prefix} LIBDIR=%{_libdir} CFLAGS="%{optflags} -O3" LDFLAGS="%{build_ldflags}"

%install
%make_install PREFIX=%{_prefix} LIBDIR=%{_libdir} CFLAGS="%{optflags} -O3" LDFLAGS="%{build_ldflags}"

%check
# Without a Vulkan driver: every product must arrive at the CPU library, with the same results. The tests of the GPU need hardware.
%make_build tests PREFIX=%{_prefix} LIBDIR=%{_libdir} CFLAGS="%{optflags} -O3" LDFLAGS="%{build_ldflags}"
VK_DRIVER_FILES=/nonexistent tests/run.sh build/libliftblas.so

%files
%license LICENSE
%doc README.md CHANGELOG.md
%{_bindir}/liftblas
%{_bindir}/liftblas-calibrate
%{_mandir}/man1/liftblas.1*
%{_mandir}/man1/liftblas-calibrate.1*
%dir %{_libdir}/liftblas
%{_libdir}/liftblas/libliftblas.so

%changelog
* Sat Jan 02 2027 BL3IP <230514768+BL3IP@users.noreply.github.com> - 0.2.1-1
- Manual pages, tests while the package is built
- The private library is no longer offered to other packages

* Mon Dec 28 2026 BL3IP <230514768+BL3IP@users.noreply.github.com> - 0.2.0-1
- DGEMM

* Mon Dec 28 2026 BL3IP <230514768+BL3IP@users.noreply.github.com> - 0.1.0-1
- First version
