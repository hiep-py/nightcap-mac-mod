# Local Fedora 45 builder for nightcap-mac-mod (adds glslc for shader rebuilds)
ARG BASE=fedora:45
FROM ${BASE}
RUN dnf -y install --setopt=install_weak_deps=False \
      gcc-c++ cmake ninja-build git pkgconf python3 file rpm-build ccache \
      clang lld llvm-devel glslc \
      json-devel openxr-devel spirv-headers-devel vulkan-headers vulkan-loader-devel VulkanMemoryAllocator-devel \
      SDL3-devel SDL3_ttf-devel libcurl-devel openssl-devel libyaml-devel libpng-devel \
      elfutils-libelf-devel minizip-ng-compat-devel zlib-ng-compat-devel fontconfig-devel \
      freetype-devel glib2-devel gtk4-devel webkitgtk6.0-devel libsecret-devel ffmpeg-free-devel \
      qt6-qtbase-devel qt6-qtbase-private-devel qt6-qtdeclarative-devel qt6-qtshadertools-devel qt6-qtsvg-devel \
      qt6-qtwayland-devel kf6-kirigami-devel kf6-kwindowsystem-devel \
 && dnf clean all
