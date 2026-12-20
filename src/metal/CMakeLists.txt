# Copyright 2026 CoderDayton
# SPDX-License-Identifier: GPL-3.0-or-later

# Metal's objects on Vulkan, without Objective-C: src/darwin binds them to
# the Metal classes the client sees.
if(NOT TARGET Nightcap::Vulkan)
  message(STATUS "Nightcap: Metal needs the Vulkan path; not built")
  return()
endif()
get_target_property(air_translates nightcap_air NIGHTCAP_TRANSLATES)
if(NOT air_translates)
  message(STATUS "Nightcap: Metal needs the shader translator; not built")
  return()
endif()

add_library(nightcap_metal STATIC
  bindings.cc
  bloom_scale.cc
  capabilities.cc
  command.cc
  encode.cc
  freer.cc
  gpu_timing.cc
  hd530_mods.cc
  host_memory.cc
  layer.cc
  pass_trace.cc
  pipeline.cc
  pixel_format.cc
  buffer_recycler.cc
  buffer_twin.cc
  recorder.cc
  render_scale.cc
  resources.cc
  scene_upscale.cc
  shader.cc
  upload_staging.cc
  layout_book.cc)
add_library(Nightcap::Metal ALIAS nightcap_metal)
target_link_libraries(nightcap_metal
  PUBLIC Nightcap::Vulkan Nightcap::Air Nightcap::UpscaleCamera
  PRIVATE Nightcap::Upscale Nightcap::Trace Nightcap::CompileOptions)
