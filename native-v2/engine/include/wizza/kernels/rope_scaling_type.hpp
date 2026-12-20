// The rope scaling kind and the host/device qualifier of the rope-scaling maths (shared by rope_scaling.hpp and rope_yarn_math.hpp).
#pragma once

#ifndef WIZZA_ROPE_SCALING_HD
#if defined(__CUDACC__) || defined(__HIPCC__)
#define WIZZA_ROPE_SCALING_HD __host__ __device__
#else
#define WIZZA_ROPE_SCALING_HD
#endif
#endif

namespace wizza::kernels {

enum class RopeScalingType { None, Linear, YaRN };

}  // namespace wizza::kernels
