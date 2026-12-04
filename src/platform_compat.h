#ifndef SO4_PLATFORM_COMPAT_H
#define SO4_PLATFORM_COMPAT_H

#if defined(_MSC_VER)
#define SO4_ALIGNED(n) __declspec(align(n))
#if !defined(__clang__) && !defined(__restrict__)
#define __restrict__ __restrict
#endif
#else
#define SO4_ALIGNED(n) __attribute__((aligned(n)))
#endif

#endif
