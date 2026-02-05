//----------------------------------------------------------------------
// ComplexNumber.h:
//   Definition of complex number and operators
//
//          Copyright (C) 2020-2029 by Jun Mo, All rights reserved.
//
//----------------------------------------------------------------------

#if !defined (__COMPLEX_NUMBER_H__)
#define __COMPLEX_NUMBER_H__

#include <cuda_runtime.h>

class __align__(16) complex_number
{
public:
	double real;
	double imag;

	__host__ __device__ complex_number() { real = imag = 0.; };
	__host__ __device__ complex_number(double real_part, double imag_part);
	__host__ __device__ complex_number operator + (const complex_number data) const;
	__host__ __device__ void operator += (const complex_number data);
	__host__ __device__ complex_number operator - (const complex_number data) const;
	__host__ __device__ void operator -= (const complex_number data);
	__host__ __device__ complex_number operator * (const complex_number data) const;
	__host__ __device__ void operator *= (const complex_number data);
	__host__ __device__ complex_number operator * (const double data);
	__host__ __device__ void operator *= (const double data);
	__host__ __device__ complex_number operator -() const { return complex_number(-real, -imag); };
	__host__ __device__ double abs();
	__host__ __device__ complex_number conj();
};

#endif //!defined(__COMPLEX_NUMBER_H__)
