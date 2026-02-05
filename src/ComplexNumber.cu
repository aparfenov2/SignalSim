//----------------------------------------------------------------------
// ComplexNumber.h:
//   complex number operator implementation
//
//          Copyright (C) 2020-2029 by Jun Mo, All rights reserved.
//
//----------------------------------------------------------------------

#include <math.h>
#include "ComplexNumber.h"

__host__ __device__ complex_number::complex_number(double real_part, double imag_part) : real(real_part), imag(imag_part)
{
}

__host__ __device__ complex_number complex_number::operator + (const complex_number data) const
{
	complex_number result = *this;
	result += data;
	return result;
}

__host__ __device__ void complex_number::operator += (const complex_number data)
{
	this->real += data.real;
	this->imag += data.imag;
}

__host__ __device__ complex_number complex_number::operator - (const complex_number data) const
{
	complex_number result = *this;
	result -= data;
	return result;
}

__host__ __device__ void complex_number::operator -= (const complex_number data)
{
	this->real -= data.real;
	this->imag -= data.imag;
}

__host__ __device__ complex_number complex_number::operator * (const complex_number data) const
{
	complex_number result = *this;
	result *= data;
	return result;
}

__host__ __device__ void complex_number::operator *= (const complex_number data)
{
	complex_number temp = *this;

	this->real = temp.real * data.real - temp.imag * data.imag;
	this->imag = temp.real * data.imag + temp.imag * data.real;
}

__host__ __device__ complex_number complex_number::operator * (const double data)
{
	complex_number result = *this;
	result *= data;
	return result;
}

__host__ __device__ void complex_number::operator *= (const double data)
{
	complex_number temp = *this;

	this->real = temp.real * data;
	this->imag = temp.imag * data;
}

__host__ __device__ double complex_number::abs()
{
	return sqrt(this->real * this->real + this->imag * this->imag);
}

__host__ __device__ complex_number complex_number::conj()
{
	return complex_number(real, -imag);
}
