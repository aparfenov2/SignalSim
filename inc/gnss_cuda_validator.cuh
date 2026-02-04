#pragma once
#include <cuda_runtime.h>

// Device-compatible complex number (matches host layout)
struct __align__(16) complex_number_dev {
    double real;
    double imag;
    __device__ complex_number_dev operator*(const complex_number_dev & o) const {
        return { real * o.real - imag * o.imag, real * o.imag + imag * o.real };
    }
    __device__ complex_number_dev operator*(double s) const {
        return { real * s, imag * s };
    }
    __device__ complex_number_dev operator+(const complex_number_dev & o) const {
        return { real + o.real, imag + o.imag };
    }
    __device__ complex_number_dev operator-() const {
        return { -real, -imag };
    }
};

void InitializeGpuLut();

bool process_segment_on_gpu(
    const std::vector<int>& h_data_prn,
    const std::vector<int>& h_pilot_prn,
    double start_chip,
    double chip_step,
    unsigned int start_phase,
    int phase_step,
    complex_number data_signal,
    complex_number pilot_signal,
    int data_length,
    int pilot_length,
    unsigned int prn_attr,
    int segment_start_idx,
    int segment_len,
    double amp,
    complex_number_dev* d_output_full  // full output buffer on device
);