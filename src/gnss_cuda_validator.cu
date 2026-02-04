// gnss_cuda_validator.cu
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <memory>
#include <algorithm>

#include "BasicTypes.h"
#include "ComplexNumber.h"
#include "NavBit.h"
#include "ConstVal.h"

#include <cuda_runtime.h>
#include <gnss_cuda_validator.cuh>

// Constants from logging code
constexpr uint32_t HEADER_MAGIC_INIT = 0xC0DE0006;
constexpr uint32_t HEADER_MAGIC_GETIF = 0xC0DE0007;
constexpr uint32_t HEADER_MAGIC_SAMPLE = 0xC0DE0008;

#define PRN_ATTRIBUTE_BOC 1
#define PRN_ATTRIBUTE_TMD 2


// In FastMath.h - modify these constants
static constexpr int TRIG_LUT_DEPTH = 16;  // Was 16 → now 4096 entries
static constexpr int TRIG_LUT_SIZE = 1 << TRIG_LUT_DEPTH; // 4096

// Total size = (4096 + 1024) * sizeof(double) = 5120 * 4 = 20,480 bytes = 20 KB ✓

// Mirror the LUT structure from FastMath
__device__ double d_fastmath_sin_lut[TRIG_LUT_SIZE + TRIG_LUT_SIZE / 4];

// Device-only FastRotate using constant memory
__device__ __forceinline__ complex_number_dev FastRotateGPU(unsigned int angle_index) {
    // Replicate the exact same bit-shift logic as CPU version
    unsigned int idx = angle_index >> (32 - TRIG_LUT_DEPTH);
    // Bounds check (should be safe due to bit masking in CPU version)
    idx &= (TRIG_LUT_SIZE - 1);
    
    double cos_val = d_fastmath_sin_lut[idx + TRIG_LUT_SIZE / 4];
    double sin_val = d_fastmath_sin_lut[idx];
    return {cos_val, sin_val};
}

// Host function to initialize GPU LUT (call once before kernel launches)
void InitializeGpuLut() {
    static bool gpu_lut_initialized = false;
    if (!gpu_lut_initialized) {
        // Get pointer to CPU LUT (requires exposing it - see note below)
        // Since we can't modify FastMath, we'll reconstruct the LUT
        double* h_lut = new double[TRIG_LUT_SIZE + TRIG_LUT_SIZE / 4];
        for (int i = 0; i < TRIG_LUT_SIZE + TRIG_LUT_SIZE / 4; i++) {
            double angle = (PI2 * i) / TRIG_LUT_SIZE;
            h_lut[i] = sin(angle);
        }

        // Copy to GPU constant memory
        cudaMemcpyToSymbol(
            d_fastmath_sin_lut,
            h_lut,
            sizeof(double) * (TRIG_LUT_SIZE + TRIG_LUT_SIZE / 4)
        );
        delete[] h_lut;
        gpu_lut_initialized = true;
    }
}

// Segment definition
struct SampleRecord {
    int index;
    double chip_in;
    int signal_changed;
    GNSS_TIME new_time;
    complex_number new_data_signal;
    complex_number new_pilot_signal;
    complex_number ref_prn;
    unsigned int phase_in;
    complex_number ref_rot;
    complex_number ref_final;
};

// CUDA kernel: process one homogeneous segment
__global__ void generate_gnss_segment(
    complex_number_dev* output,
    const int* __restrict__ data_prn,
    const int* __restrict__ pilot_prn,
    double start_chip,
    double chip_step,
    unsigned int start_phase,
    int phase_step,
    complex_number_dev data_signal,
    complex_number_dev pilot_signal,
    int data_length,
    int pilot_length,
    unsigned int prn_attr,
    int segment_start_idx,
    int segment_len,
    double amp
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= segment_len) return;

    int global_idx = segment_start_idx + tid;
    double chip = start_chip + tid * chip_step;
    int chip_count = static_cast<int>(chip);

    int is_boc = prn_attr & PRN_ATTRIBUTE_BOC;
    int is_l2c = prn_attr & PRN_ATTRIBUTE_TMD;

    // Data PRN
    int data_chip = chip_count % data_length;
    if (is_boc || is_l2c) data_chip >>= 1;
    complex_number_dev prn_val = data_prn[data_chip] ? -data_signal : data_signal;

    // Pilot PRN (if exists)
    if (pilot_prn) {
        int pilot_chip = chip_count % pilot_length;
        if (is_boc || is_l2c) pilot_chip >>= 1;

        if (is_l2c && (chip_count & 1)) {
            // L2CL replaces data channel
            prn_val = pilot_prn[pilot_chip] ? -pilot_signal : pilot_signal;
        } else {
            prn_val = prn_val + (pilot_prn[pilot_chip] ? -pilot_signal : pilot_signal);
        }
    }

    // BOC sign flip on odd chips
    if (is_boc && (chip_count & 1)) {
        prn_val.real = -prn_val.real;
        prn_val.imag = -prn_val.imag;
    }

    // Carrier rotation
    unsigned int phase = start_phase + tid * phase_step;
    complex_number_dev rot = FastRotateGPU(phase);

    // Final sample
    complex_number_dev result = prn_val * rot;
    result.real *= amp;
    result.imag *= amp;

    output[global_idx] = result;
}

// Host-side segment processor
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
) {
    // Allocate device memory for this segment's inputs
    int* d_data_prn = nullptr;
    int* d_pilot_prn = nullptr;
    cudaMalloc(&d_data_prn, data_length * sizeof(int));
    cudaMemcpy(d_data_prn, h_data_prn.data(), data_length * sizeof(int), cudaMemcpyHostToDevice);

    if (!h_pilot_prn.empty()) {
        cudaMalloc(&d_pilot_prn, pilot_length * sizeof(int));
        cudaMemcpy(d_pilot_prn, h_pilot_prn.data(), pilot_length * sizeof(int), cudaMemcpyHostToDevice);
    }

    // Convert host complex to device layout
    complex_number_dev d_data_signal{data_signal.real, data_signal.imag};
    complex_number_dev d_pilot_signal{pilot_signal.real, pilot_signal.imag};

    // Launch kernel
    const int block_size = 256;
    int grid_size = (segment_len + block_size - 1) / block_size;

    generate_gnss_segment<<<grid_size, block_size>>>(
        d_output_full,
        d_data_prn,
        d_pilot_prn,
        start_chip,
        chip_step,
        start_phase,
        phase_step,
        d_data_signal,
        d_pilot_signal,
        data_length,
        pilot_length,
        prn_attr,
        segment_start_idx,
        segment_len,
        amp
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "CUDA kernel launch failed: " << cudaGetErrorString(err) << "\n";
        cudaFree(d_data_prn);
        if (d_pilot_prn) cudaFree(d_pilot_prn);
        return false;
    }

    cudaDeviceSynchronize();

    // Cleanup
    cudaFree(d_data_prn);
    if (d_pilot_prn) cudaFree(d_pilot_prn);

    return true;
}

// ------------------------------------------------------------
// Minimal PrnGenerate (only stores arrays)
struct PrnAttributeDev {
    int ChipRate;
    int DataPeriod;
    int PilotPeriod;
    unsigned int Attribute;
};

class PrnGenerateDev {
public:
    PrnAttributeDev Attribute;
    std::vector<int> DataPrn;
    std::vector<int> PilotPrn;
};

// ------------------------------------------------------------
class CSatIfSignalValidator {
public:
    int SampleNumber;
    int DataLength;
    int PilotLength;
    PrnGenerateDev PrnSequence;
    GNSS_TIME SignalTime;
    complex_number DataSignal, PilotSignal;
};

// ------------------------------------------------------------
bool validate_file(const char* filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        std::cerr << "Cannot open " << filename << "\n";
        return false;
    }

    static std::unique_ptr<CSatIfSignalValidator> current_sat;
    uint32_t magic;

    // Initialize FastMath LUT on GPU
    InitializeGpuLut();

    while (file.read(reinterpret_cast<char*>(&magic), sizeof(magic))) {
        if (magic == HEADER_MAGIC_INIT) {
            // Read init block
            int32_t size_int, size_double;
            file.read(reinterpret_cast<char*>(&size_int), sizeof(size_int));
            file.read(reinterpret_cast<char*>(&size_double), sizeof(size_double));

            if (size_int != sizeof(int) || size_double != sizeof(double)) {
                std::cerr << "Incompatible type sizes!\n";
                return false;
            }

            auto sat = std::make_unique<CSatIfSignalValidator>();
            file.read(reinterpret_cast<char*>(&sat->DataLength), sizeof(sat->DataLength));
            file.read(reinterpret_cast<char*>(&sat->PilotLength), sizeof(sat->PilotLength));
            file.read(reinterpret_cast<char*>(&sat->SampleNumber), sizeof(sat->SampleNumber));

            // Read PRN attributes
            file.read(reinterpret_cast<char*>(&sat->PrnSequence.Attribute.Attribute), sizeof(int));
            int* pilot_prn_ptr = nullptr;
            file.read(reinterpret_cast<char*>(&pilot_prn_ptr), sizeof(pilot_prn_ptr));
            bool has_pilot = (pilot_prn_ptr != nullptr);

            // Read DataPrn
            sat->PrnSequence.DataPrn.resize(sat->DataLength);
            file.read(reinterpret_cast<char*>(sat->PrnSequence.DataPrn.data()), sizeof(int) * sat->DataLength);

            // Read PilotPrn if present
            if (has_pilot) {
                sat->PrnSequence.PilotPrn.resize(sat->PilotLength);
                file.read(reinterpret_cast<char*>(sat->PrnSequence.PilotPrn.data()), sizeof(int) * sat->PilotLength);
            }

            current_sat = std::move(sat);
        }
        else if (magic == HEADER_MAGIC_GETIF) {
            if (!current_sat) {
                std::cerr << "GETIF without INIT!\n";
                return false;
            }
            auto& sat = *current_sat;

            file.read(reinterpret_cast<char*>(&sat.SignalTime), sizeof(sat.SignalTime));
            file.read(reinterpret_cast<char*>(&sat.DataSignal), sizeof(sat.DataSignal));
            file.read(reinterpret_cast<char*>(&sat.PilotSignal), sizeof(sat.PilotSignal));

            double Amp, CodeStep;
            int IntPhaseStep;
            file.read(reinterpret_cast<char*>(&Amp), sizeof(Amp));
            file.read(reinterpret_cast<char*>(&CodeStep), sizeof(CodeStep));
            file.read(reinterpret_cast<char*>(&IntPhaseStep), sizeof(IntPhaseStep));

            // Read all sample records first to detect segments
            std::vector<SampleRecord> samples(sat.SampleNumber);

            for (int i = 0; i < sat.SampleNumber; ++i) {
                uint32_t sample_magic;
                file.read(reinterpret_cast<char*>(&sample_magic), sizeof(sample_magic));
                if (sample_magic != HEADER_MAGIC_SAMPLE) {
                    std::cerr << "Expected SAMPLE magic at sample " << i << "\n";
                    return false;
                }

                int idx;
                file.read(reinterpret_cast<char*>(&idx), sizeof(idx));
                if (idx != i) {
                    std::cerr << "Sample index mismatch: expected " << i << ", got " << idx << "\n";
                    return false;
                }

                double cur_chip_val;
                file.read(reinterpret_cast<char*>(&cur_chip_val), sizeof(cur_chip_val));
                samples[i].chip_in = cur_chip_val;

                file.read(reinterpret_cast<char*>(&samples[i].signal_changed), sizeof(samples[i].signal_changed));
                if (samples[i].signal_changed) {
                    file.read(reinterpret_cast<char*>(&samples[i].new_time), sizeof(samples[i].new_time));
                    file.read(reinterpret_cast<char*>(&samples[i].new_data_signal), sizeof(samples[i].new_data_signal));
                    file.read(reinterpret_cast<char*>(&samples[i].new_pilot_signal), sizeof(samples[i].new_pilot_signal));
                }

                file.read(reinterpret_cast<char*>(&samples[i].ref_prn), sizeof(samples[i].ref_prn));
                file.read(reinterpret_cast<char*>(&samples[i].phase_in), sizeof(samples[i].phase_in));
                file.read(reinterpret_cast<char*>(&samples[i].ref_rot), sizeof(samples[i].ref_rot));
                file.read(reinterpret_cast<char*>(&samples[i].ref_final), sizeof(samples[i].ref_final));

                samples[i].index = i;
            }

            // Allocate full output buffer on host (instead of GPU)
            std::vector<complex_number_dev> h_output_full(sat.SampleNumber);
            // Allocate full output buffer on device
            complex_number_dev* d_output_full;
            cudaMalloc(&d_output_full, sat.SampleNumber * sizeof(complex_number_dev));

            // ---- STEP 1: Extract initial state ----
            double initial_CurChip = samples[0].chip_in;
            unsigned int initial_CurIntPhase = samples[0].phase_in;

            // ---- STEP 2: Compute segment boundaries from first principles ----
            std::vector<bool> inferred_signal_changed(sat.SampleNumber, false);
            std::vector<int> segment_starts;
            segment_starts.push_back(0); // first segment always starts at sample 0

            double cur_chip = initial_CurChip;

            // Detect wraps AFTER each sample (affects next sample)
            for (int i = 0; i < sat.SampleNumber - 1; ++i) {
                int chip_before = static_cast<int>(cur_chip) % sat.DataLength;
                double next_chip = cur_chip + CodeStep;
                int chip_after = static_cast<int>(next_chip) % sat.DataLength;

                // Wrap detected if chip index decreased (crossed DataLength boundary)
                // This matches the original condition: ((int)CurChip % DataLength) < DataChip
                if (chip_after < chip_before) {
                    inferred_signal_changed[i] = true;   // ← Wrap AFTER sample i (matches trace format)
                    segment_starts.push_back(i + 1);     // ← New segment starts at sample i+1
                }

                cur_chip = next_chip;
            }
            segment_starts.push_back(sat.SampleNumber); // end marker

            // ---- STEP 3: Validate inferred boundaries against trace ----
            bool boundary_match = true;
            for (int i = 0; i < sat.SampleNumber; ++i) {
                if (inferred_signal_changed[i] != (bool)samples[i].signal_changed) {
                    std::cerr << "⚠️ Boundary mismatch at sample " << i 
                              << ": inferred=" << inferred_signal_changed[i]
                              << ", trace=" << samples[i].signal_changed << "\n";
                    boundary_match = false;
                }
            }
            if (!boundary_match) {
                std::cerr << "❌ Segment boundary detection does not match trace!\n";
                // For debugging: show surrounding samples
                int dbg_start = std::max(0, 5915);
                int dbg_end = std::min(sat.SampleNumber, 5925);
                std::cerr << "Debug window (samples " << dbg_start << "-" << dbg_end << "):\n";
                for (int i = dbg_start; i < dbg_end; ++i) {
                    int chip_before = static_cast<int>(initial_CurChip + i * CodeStep) % sat.DataLength;
                    int chip_after = static_cast<int>(initial_CurChip + (i+1) * CodeStep) % sat.DataLength;
                    std::cerr << "  [" << i << "] chip_before=" << chip_before 
                              << " → chip_after=" << chip_after
                              << " | trace=" << samples[i].signal_changed
                              << " | inferred=" << inferred_signal_changed[i] << "\n";
                }
                return false;
            }

            // ---- STEP 4: Process each homogeneous segment ----

            // Initial signals for first segment
            complex_number current_data_signal = sat.DataSignal;
            complex_number current_pilot_signal = sat.PilotSignal;

            for (size_t seg_idx = 0; seg_idx < segment_starts.size() - 1; ++seg_idx) {
                int start_idx = segment_starts[seg_idx];
                int end_idx = segment_starts[seg_idx + 1];
                int seg_len = end_idx - start_idx;

                // For segments after the first, update signals using trace values
                // (We validated boundaries, so we trust trace for signal VALUES only)
                if (start_idx > 0) {
                    // Signal was updated AFTER sample (start_idx - 1)
                    current_data_signal = samples[start_idx - 1].new_data_signal;
                    current_pilot_signal = samples[start_idx - 1].new_pilot_signal;
                }

                // Compute starting chip/phase for this segment
                double seg_start_chip = initial_CurChip + start_idx * CodeStep;
                unsigned int seg_start_phase = initial_CurIntPhase + start_idx * IntPhaseStep;

                // Process homogeneous segment
                if (!process_segment_on_gpu(
                    sat.PrnSequence.DataPrn,
                    sat.PrnSequence.PilotPrn,
                    seg_start_chip,
                    CodeStep,
                    seg_start_phase,
                    IntPhaseStep,
                    current_data_signal,
                    current_pilot_signal,
                    sat.DataLength,
                    sat.PilotLength,
                    sat.PrnSequence.Attribute.Attribute,
                    start_idx,
                    seg_len,
                    Amp,
                    d_output_full
                )) {
                    cudaFree(d_output_full);
                    return false;
                }
            }

            // Copy full result back to host
            cudaMemcpy(h_output_full.data(), d_output_full, sat.SampleNumber * sizeof(complex_number_dev), cudaMemcpyDeviceToHost);
            cudaFree(d_output_full);

            // Validate against reference
            const double eps = 1e-9; // tolerance for double
            bool all_match = true;
            for (int i = 0; i < sat.SampleNumber; ++i) {
                const auto& ref = samples[i].ref_final;
                const auto& gpu = h_output_full[i];
                if (std::abs(gpu.real - ref.real) > eps || std::abs(gpu.imag - ref.imag) > eps) {
                    std::cerr << "❌ Mismatch at sample " << i
                              << ": GPU=(" << gpu.real << "," << gpu.imag << ")"
                              << " vs REF=(" << ref.real << "," << ref.imag << ")\n";
                    all_match = false;
                    // Don't break immediately to report all errors
                }
            }

            if (all_match) {
                std::cout << "✅ Block validated on GPU (" << sat.SampleNumber << " samples)\n";
            } else {
                return false;
            }
        }
        else {
            std::cerr << "Unknown magic: 0x" << std::hex << magic << std::dec << "\n";
            return false;
        }
    }
    return true;
}

// ------------------------------------------------------------
int _validator_main(int argc, char* argv[]) {
    std::cout << "TRIG_LUT_SIZE + TRIG_LUT_SIZE / 4 = " << TRIG_LUT_SIZE + TRIG_LUT_SIZE / 4 << std::endl;    
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <dump_file.bin>\n";
        return 1;
    }

    // Check GPU availability
    int device_count;
    cudaGetDeviceCount(&device_count);
    if (device_count == 0) {
        std::cerr << "No CUDA devices found!\n";
        return 1;
    }

    if (validate_file(argv[1])) {
        std::cout << "🎉 All GPU tests passed!\n";
        return 0;
    } else {
        std::cerr << "❌ GPU validation failed!\n";
        return 1;
    }
}