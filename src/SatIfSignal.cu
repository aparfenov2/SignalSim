//----------------------------------------------------------------------
// SatIfSignal.cpp:
//   Definition of satellite IF signal generation class
//
//          Copyright (C) 2020-2029 by Jun Mo, All rights reserved.
//
//----------------------------------------------------------------------
#include <math.h>
#include <stdio.h>
#include <memory.h>

#include "SatIfSignal.h"
#include "FastMath.h"
#include <string>
#include <iostream>
#include <vector>


// Mirror the LUT structure from FastMath
__device__ double d_fastmath_sin_lut[FastMath::TRIG_LUT_SIZE + FastMath::TRIG_LUT_SIZE / 4];

// Device-only FastRotate using constant memory
__device__ __forceinline__ complex_number FastRotateGPU(unsigned int angle_index) {
	// Replicate the exact same bit-shift logic as CPU version
	unsigned int idx = angle_index >> (32 - FastMath::TRIG_LUT_DEPTH);
	// Bounds check (should be safe due to bit masking in CPU version)
	idx &= (FastMath::TRIG_LUT_SIZE - 1);

	double cos_val = d_fastmath_sin_lut[idx + FastMath::TRIG_LUT_SIZE / 4];
	double sin_val = d_fastmath_sin_lut[idx];
	return { cos_val, sin_val };
}

// Host function to initialize GPU LUT (call once before kernel launches)
void InitializeGpuLut() {
	static bool gpu_lut_initialized = false;
	if (!gpu_lut_initialized) {
		// Get pointer to CPU LUT (requires exposing it - see note below)
		// Since we can't modify FastMath, we'll reconstruct the LUT
		double* h_lut = new double[FastMath::TRIG_LUT_SIZE + FastMath::TRIG_LUT_SIZE / 4];
		for (int i = 0; i < FastMath::TRIG_LUT_SIZE + FastMath::TRIG_LUT_SIZE / 4; i++) {
			double angle = (PI2 * i) / FastMath::TRIG_LUT_SIZE;
			h_lut[i] = sin(angle);
		}

		// Copy to GPU constant memory
		cudaMemcpyToSymbol(
			d_fastmath_sin_lut,
			h_lut,
			sizeof(double) * (FastMath::TRIG_LUT_SIZE + FastMath::TRIG_LUT_SIZE / 4)
		);
		delete[] h_lut;
		gpu_lut_initialized = true;
	}
}

CSatIfSignal::CSatIfSignal(int MsSampleNumber, int SatIfFreq, GnssSystem SatSystem, int SatSignalIndex, unsigned char SatId) : SampleNumber(MsSampleNumber), IfFreq(SatIfFreq), System(SatSystem), SignalIndex(SatSignalIndex), Svid((int)SatId)
{
	PrnSequence = new PrnGenerate(System, SignalIndex, Svid);
	SatParam = NULL;

	if (!PrnSequence->Attribute || !PrnSequence->DataPrn)
		DataLength = PilotLength = 0;
	else
	{
		DataLength = PrnSequence->Attribute->DataPeriod * PrnSequence->Attribute->ChipRate;
		PilotLength = PrnSequence->Attribute->PilotPeriod * PrnSequence->Attribute->ChipRate;
	}
	int IsBoc = (PrnSequence->Attribute->Attribute) & PRN_ATTRIBUTE_BOC;
	int IsL2C = (PrnSequence->Attribute->Attribute) & PRN_ATTRIBUTE_TMD;

	// Allocate GPU output buffer
	cudaMalloc(&SampleArray, SampleNumber * sizeof(complex_number));
	cudaMalloc(&d_data_prn, DataLength * sizeof(int));

	if (IsBoc || IsL2C) {
		cudaMemcpy(d_data_prn, PrnSequence->DataPrn, (DataLength >> 1) * sizeof(int), cudaMemcpyHostToDevice);
	} else {
		cudaMemcpy(d_data_prn, PrnSequence->DataPrn, DataLength * sizeof(int), cudaMemcpyHostToDevice);
	}

	if (PrnSequence->PilotPrn && PilotLength > 0) {
		cudaMalloc(&d_pilot_prn, PilotLength * sizeof(int));

		if (IsBoc || IsL2C) {
			cudaMemcpy(d_pilot_prn, PrnSequence->PilotPrn, (PilotLength >> 1) * sizeof(int), cudaMemcpyHostToDevice);
		} else {
			cudaMemcpy(d_pilot_prn, PrnSequence->PilotPrn, PilotLength * sizeof(int), cudaMemcpyHostToDevice);
		}
	}
}

CSatIfSignal::~CSatIfSignal()
{
	cudaFree(SampleArray);
	cudaFree(d_data_prn);
	if (PrnSequence->PilotPrn && PilotLength > 0) {
		cudaFree(d_pilot_prn);
	}
	SampleArray = NULL;
	delete PrnSequence;
	PrnSequence = NULL;
}

void CSatIfSignal::InitState(GNSS_TIME CurTime, PSATELLITE_PARAM pSatParam, NavBit* pNavData)
{
	SatParam = pSatParam;
	if (!SatelliteSignal.SetSignalAttribute(System, SignalIndex, pNavData, Svid))
		SatelliteSignal.NavData = (NavBit*)0;	// if system/frequency and navigation data not match, set pointer to NULL
	StartCarrierPhase = GetCarrierPhase(SatParam, SignalIndex);
	SignalTime = StartTransmitTime = GetTransmitTime(CurTime, GetTravelTime(SatParam, SignalIndex));
	SatelliteSignal.GetSatelliteSignal(SignalTime, DataSignal, PilotSignal);
}

// CUDA kernel: process one homogeneous segment
__global__ void generate_gnss_segment(
	complex_number* output,
	const int* __restrict__ data_prn,
	const int* __restrict__ pilot_prn,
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
	complex_number prn_val = data_prn[data_chip] ? -data_signal : data_signal;

	// Pilot PRN (if exists)
	if (pilot_prn) {
		int pilot_chip = chip_count % pilot_length;
		if (is_boc || is_l2c) pilot_chip >>= 1;

		if (is_l2c && (chip_count & 1)) {
			// L2CL replaces data channel
			prn_val = pilot_prn[pilot_chip] ? -pilot_signal : pilot_signal;
		}
		else {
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
	complex_number rot = FastRotateGPU(phase);

	// Final sample
	complex_number result = prn_val * rot;
	result.real *= amp;
	result.imag *= amp;

	output[global_idx] = result;
}

void CSatIfSignal::GetIfSample(GNSS_TIME CurTime)
{
	int TransmitMsDiff;
	double CurPhase, PhaseStep, CurChip, CodeDiff, CodeStep;
	unsigned int CurIntPhase;
	int IntPhaseStep;
	const PrnAttribute* CodeAttribute = PrnSequence->Attribute;
	complex_number IfSample;
	double Amp;

	if (!SatParam)
		return;
	Amp = pow(10, (SatParam->CN0 - 3000) / 2000.) / sqrt(SampleNumber);
	SignalTime = StartTransmitTime;
	SatelliteSignal.GetSatelliteSignal(SignalTime, DataSignal, PilotSignal);
	EndCarrierPhase = GetCarrierPhase(SatParam, SignalIndex);
	EndTransmitTime = GetTransmitTime(CurTime, GetTravelTime(SatParam, SignalIndex));

	// calculate start/end signal phase and phase step (actual local signal phase is negative ADR)
	PhaseStep = (StartCarrierPhase - EndCarrierPhase) / SampleNumber;
	PhaseStep += IfFreq / 1000. / SampleNumber;
	CurPhase = StartCarrierPhase - (int)StartCarrierPhase;
	CurPhase = 1 - CurPhase;	// carrier is fractional part of negative of travel time, equvalent to 1 minus positive fractional part
	if (SatParam->system == GlonassSystem && (SatParam->FreqID & 1) && (CurTime.MilliSeconds & 1))
		CurPhase += 0.5;
	CurIntPhase = (unsigned int)std::floor(CurPhase * 4294967296.);
	IntPhaseStep = (int)std::round(PhaseStep * 4294967296.);
	StartCarrierPhase = EndCarrierPhase;

	// get PRN count for each sample
	TransmitMsDiff = EndTransmitTime.MilliSeconds - StartTransmitTime.MilliSeconds;
	if (TransmitMsDiff < 0)
		TransmitMsDiff += 86400000;
	CodeDiff = (TransmitMsDiff + EndTransmitTime.SubMilliSeconds - StartTransmitTime.SubMilliSeconds) * CodeAttribute->ChipRate;
	CodeStep = CodeDiff / SampleNumber;	// code increase between each sample
	CurChip = (StartTransmitTime.MilliSeconds % CodeAttribute->PilotPeriod + StartTransmitTime.SubMilliSeconds) * CodeAttribute->ChipRate;
	StartTransmitTime = EndTransmitTime;

    // Detect segment boundaries (same logic as validator)
    //std::vector<int> segment_starts;
    //segment_starts.push_back(0);
    //double temp_chip = CurChip;
    //for (int idx = 0; idx < SampleNumber - 1; ++idx) {
    //    int chip_before = static_cast<int>(temp_chip) % DataLength;
    //    double next_chip = temp_chip + CodeStep;
    //    int chip_after = static_cast<int>(next_chip) % DataLength;
    //    if (chip_after < chip_before) {
    //        segment_starts.push_back(idx + 1);
    //    }
    //    temp_chip = next_chip;
    //}
    //segment_starts.push_back(SampleNumber);

	std::vector<int> segment_starts;
	segment_starts.push_back(0);

	int current_idx = 0;

	while (current_idx < SampleNumber) {
		double current_chip = CurChip + static_cast<double>(current_idx) * CodeStep;

		// Remaining in the current period[0, DataLength)
		double remainder = std::fmod(current_chip, static_cast<double>(DataLength));
		if (remainder < 0) remainder += DataLength;

		// Distance to next border
		double to_boundary = static_cast<double>(DataLength) - remainder;

		// How many samples before intersection?
		double exact_steps = to_boundary / CodeStep;
		int steps = static_cast<int>(std::ceil(exact_steps - 1e-12)); // epsilon against FP

		if (steps <= 0) steps = 1;

		int next_idx = current_idx + steps;
		if (next_idx >= SampleNumber) break;

		segment_starts.push_back(next_idx);
		current_idx = next_idx;
	}

	if (segment_starts.back() != SampleNumber) {
		segment_starts.push_back(SampleNumber);
	}

    // Process each segment on GPU
    for (size_t seg = 0; seg < segment_starts.size() - 1; ++seg) {
        int start_idx = segment_starts[seg];
        int end_idx = segment_starts[seg + 1];
        int seg_len = end_idx - start_idx;

        if (start_idx > 0) {
            SignalTime.MilliSeconds += CodeAttribute->DataPeriod;
            SatelliteSignal.GetSatelliteSignal(SignalTime, DataSignal, PilotSignal);
		}

        double seg_start_chip = CurChip + start_idx * CodeStep;
        unsigned int seg_start_phase = CurIntPhase + start_idx * IntPhaseStep;

		// Convert host complex to device layout
		complex_number d_data_signal{ DataSignal.real, DataSignal.imag };
		complex_number d_pilot_signal{ PilotSignal.real, PilotSignal.imag };

		// Launch kernel
		const int block_size = 256;
		int grid_size = (seg_len + block_size - 1) / block_size;

		generate_gnss_segment << <grid_size, block_size >> > (
			SampleArray,
			d_data_prn,
			d_pilot_prn,
			seg_start_chip,
			CodeStep,
			seg_start_phase,
			IntPhaseStep,
			d_data_signal,
			d_pilot_signal,
			DataLength,
			PilotLength,
			CodeAttribute->Attribute,
			start_idx,
			seg_len,
			Amp
			);

		cudaError_t err = cudaGetLastError();
		if (err != cudaSuccess) {
			std::cerr << "CUDA kernel launch failed: " << cudaGetErrorString(err) << "\n";
			return;
		}
    }

	// cudaStreamSynchronize(cudaStreamPerThread);
}

complex_number CSatIfSignal::GetPrnValue(double& CurChip, double CodeStep)
{
	int ChipCount = (int)CurChip;
	int DataChip, PilotChip;
	complex_number PrnValue;
	int IsBoc = (PrnSequence->Attribute->Attribute) & PRN_ATTRIBUTE_BOC;
	int IsL2C = (PrnSequence->Attribute->Attribute) & PRN_ATTRIBUTE_TMD;

	if (DataLength == 0)
		return complex_number(0, 0);

	DataChip = ChipCount % DataLength;
	if (IsBoc || IsL2C)
		DataChip >>= 1;
	PrnValue = PrnSequence->DataPrn[DataChip] ? -DataSignal : DataSignal;
	if (PrnSequence->PilotPrn && PilotLength > 0)
	{
		PilotChip = ChipCount % PilotLength;
		if (IsBoc || IsL2C)
			PilotChip >>= 1;
		if (IsL2C)
		{
			if (ChipCount & 1)	// L2CL slot
				PrnValue = PrnSequence->PilotPrn[PilotChip] ? -PilotSignal : PilotSignal;
		}
		else
			PrnValue += PrnSequence->PilotPrn[PilotChip] ? -PilotSignal : PilotSignal;
	}
	if (IsBoc && (ChipCount & 1))	// second half of BOC code
		PrnValue *= -1;
	CurChip += CodeStep;
	// check whether go beyond next code period (pilot code period multiple of data code period, so only check data period)
	if ((((int)CurChip) % DataLength) < DataChip)
	{
		SignalTime.MilliSeconds += PrnSequence->Attribute->DataPeriod;
		SatelliteSignal.GetSatelliteSignal(SignalTime, DataSignal, PilotSignal);
	}
	return PrnValue;
}

complex_number CSatIfSignal::GetRotateValue(double& CurPhase, double PhaseStep)
{
//	complex_number Rotate = complex_number(cos(CurPhase * PI2), sin(CurPhase * PI2));
	complex_number Rotate = FastMath::FastRotate(CurPhase * PI2);	// TODO: further optimize with integer phase
	CurPhase += PhaseStep;
	return Rotate;
}

complex_number CSatIfSignal::GetRotateValue(unsigned int & CurPhase, int PhaseStep)
{
	complex_number Rotate = FastMath::FastRotate(CurPhase);
	CurPhase += PhaseStep;
	return Rotate;
}

#if 0
// Cannot correctly deal with data/secondary code modulation yet, just put here for future optimize
void CSatIfSignal::GenerateSamplesVectorized(int SampleCount, double& CurChip, double CodeStep, double& CurPhase, double PhaseStep, double Amp)
{
	// MEGA-OPTIMIZED generation for maximum speed
	if (!PrnSequence || !PrnSequence->DataPrn)
	{
		// Fast zero-padding
		memset(SampleArray, 0, SampleCount * sizeof(complex_number));
		CurChip += CodeStep * SampleCount;
		CurPhase += PhaseStep * SampleCount;
		return;
	}

	// Precomputed constants for speed
	const int* __restrict DataPrn = PrnSequence->DataPrn;
	const int* __restrict PilotPrn = PrnSequence->PilotPrn;
	const double DataReal = DataSignal.real;
	const double DataImag = DataSignal.imag;
	const double PilotReal = PilotSignal.real;
	const double PilotImag = PilotSignal.imag;
	const double PI2_local = PI2;

	// SUPER-FAST generation without unnecessary checks
//	#pragma omp simd
	for (int i = 0; i < SampleCount; i++)
	{
		// PRN index with minimal calculations
		const int ChipCount = (int)(CurChip + i * CodeStep);
		const int DataChip = ChipCount % DataLength;

		// Fast getting of PRN value
		const double dataSign = DataPrn[DataChip] ? -1.0 : 1.0;
		double prnReal = DataReal * dataSign;
		double prnImag = DataImag * dataSign;

		// Pilot PRN only if present
		if (PilotPrn && PilotLength > 0)
		{
			const int PilotChip = ChipCount % PilotLength;
			const double pilotSign = PilotPrn[PilotChip] ? -1.0 : 1.0;
			prnReal += PilotReal * pilotSign;
			prnImag += PilotImag * pilotSign;
		}

		// Fast phase rotation
		const double phase = (CurPhase + i * PhaseStep) * PI2_local;
		const complex_number rotation = FastMath::FastRotate(phase);

		// Final signal with inline multiplication
		SampleArray[i].real = (prnReal * rotation.real - prnImag * rotation.imag) * Amp;
		SampleArray[i].imag = (prnReal * rotation.imag + prnImag * rotation.real) * Amp;
	}

	// Update state
	CurChip += CodeStep * SampleCount;
	CurPhase += PhaseStep * SampleCount;
}
#endif
