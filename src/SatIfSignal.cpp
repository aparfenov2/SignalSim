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
#include <sstream>
#include <vector>
#include <cuda_runtime.h>
#include <gnss_cuda_validator.cuh>

CSatIfSignal::CSatIfSignal(int MsSampleNumber, int SatIfFreq, GnssSystem SatSystem, int SatSignalIndex, unsigned char SatId) : SampleNumber(MsSampleNumber), IfFreq(SatIfFreq), System(SatSystem), SignalIndex(SatSignalIndex), Svid((int)SatId)
{
	SampleArray = new complex_number[SampleNumber];
	PrnSequence = new PrnGenerate(System, SignalIndex, Svid);
	SatParam = NULL;

	if (!PrnSequence->Attribute || !PrnSequence->DataPrn)
		DataLength = PilotLength = 0;
	else
	{
		DataLength = PrnSequence->Attribute->DataPeriod * PrnSequence->Attribute->ChipRate;
		PilotLength = PrnSequence->Attribute->PilotPeriod * PrnSequence->Attribute->ChipRate;
	}
	std::stringstream fnss;
	fnss << "dump_" << Svid << ".bin";
	dbgf.open(fnss.str(), std::ios::out | std::ios::binary);

	int32_t dbgv = 0xC0DE0006;
	dbgf.write((char*)&dbgv, sizeof(dbgv));
	dbgv = sizeof(int);
	dbgf.write((char*)&dbgv, sizeof(dbgv));
	dbgv = sizeof(double);
	dbgf.write((char*)&dbgv, sizeof(dbgv));
	dbgf.write((char*)&DataLength, sizeof(DataLength));
	dbgf.write((char*)&PilotLength, sizeof(PilotLength));
	dbgf.write((char*)&SampleNumber, sizeof(SampleNumber));
	dbgf.write((char*)&PrnSequence->Attribute->Attribute, sizeof(PrnSequence->Attribute->Attribute));
	dbgf.write((char*)&PrnSequence->PilotPrn, sizeof(PrnSequence->PilotPrn));

	for (int i = 0; i < DataLength; i++) {
		dbgf.write((char*)&PrnSequence->DataPrn[i], sizeof(PrnSequence->DataPrn[i]));
	}
	if (PrnSequence->PilotPrn) {
		for (int i = 0; i < PilotLength; i++) {
			dbgf.write((char*)&PrnSequence->PilotPrn[i], sizeof(PrnSequence->PilotPrn[i]));
		}
	}
}

CSatIfSignal::~CSatIfSignal()
{
	delete[] SampleArray;
	SampleArray = NULL;
	delete PrnSequence;
	PrnSequence = NULL;
	dbgf.close();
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

void CSatIfSignal::GetIfSample(GNSS_TIME CurTime)
{
	int i, TransmitMsDiff;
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

// logging
	int32_t dbgv = 0xC0DE0007;
	dbgf.write((char *)&dbgv, sizeof(dbgv));
	dbgf.write((char*)&SignalTime, sizeof(SignalTime));
	dbgf.write((char*)&DataSignal, sizeof(DataSignal));
	dbgf.write((char*)&PilotSignal, sizeof(PilotSignal));
	dbgf.write((char*)&Amp, sizeof(Amp));
	dbgf.write((char*)&CodeStep, sizeof(CodeStep));
	dbgf.write((char*)&IntPhaseStep, sizeof(IntPhaseStep));

    // --- Prepare for GPU offload ---
    static bool gpu_lut_initialized = false;
    if (!gpu_lut_initialized) {
        InitializeGpuLut(); // From your validator
        gpu_lut_initialized = true;
    }

    // Extract PRN arrays
    std::vector<int> h_data_prn(PrnSequence->DataPrn, PrnSequence->DataPrn + DataLength);
    std::vector<int> h_pilot_prn;
    if (PrnSequence->PilotPrn && PilotLength > 0) {
        h_pilot_prn.assign(PrnSequence->PilotPrn, PrnSequence->PilotPrn + PilotLength);
    }

    // Detect segment boundaries (same logic as validator)
    std::vector<int> segment_starts;
    segment_starts.push_back(0);
    double temp_chip = CurChip;
    for (int idx = 0; idx < SampleNumber - 1; ++idx) {
        int chip_before = static_cast<int>(temp_chip) % DataLength;
        double next_chip = temp_chip + CodeStep;
        int chip_after = static_cast<int>(next_chip) % DataLength;
        if (chip_after < chip_before) {
            segment_starts.push_back(idx + 1);
        }
        temp_chip = next_chip;
    }
    segment_starts.push_back(SampleNumber);

    // Allocate GPU output buffer
    complex_number_dev* d_output_full = nullptr;
    cudaMalloc(&d_output_full, SampleNumber * sizeof(complex_number_dev));

    // Process each segment on GPU
    complex_number current_data_signal = DataSignal;
    complex_number current_pilot_signal = PilotSignal;

    for (size_t seg = 0; seg < segment_starts.size() - 1; ++seg) {
        int start_idx = segment_starts[seg];
        int end_idx = segment_starts[seg + 1];
        int seg_len = end_idx - start_idx;

        if (start_idx > 0) {
            // Simulate signal update at boundary (as in original)
            GNSS_TIME new_time = SignalTime;
            new_time.MilliSeconds += CodeAttribute->DataPeriod;
            SatelliteSignal.GetSatelliteSignal(new_time, current_data_signal, current_pilot_signal);
        }

        double seg_start_chip = CurChip + start_idx * CodeStep;
        unsigned int seg_start_phase = CurIntPhase + start_idx * IntPhaseStep;

        if (!process_segment_on_gpu(
            h_data_prn,
            h_pilot_prn,
            seg_start_chip,
            CodeStep,
            seg_start_phase,
            IntPhaseStep,
            current_data_signal,
            current_pilot_signal,
            DataLength,
            PilotLength,
            CodeAttribute->Attribute,
            start_idx,
            seg_len,
            Amp,
            d_output_full
        )) {
            std::cerr << "GPU segment processing failed!\n";
            cudaFree(d_output_full);
            return;
        }
    }

    // Copy full result back
    std::vector<complex_number_dev> h_output(SampleNumber);
    cudaMemcpy(h_output.data(), d_output_full, SampleNumber * sizeof(complex_number_dev), cudaMemcpyDeviceToHost);
    cudaFree(d_output_full);

    // Convert to host complex_number format
    for (int i = 0; i < SampleNumber; ++i) {
        SampleArray[i].real = h_output[i].real;
        SampleArray[i].imag = h_output[i].imag;
    }

    // --- REPLAY LOGGING LOOP (identical to original) ---
    // We must log EXACTLY as original: same CurChip, CurIntPhase evolution
    double LogCurChip = CurChip;
    unsigned int LogCurIntPhase = CurIntPhase;

    for (i = 0; i < SampleNumber; i++) {
		dbgv = 0xC0DE0008;
		dbgf.write((char*)&dbgv, sizeof(dbgv));
		dbgf.write((char*)&i, sizeof(i));
        dbgf.write((char*)&LogCurChip, sizeof(LogCurChip));

        // Recompute PRN value JUST FOR LOGGING (not used in output!)
        auto prn_log = GetPrnValueForLogging(LogCurChip, CodeStep, DataLength, PilotLength);
        dbgf.write((char*)&prn_log, sizeof(prn_log));

        dbgf.write((char*)&LogCurIntPhase, sizeof(LogCurIntPhase));
        auto rot_log = FastMath::FastRotate((LogCurIntPhase / 4294967296.0) * PI2);
        dbgf.write((char*)&rot_log, sizeof(rot_log));

        // Final sample is from GPU, but we log it anyway
        dbgf.write((char*)&SampleArray[i], sizeof(SampleArray[i]));

        // Update logging state
        LogCurChip += CodeStep;
        LogCurIntPhase += IntPhaseStep;
	}
}


// ------------- Helper ------------------

complex_number CSatIfSignal::GetPrnValueForLogging(double CurChip, double CodeStep, int DataLength, int PilotLength)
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
	int32_t dbgv = (((int)CurChip) % DataLength) < DataChip;
	dbgf.write((char*)&dbgv, sizeof(dbgv));
	// check whether go beyond next code period (pilot code period multiple of data code period, so only check data period)
	if ((((int)CurChip) % DataLength) < DataChip)
	{
		//SignalTime.MilliSeconds += PrnSequence->Attribute->DataPeriod;
		//SatelliteSignal.GetSatelliteSignal(SignalTime, DataSignal, PilotSignal);
		dbgf.write((char*)&SignalTime, sizeof(SignalTime));
		dbgf.write((char*)&DataSignal, sizeof(DataSignal));
		dbgf.write((char*)&PilotSignal, sizeof(PilotSignal));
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
