//----------------------------------------------------------------------
// SatIfSignal.h:
//   Declaration of satellite IF signal generation class
//
//          Copyright (C) 2020-2029 by Jun Mo, All rights reserved.
//
//----------------------------------------------------------------------
#include "BasicTypes.h"
#include "ComplexNumber.h"
#include "PrnGenerate.h"
#include "NavBit.h"
#include "SatelliteSignal.h"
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


class CSatIfSignal
{
public:
	CSatIfSignal(int MsSampleNumber, int SatIfFreq, GnssSystem SatSystem, int SatSignalIndex, unsigned char SatId);
	~CSatIfSignal();
	void InitState(GNSS_TIME CurTime, PSATELLITE_PARAM pSatParam, NavBit* pNavData);
	void GetIfSample(GNSS_TIME CurTime);
	complex_number *SampleArray;

private:
	int SampleNumber;	// sample number within 1ms
	int IfFreq;	// must be multiple of 500 (for GLONASS) or 1000 (other signal)
	GnssSystem System;
	int SignalIndex;
	int Svid;
	PrnGenerate* PrnSequence;
	int DataLength, PilotLength;
	CSatelliteSignal SatelliteSignal;
	PSATELLITE_PARAM SatParam;
	double StartCarrierPhase, EndCarrierPhase;
	GNSS_TIME StartTransmitTime, EndTransmitTime, SignalTime;
	complex_number DataSignal, PilotSignal;
	complex_number_dev* d_output_full = nullptr;
	int* d_data_prn = nullptr;
	int* d_pilot_prn = nullptr;

	complex_number GetPrnValue(double &CurChip, double CodeStep);
	complex_number GetRotateValue(double & CurPhase, double PhaseStep);
	complex_number GetRotateValue(unsigned int & CurPhase, int PhaseStep);
	void GenerateSamplesVectorized(int SampleCount, double& CurChip, double CodeStep, double& CurPhase, double PhaseStep, double Amp);
};
