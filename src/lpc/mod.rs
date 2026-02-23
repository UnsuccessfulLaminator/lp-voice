pub mod analyser;
pub mod synthesiser;

pub use analyser::LpcAnalyser;
pub use synthesiser::LpcSynthesiser;



pub const SETTINGS_8_KHZ: Settings = Settings {
    lpc_order: 10,
    sample_rate: 8000.,
    input_lowpass_f: 1000.,
    output_lowpass_f: 3900.,
    output_highpass_f: 100.,
    voiced_f_min: 70.,
    voiced_f_max: 250.,
    classifier_thresh: 1.9757456447838673,
    classifier_coeffs: [
        4.91908415007577e-05,
        1.5002443728649535,
        1.4960547464400575
    ]
};



// Settings for analysis and synthesis
#[derive(Clone, Copy, PartialEq)]
pub struct Settings {
    pub lpc_order: usize,
    pub sample_rate: f32,
    pub input_lowpass_f: f32,
    pub output_lowpass_f: f32,
    pub output_highpass_f: f32,
    pub voiced_f_min: f32,
    pub voiced_f_max: f32,
    pub classifier_thresh: f32,
    pub classifier_coeffs: [f32; 3]
}

// Holds information from the audio analysis stage, prior to LPC calculations.
// The values here are then used to decide what to do with a frame.
struct FrameInfo {
    pub rms: f32,
    pub zero_crossing_rate: f32,
    pub energy_ratio: f32,
    pub corr_peak: f32,
    pub corr_peak_freq: f32
}

#[derive(Copy, Clone, PartialEq, PartialOrd, Debug)]
pub enum ExcitationSource {
    Unvoiced,
    Voiced(f32)
}

// Holds everything needed to synthesise speech
#[derive(Clone, PartialEq, Debug)]
pub struct LpcFrame {
    pub rms: f32,
    pub coeffs: Vec<f32>,
    pub source: ExcitationSource
}



impl LpcFrame {
    // Compute the poles of the LPC transfer function, discarding those below
    // the real axis to de-duplicate conjugate pairs.
    pub fn poles(&self) -> Vec<(f32, f32)> {
        let n = self.coeffs.len();
        let mut mat = vec![0f32; n*n];
        let mut roots_real = vec![0f32; n];
        let mut roots_imag = vec![0f32; n];

        for i in 0..n-1 {
            mat[n*(i+1)+i] = 1.;
        }

        for i in 0..n {
            mat[n*i+n-1] = self.coeffs[n-1-i];
        }

        unsafe {
            let info = lapacke::sgeev(
                lapacke::Layout::RowMajor,
                b'N', b'N', n as i32,
                &mut mat, n as i32,
                &mut roots_real, &mut roots_imag,
                &mut [], 1,
                &mut [], 1
            );

            if info != 0 {
                panic!("SGEEV failed with info = {info}");
            }
        }

        roots_real.into_iter()
            .zip(roots_imag)
            .filter(|&(_, imag)| imag >= 0.)
            .collect()
    }

    // Reconstruct the LPC coefficients from the given set of transfer function
    // poles lying on or above the real axis. Those above the real axis
    // implicitly represent a conjugate pair.
    pub fn from_poles(poles: &[(f32, f32)], rms: f32, source: ExcitationSource)
    -> Self {
        let mut coeffs = Vec::with_capacity(poles.len());

        coeffs.push(-1.);

        for &(re, im) in poles {
            if im == 0. {
                coeffs.push(0.);

                for i in (1..coeffs.len()).rev() {
                    coeffs[i] -= re*coeffs[i-1];
                }
            }
            else if im > 0. {
                let norm_sq = re*re+im*im;

                coeffs.extend([0., 0.]);

                for i in (2..coeffs.len()).rev() {
                    coeffs[i] -= 2.*re*coeffs[i-1];
                    coeffs[i] += norm_sq*coeffs[i-2];
                }

                coeffs[1] -= 2.*re*coeffs[0];
            }
        }

        coeffs.remove(0);
        
        Self { rms, coeffs, source }
    }
}
