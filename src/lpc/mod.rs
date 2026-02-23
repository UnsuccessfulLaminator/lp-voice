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
