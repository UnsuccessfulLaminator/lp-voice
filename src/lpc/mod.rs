mod analyser;
mod synthesiser;

pub use analyser::LpcAnalyser;
pub use synthesiser::LpcSynthesiser;



pub const SAMPLE_RATE: f32 = 8000.;

// Holds information from the audio analysis stage, prior to LPC calculations.
// The values here are then used to decide what to do with a frame.
pub struct FrameInfo {
    pub rms: f32,
    pub zero_crossing_rate: f32,
    pub energy_ratio: f32,
    pub corr_peak: f32,
    pub corr_peak_freq: f32
}

pub enum ExcitationSource {
    Voiced(f32),
    Unvoiced
}

// Holds everything needed to synthesise speech
pub struct LpcFrame {
    pub rms: f32,
    pub coeffs: Vec<f32>,
    pub source: ExcitationSource
}
