use crate::biquad::BiquadFilter;
use super::*;

use rand::{RngExt, SeedableRng, rngs::SmallRng};
use rand_distr::StandardNormal;



pub struct LpcSynthesiser {
    settings: Settings,
    phase: f32,
    rng: SmallRng,
    last_frame_tail: Vec<f32>,
    lowpass: BiquadFilter,
    highpass: BiquadFilter
}

impl LpcSynthesiser {
    pub fn new(settings: Settings) -> Self {
        let Settings {
            lpc_order, sample_rate,
            output_lowpass_f, output_highpass_f,
            ..
        } = settings;

        Self {
            settings,
            phase: 0.,
            rng: SmallRng::seed_from_u64(69),
            last_frame_tail: vec![0.; lpc_order],
            lowpass: BiquadFilter::new_lowpass(sample_rate, output_lowpass_f),
            highpass: BiquadFilter::new_highpass(sample_rate, output_highpass_f)
        }
    }

    pub fn synthesise(&mut self, frame: &LpcFrame, samples_out: &mut [f32]) {
        let lpc_order = self.settings.lpc_order;
        let phase_init = self.phase;

        self.synthesise_uncorrected(frame, 1., samples_out);

        let energy = samples_out.iter().map(|x| x*x).sum::<f32>();
        let rms = (energy/samples_out.len() as f32).sqrt();
        let scale = frame.rms/rms;

        self.phase = phase_init;
        self.synthesise_uncorrected(frame, scale, samples_out);

        let tail = &samples_out[samples_out.len()-lpc_order..];

        self.last_frame_tail.copy_from_slice(tail);
        self.highpass.apply_in_place(samples_out);
        self.lowpass.apply_in_place(samples_out);
    }

    fn synthesise_uncorrected(
        &mut self, frame: &LpcFrame, ampl: f32, samples_out: &mut [f32]
    ) {
        match frame.source {
            ExcitationSource::Unvoiced => {
                for sample in &mut *samples_out {
                    *sample = ampl*self.rng.sample::<f32, _>(StandardNormal);
                }
            }
            ExcitationSource::Voiced(freq) => {
                let phase_step = freq/self.settings.sample_rate;

                for sample in &mut *samples_out {
                    let next_phase = (self.phase+phase_step)%1.;

                    *sample = if next_phase < self.phase { ampl } else { 0. };

                    self.phase = next_phase;
                }
            }
        }

        let lpc_order = self.settings.lpc_order;
        let tail = &mut self.last_frame_tail;

        for i in 0..samples_out.len() {
            for j in 0..i.min(lpc_order) {
                samples_out[i] += frame.coeffs[j]*samples_out[i-j-1];
            }

            for j in i.min(lpc_order)..lpc_order {
                samples_out[i] += frame.coeffs[j]*tail[lpc_order+i-j-1];
            }
        }
    }
}
