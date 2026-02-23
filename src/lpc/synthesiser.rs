use crate::biquad::BiquadFilter;
use super::*;

use rand::{RngExt, SeedableRng, rngs::SmallRng};
use rand_distr::StandardNormal;



const HIGHPASS_F: f32 = 100.;



pub struct LpcSynthesiser {
    lpc_order: usize,
    phase: usize,
    rng: SmallRng,
    last_frame_tail: Vec<f32>,
    highpass: BiquadFilter
}

impl LpcSynthesiser {
    pub fn new(lpc_order: usize) -> Self {
        Self {
            lpc_order,
            phase: 0,
            rng: SmallRng::seed_from_u64(69),
            last_frame_tail: vec![0.; lpc_order],
            highpass: BiquadFilter::new_highpass(SAMPLE_RATE, HIGHPASS_F)
        }
    }

    pub fn synthesise(&mut self, frame: &LpcFrame, samples_out: &mut [f32]) {
        let phase_init = self.phase;

        self.synthesise_uncorrected(frame, 1., samples_out);

        let energy = samples_out.iter().map(|x| x*x).sum::<f32>();
        let rms = (energy/samples_out.len() as f32).sqrt();
        let scale = frame.rms/rms;

        self.phase = phase_init;
        self.synthesise_uncorrected(frame, scale, samples_out);

        let tail = &samples_out[samples_out.len()-self.lpc_order..];

        self.last_frame_tail.copy_from_slice(tail);
        self.highpass.apply_in_place(samples_out);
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
                let period = (SAMPLE_RATE/freq) as usize;

                for sample in &mut *samples_out {
                    *sample = if self.phase == 0 { ampl } else { 0. };

                    self.phase = (self.phase+1).min(period)%period;
                }
            }
        }

        let lpc_order = self.lpc_order;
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
