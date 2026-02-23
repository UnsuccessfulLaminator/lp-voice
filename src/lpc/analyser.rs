use crate::biquad::BiquadFilter;
use super::*;



pub struct LpcAnalyser {
    settings: Settings,
    min_acf_shift: usize,
    max_acf_shift: usize,
    frame_buf: Vec<f32>,
    lowpass: BiquadFilter
}

impl LpcAnalyser {
    pub fn new(settings: Settings) -> Self {
        let Settings {
            sample_rate, input_lowpass_f,
            voiced_f_min, voiced_f_max,
            ..
        } = settings;

        let min_acf_shift = (sample_rate/voiced_f_max) as usize;
        let max_acf_shift = (sample_rate/voiced_f_min) as usize;

        Self {
            settings,
            min_acf_shift,
            max_acf_shift,
            frame_buf: vec![],
            lowpass: BiquadFilter::new_lowpass(sample_rate, input_lowpass_f)
        }
    }

    pub fn analyse(&mut self, samples: &[f32]) -> LpcFrame {
        let lpc_order = self.settings.lpc_order;
        let info = self.compute_info(samples);
        let silent = info.rms < 1e-3;
        let classifier_coeffs = &self.settings.classifier_coeffs;
        let metric = classifier_coeffs[0]*info.zero_crossing_rate
            +classifier_coeffs[1]*info.energy_ratio
            +classifier_coeffs[2]*info.corr_peak;

        let source = if !silent && metric > self.settings.classifier_thresh {
            ExcitationSource::Voiced(info.corr_peak_freq)
        }
        else {
            ExcitationSource::Unvoiced
        };

        if silent {
            let coeffs = vec![0.; lpc_order];

            LpcFrame { rms: 0., coeffs, source }
        }
        else {
            let coeffs = lpc_coeffs(samples, lpc_order);
            let frame = LpcFrame { rms: info.rms, coeffs, source };
            let mut poles = frame.poles();

            for pole in &mut poles {
                let norm = pole.0.hypot(pole.1);

                if norm > 1. {
                    pole.0 /= norm;
                    pole.1 /= norm;
                }
            }

            LpcFrame::from_poles(&poles, frame.rms, frame.source)
        }
    }

    fn compute_info(&mut self, samples: &[f32]) -> FrameInfo {
        let sample_rate = self.settings.sample_rate;
        let buf = &mut self.frame_buf;

        buf.resize(samples.len(), 0.);

        self.lowpass.apply(samples, buf);

        let corrs = cube_autocorr(buf, self.min_acf_shift, self.max_acf_shift);
        let (corr_peak_idx, corr_peak) = argmax(&corrs, 0.);
        let corr_peak_shift = self.min_acf_shift+corr_peak_idx;
        let corr_peak_freq = sample_rate as f32/corr_peak_shift as f32;

        let energy = samples.iter().map(|x| x*x).sum::<f32>();
        let energy_lowpass = buf.iter().map(|x| x*x).sum::<f32>();
        let energy_ratio = energy_lowpass/energy;

        let zero_crossings = samples.windows(2)
            .filter(|win| (win[0] < 0.) != (win[1] < 0.))
            .count();

        let duration = samples.len() as f32/sample_rate;
        let zero_crossing_rate = zero_crossings as f32/duration;
        let rms = (energy/samples.len() as f32).sqrt();

        FrameInfo {
            rms,
            energy_ratio,
            zero_crossing_rate,
            corr_peak,
            corr_peak_freq
        }
    }
}



fn argmax<T: PartialOrd + Copy>(array: &[T], init: T) -> (usize, T) {
    array.iter()
        .enumerate()
        .fold((0, init), |(i_max, max), (i, &val)| {
            if val > max { (i, val) }
            else { (i_max, max) }
        })
}

fn cube_autocorr(audio: &[f32], start_shift: usize, end_shift: usize)
-> Vec<f32> {
    let audio_max = audio.iter().fold(0f32, |acc, &x| acc.max(x.abs()));

    (start_shift..=end_shift)
        .map(|shift| {
            let (mut sxx, mut syy, mut sxy) = (0., 0., 0.);

            for i in 0..audio.len()-shift {
                let x = (audio[i]/audio_max).powi(3);
                let y = (audio[i+shift]/audio_max).powi(3);

                sxx += x*x;
                sxy += x*y;
                syy += y*y;
            }

            let corr = sxy/(sxx*syy).sqrt();

            if corr.is_finite() { corr }
            else { 0. }
        })
        .collect()
}

fn lpc_coeffs(audio: &[f32], lpc_order: usize) -> Vec<f32> {
    let n_samples = audio.len();
    let mut prods = vec![0f32; lpc_order*(lpc_order+1)];

    for i in 0..lpc_order+1 {
        for j in i.max(1)-1..lpc_order {
            for n in lpc_order..n_samples {
                prods[i*lpc_order+j] += audio[n-i]*audio[n-j-1];
            }
        }
    }

    let (coeffs, mat) = prods.split_at_mut(lpc_order);
    let mut ipiv = vec![0; lpc_order];

    unsafe {
        let info = lapacke::ssysv_rook(
            lapacke::Layout::ColumnMajor,
            b'L', lpc_order as i32, 1,
            mat, lpc_order as i32,
            &mut ipiv,
            coeffs, lpc_order as i32
        );

        if info != 0 {
            panic!("SSYSV_ROOK failed with info = {info}");
        }
    }

    prods.truncate(lpc_order);
    prods
}
