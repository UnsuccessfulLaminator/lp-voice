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
        let coeffs = &self.settings.classifier_coeffs;
        let metric = coeffs[0]*info.zero_crossing_rate
            +coeffs[1]*info.energy_ratio
            +coeffs[2]*info.corr_peak;

        let source = if !silent && metric > self.settings.classifier_thresh {
            ExcitationSource::Voiced(info.corr_peak_freq)
        }
        else {
            ExcitationSource::Unvoiced
        };
        
        let (rms, coeffs) = if silent {
            (0., vec![0.; lpc_order])
        }
        else {
            let coeffs_uncorrected = lpc_coeffs(samples, lpc_order);
            let mut poles = lpc_to_poles(&coeffs_uncorrected);

            for p in &mut poles {
                let norm = p.0.hypot(p.1);

                if norm > 1. {
                    p.0 /= norm;
                    p.1 /= norm;
                }
            }

            let coeffs = lpc_from_poles(&poles);

            (info.rms, coeffs)
        };

        LpcFrame { rms, coeffs, source }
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

fn lpc_from_poles(poles: &[(f32, f32)]) -> Vec<f32> {
    let mut coeffs = Vec::with_capacity(poles.len());

    coeffs.push(1.);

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

    for coeff in &mut coeffs { *coeff *= -1.; }

    coeffs.remove(0);
    coeffs
}

fn lpc_to_poles(coeffs: &[f32]) -> Vec<(f32, f32)> {
    let n = coeffs.len();
    let mut mat = vec![0f32; n*n];
    let mut roots_real = vec![0f32; n];
    let mut roots_imag = vec![0f32; n];

    for i in 0..n-1 {
        mat[n*(i+1)+i] = 1.;
    }

    for i in 0..n {
        mat[n*i+n-1] = coeffs[n-1-i];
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
            eprintln!("SGEEV returned {info}");
        }
    }

    roots_real.into_iter().zip(roots_imag).collect()
}

fn lpc_coeffs(audio: &[f32], n: usize) -> Vec<f32> {
    let mut mat = vec![0f32; (audio.len()-n)*n];
    let mut coeffs = audio[n..].to_vec();
    let mut singular_values = vec![0f32; n];
    let mut rank = 0;

    for i in 0..n {
        for j in 0..audio.len()-n {
            mat[i*(audio.len()-n)+j] = audio[n+j-(i+1)];
        }
    }

    unsafe {
        let info = lapacke::sgelsd(
            lapacke::Layout::ColumnMajor,
            (audio.len()-n) as i32, n as i32, 1,
            &mut mat, (audio.len()-n) as i32,
            &mut coeffs, (audio.len()-n) as i32,
            &mut singular_values,
            -1., &mut rank
        );

        if info != 0 {
            eprintln!("SGELSD returned {info}");
        }
    }

    coeffs.truncate(n);
    coeffs
}
