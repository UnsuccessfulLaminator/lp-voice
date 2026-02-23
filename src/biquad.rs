use std::f32::consts::TAU;



pub struct BiquadFilter {
    b_coeffs: [f32; 3],
    a_coeffs: [f32; 2],
    prev_inputs: [f32; 2],
    prev_outputs: [f32; 2]
}

impl BiquadFilter {
    pub fn new_lowpass(sample_rate: f32, cutoff: f32) -> Self {
        let (cos_w0, alpha) = setup_params(sample_rate, cutoff);
        let a0 = 1.+alpha;
        let b1 = (1.-cos_w0)/a0;
        let b_coeffs = [b1/2., b1, b1/2.];
        let a_coeffs = [-2.*cos_w0/a0, (1.-alpha)/a0];

        Self {
            b_coeffs,
            a_coeffs,
            prev_inputs: [0., 0.],
            prev_outputs: [0., 0.]
        }
    }

    pub fn new_highpass(sample_rate: f32, cutoff: f32) -> Self {
        let (cos_w0, alpha) = setup_params(sample_rate, cutoff);
        let a0 = 1.+alpha;
        let b1 = -(1.+cos_w0)/a0;
        let b_coeffs = [-b1/2., b1, -b1/2.];
        let a_coeffs = [-2.*cos_w0/a0, (1.-alpha)/a0];

        Self {
            b_coeffs,
            a_coeffs,
            prev_inputs: [0., 0.],
            prev_outputs: [0., 0.]
        }
    }

    pub fn next(&mut self, input: f32) -> f32 {
        let output = self.b_coeffs[0]*input
            +self.b_coeffs[1]*self.prev_inputs[0]
            +self.b_coeffs[2]*self.prev_inputs[1]
            -self.a_coeffs[0]*self.prev_outputs[0]
            -self.a_coeffs[1]*self.prev_outputs[1];

        self.prev_inputs[1] = self.prev_inputs[0];
        self.prev_inputs[0] = input;
        self.prev_outputs[1] = self.prev_outputs[0];
        self.prev_outputs[0] = output;

        output
    }

    pub fn apply_in_place(&mut self, audio: &mut [f32]) {
        for sample in audio {
            *sample = self.next(*sample);
        }
    }

    pub fn apply(&mut self, audio_in: &[f32], audio_out: &mut [f32]) {
        for (&sample_in, sample_out) in audio_in.iter().zip(audio_out) {
            *sample_out = self.next(sample_in);
        }
    }
}

fn setup_params(sample_rate: f32, cutoff: f32) -> (f32, f32) {
    let w0 = TAU*cutoff/sample_rate;
    let cos_w0 = w0.cos();
    let alpha = w0.sin()/2f32.sqrt();

    (cos_w0, alpha)
}
