mod biquad;
mod lpc;

use biquad::BiquadFilter;
use lpc::{LpcAnalyser, LpcSynthesiser, LpcFrame};

use std::path::{PathBuf, Path};
use clap::Parser;
use hound::{WavReader, WavSpec, WavWriter};



const FRAME_DURATION: f32 = 0.03;

#[derive(Parser)]
struct Args {
    input: PathBuf
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let (mut audio, rate) = read_wav_to_mono(&args.input)?;

    BiquadFilter::new_lowpass(rate as f32, 3600.).apply_in_place(&mut audio);
    BiquadFilter::new_highpass(rate as f32, 100.).apply_in_place(&mut audio);

    let settings = lpc::SETTINGS_8_KHZ;
    let audio = downsample(&audio, rate, settings.sample_rate as usize);
    let chunk_size = (FRAME_DURATION*settings.sample_rate) as usize;
    let mut analyser = LpcAnalyser::new(settings);
    let mut synthesiser = LpcSynthesiser::new(settings);

    let frames = audio.chunks_exact(chunk_size)
        .map(|chunk| analyser.analyse(chunk))
        .collect::<Vec<LpcFrame>>();

    let mut audio_out = vec![0f32; frames.len()*chunk_size];

    for (chunk, frame) in audio_out.chunks_exact_mut(chunk_size).zip(&frames) {
        synthesiser.synthesise(frame, chunk);
    }

    write_wav_mono("out.wav", &audio_out, settings.sample_rate as usize)?;

    Ok(())
}

fn downsample(audio: &[f32], in_rate: usize, out_rate: usize) -> Vec<f32> {
    if out_rate > in_rate {
        panic!("out_rate must be smaller than in_rate");
    }

    let mut out = vec![0f32; (audio.len()*out_rate)/in_rate];

    for (i, sample) in out.iter_mut().enumerate() {
        if i == 0 { *sample = audio[0]; }
        else {
            let idx1 = (i*in_rate).div_ceil(out_rate);
            let idx0 = idx1-1;
            let t0 = idx0 as f32/in_rate as f32;
            let t1 = idx1 as f32/in_rate as f32;
            let t = i as f32/out_rate as f32;
            let frac = (t-t0)/(t1-t0);

            *sample = frac*audio[idx1]+(1.-frac)*audio[idx0]
        }
    }

    out
}

fn read_wav_to_mono<P: AsRef<Path>>(path: P)
-> anyhow::Result<(Vec<f32>, usize)> {
    let reader = WavReader::open(path)?;
    let spec = reader.spec();
    let channels = spec.channels as usize;
    let sample_rate = spec.sample_rate as usize;
    let mut audio = vec![0f32; reader.duration() as usize];

    for (i, sample) in reader.into_samples::<i16>().enumerate() {
        audio[i/channels] += sample? as f32;
    }

    for sample in audio.iter_mut() {
        *sample /= channels as f32*i16::MAX as f32;
    }

    Ok((audio, sample_rate))
}

fn write_wav_mono<P: AsRef<Path>>(path: P, audio: &[f32], rate: usize)
-> anyhow::Result<()> {
    let spec = WavSpec {
        channels: 1,
        sample_rate: rate as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int
    };

    let mut writer = WavWriter::create(path, spec)?;

    for &sample in audio {
        writer.write_sample((i16::MAX as f32*sample) as i16)?;
    }

    writer.finalize()?;

    Ok(())
}
