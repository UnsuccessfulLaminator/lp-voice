mod biquad;
mod lpc;

use biquad::BiquadFilter;
use lpc::{LpcAnalyser, LpcSynthesiser, LpcFrame};

use std::path::{PathBuf, Path};
use clap::{Parser, Subcommand};
use hound::{WavReader, WavSpec, WavWriter};



const FRAME_DURATION: f32 = 0.025;

#[derive(Subcommand)]
enum Command {
    Process {
        input: PathBuf,
        output: PathBuf
    }
}

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    cmd: Command
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let lpc_settings = lpc::SETTINGS_8_KHZ;
    let lpc_rate = lpc_settings.sample_rate;
    let chunk_size = (FRAME_DURATION*lpc_rate) as usize;
    let mut analyser = LpcAnalyser::new(lpc_settings);
    let mut synthesiser = LpcSynthesiser::new(lpc_settings);

    match args.cmd {
        Command::Process { input, output } => {
            let (mut audio, rate) = read_wav_to_mono(input)?;
            let mut lowpass = BiquadFilter::new_lowpass(rate as f32, 3600.);
            let mut highpass = BiquadFilter::new_highpass(rate as f32, 100.);

            lowpass.apply_in_place(&mut audio);
            highpass.apply_in_place(&mut audio);

            let audio = downsample(&audio, rate, lpc_rate as usize);

            let frames = audio.chunks_exact(chunk_size)
                .map(|chunk| analyser.analyse(chunk))
                .collect::<Vec<LpcFrame>>();

            let mut audio_out = vec![0f32; frames.len()*chunk_size];
            let chunks = audio_out.chunks_exact_mut(chunk_size);

            for (chunk, frame) in chunks.zip(&frames) {
                synthesiser.synthesise(frame, chunk);
            }

            write_wav_mono(output, &audio_out, lpc_rate as usize)?;

            Ok(())
        }
    }
}

/*fn extend_frame(
    frames: &mut Vec<LpcFrame>, idx: usize, duration: f32,
    pitch_mul: f32, pitch_growth: f32,
    tremolo_growth: f32, tremolo_freq: f32
) {
    for i in 0..(duration/FRAME_DURATION) as usize {
        let t = i as f32*FRAME_DURATION;
        let tremolo_ampl = (t*tremolo_growth-2.).exp()-(-2f32).exp();
        let mut new_frame = frames[idx].clone();

        if let lpc::ExcitationSource::Voiced(ref mut freq) = new_frame.source {
            *freq = (*freq)*pitch_mul*(t*pitch_growth).exp();
            *freq *= 1.+tremolo_ampl*(6.2831853*tremolo_freq*t).cos();
        }

        frames.insert(idx+1+i, new_frame);
    }
}*/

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
