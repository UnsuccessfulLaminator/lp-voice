mod biquad;
mod lpc;

use biquad::BiquadFilter;
use lpc::{LpcAnalyser, LpcSynthesiser, LpcFrame};

use std::path::{PathBuf, Path};
use std::sync::mpsc::{self, Sender, Receiver};
use clap::{Parser, Subcommand};
use hound::{WavReader, WavSpec, WavWriter};
use cpal::traits::{HostTrait, DeviceTrait, StreamTrait};
use anyhow::anyhow;



const FRAME_DURATION: f32 = 0.025;

#[derive(Subcommand)]
enum Command {
    Process {
        input: PathBuf,
        output: PathBuf
    },
    Live
}

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    cmd: Command
}

struct LiveInputState {
    chunk_size: usize,
    buf: Vec<f32>,
    analyser: LpcAnalyser,
    frame_tx: Sender<LpcFrame>
}

struct LiveOutputState {
    chunk_size: usize,
    buf: Vec<f32>,
    synthesiser: LpcSynthesiser,
    frame_rx: Receiver<LpcFrame>
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let lpc_settings = lpc::SETTINGS_8_KHZ;

    match args.cmd {
        Command::Live => cmd_live(lpc_settings),
        Command::Process { input, output } => {
            cmd_process(&input, &output, lpc_settings)
        }
    }
}

fn cmd_live(settings: lpc::Settings) -> anyhow::Result<()> {
    let host = cpal::default_host();
    let dev = host.default_output_device()
        .ok_or(anyhow!("No output device"))?;

    let chunk_size = (FRAME_DURATION*settings.sample_rate) as usize;
    let (frame_tx, frame_rx) = mpsc::channel();

    let config = cpal::StreamConfig {
        channels: 1,
        sample_rate: 8000,
        buffer_size: cpal::BufferSize::Fixed(chunk_size as u32)
    };

    let mut input_state = LiveInputState {
        chunk_size,
        buf: vec![],
        analyser: LpcAnalyser::new(settings),
        frame_tx
    };

    let mut output_state = LiveOutputState {
        chunk_size,
        buf: vec![],
        synthesiser: LpcSynthesiser::new(settings),
        frame_rx
    };

    let in_stream = dev.build_input_stream(
        &config,
        move |data, _| data_in_callback(data, &mut input_state),
        |err| println!("Input stream error: {err}"),
        None
    )?;

    let out_stream = dev.build_output_stream(
        &config,
        move |data, _| data_out_callback(data, &mut output_state),
        |err| println!("Output stream error: {err}"),
        None
    )?;

    out_stream.play()?;
    in_stream.play()?;

    std::thread::sleep(std::time::Duration::from_secs(1000));

    Ok(())
}

fn data_out_callback(data: &mut [i16], state: &mut LiveOutputState) {
    let buf = &mut state.buf;

    while buf.len() < data.len() {
        let buf_len = buf.len();

        if let Ok(mut frame) = state.frame_rx.recv() {
            vocode_frame(&mut frame, -12., 4.);

            buf.resize(buf_len+state.chunk_size, 0.);
            state.synthesiser.synthesise(&frame, &mut buf[buf_len..]);
        }
        else { return; }
    }

    for (sample_out, sample_in) in data.iter_mut().zip(&buf[..]) {
        *sample_out = (sample_in*i16::MAX as f32) as i16;
    }

    buf.drain(..data.len());
}

fn data_in_callback(data: &[i16], state: &mut LiveInputState) {
    let chunk_size = state.chunk_size;
    let buf = &mut state.buf;

    buf.extend(data.iter().map(|&x| x as f32/i16::MAX as f32));

    for chunk in buf.chunks_exact(chunk_size) {
        let _ = state.frame_tx.send(state.analyser.analyse(chunk));
    }

    buf.drain(..(buf.len()/chunk_size)*chunk_size);
}

fn cmd_process(
    input: impl AsRef<Path>, output: impl AsRef<Path>, settings: lpc::Settings
) -> anyhow::Result<()> {
    let (mut audio, rate) = read_wav_to_mono(input)?;

    BiquadFilter::new_lowpass(rate as f32, 3600.).apply_in_place(&mut audio);
    BiquadFilter::new_highpass(rate as f32, 100.).apply_in_place(&mut audio);

    let chunk_size = (FRAME_DURATION*settings.sample_rate) as usize;
    let audio_in = downsample(&audio, rate, settings.sample_rate as usize);
    let mut audio_out = vec![0f32; (audio_in.len()/chunk_size)*chunk_size];
    let chunks_in = audio_in.chunks_exact(chunk_size);
    let chunks_out = audio_out.chunks_exact_mut(chunk_size);

    let mut analyser = LpcAnalyser::new(settings);
    let mut synthesiser = LpcSynthesiser::new(settings);

    for (chunk_in, chunk_out) in chunks_in.zip(chunks_out) {
        synthesiser.synthesise(&analyser.analyse(chunk_in), chunk_out);
    }

    write_wav_mono(output, &audio_out, settings.sample_rate as usize)?;

    Ok(())
}

fn vocode_frame(frame: &mut LpcFrame, semitone_shift: f32, semitone_inc: f32) {
    if let lpc::ExcitationSource::Voiced(freq) = &mut frame.source {
        let mut semitone = (*freq).log2()*12.;

        semitone -= semitone_shift;
        semitone = (semitone/semitone_inc).round()*semitone_inc;

        *freq = (semitone/12.).exp2();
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
