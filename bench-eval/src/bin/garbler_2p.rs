use anyhow::Result;
use bench_eval::Timer;
use csv::Writer;
use fancy_garbling::twopac::semihonest::Garbler;
use fancy_garbling::FancyInput;
use fancy_garbling::{Fancy, FancyArithmetic};
use ocelot::ot::AlszSender;
use scuttlebutt::{
    channel::{SymChannel, TrackChannel},
    AesRng,
};
use std::fs::OpenOptions;
use std::net::TcpListener;

const MOD: u16 = 97;
const N: usize = 128; // vector size for 128×128 matmul
const WARMUPS: usize = 10;
const TRIALS: usize = 30;

fn matmul<F>(f: &mut F, input_wires: &[F::Item]) -> Vec<F::Item>
where
    F: FancyArithmetic + Fancy,
{
    // Weight matrix is constant 5.
    let mut outputs = Vec::with_capacity(N);
    for j in 0..N {
        let mut acc: Option<F::Item> = None;
        for k in 0..N {
            let prod = f.cmul(&input_wires[k], 5).unwrap(); // constant weight
            acc = Some(match acc {
                Some(prev) => f.add(&prev, &prod).unwrap(),
                None => prod,
            });
        }
        outputs.push(acc.expect("acc exists"));
    }
    f.outputs(&outputs).unwrap();
    outputs
}

fn run_trial(channel: &mut TrackChannel<SymChannel<std::net::TcpStream>>) -> Result<u128> {
    let mut rng = AesRng::new();
    let mut gb =
        Garbler::<_, _, AlszSender, fancy_garbling::AllWire>::new(channel.clone(), rng).unwrap();

    let inputs: Vec<u16> = vec![3u16; N];
    let input_wires = gb.encode_many(&inputs, &vec![MOD; N]).unwrap();

    let timer = Timer::start();
    let _outs = matmul(&mut gb, &input_wires);
    let elapsed = timer.elapsed_ms();
    Ok(elapsed)
}

fn main() -> Result<()> {
    // CSV writer (append mode)
    let mut wtr = Writer::from_writer(
        OpenOptions::new()
            .create(true)
            .append(true)
            .open("two_party_results_garbler.csv")?,
    );
    wtr.write_record(["trial", "phase", "garbling_ms", "bytes_sent", "bytes_recv"])?;

    let listener = TcpListener::bind("0.0.0.0:9000")?;
    println!("[garbler] listening on 0.0.0.0:9000");
    let (stream, addr) = listener.accept()?;
    println!("[garbler] connection from {}", addr);
    stream.set_nodelay(true)?;

    let sym = SymChannel::new(stream);
    let mut track = TrackChannel::new(sym);

    // Warm-ups
    for _ in 0..WARMUPS {
        track.clear();
        let _ = run_trial(&mut track)?;
    }

    // Timed trials
    for t in 0..TRIALS {
        track.clear();
        let garble_ms = run_trial(&mut track)?;
        let bytes_sent = track.kilobytes_written() * 1024.0;
        let bytes_recv = track.kilobytes_read() * 1024.0;
        println!(
            "trial {}: garbling {} ms, sent {:.0} B, recv {:.0} B",
            t, garble_ms, bytes_sent, bytes_recv
        );
        wtr.write_record(&[
            t.to_string(),
            "garbler".to_string(),
            garble_ms.to_string(),
            bytes_sent.round().to_string(),
            bytes_recv.round().to_string(),
        ])?;
    }
    wtr.flush()?;
    Ok(())
}
