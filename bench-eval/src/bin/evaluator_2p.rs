use anyhow::Result;
use bench_eval::Timer;
use csv::Writer;
use fancy_garbling::twopac::semihonest::Evaluator;
use fancy_garbling::FancyInput;
use fancy_garbling::{Fancy, FancyArithmetic};
use ocelot::ot::AlszReceiver;
use scuttlebutt::{
    channel::{SymChannel, TrackChannel},
    AesRng,
};
use std::fs::OpenOptions;
use std::net::TcpStream;
use std::thread::sleep;
use std::time::Duration;

const MOD: u16 = 97;
const N: usize = 128;
const WARMUPS: usize = 10;
const TRIALS: usize = 30;

fn matmul<F>(f: &mut F, input_wires: &[F::Item]) -> Vec<F::Item>
where
    F: FancyArithmetic + Fancy,
{
    let mut outputs = Vec::with_capacity(N);
    for j in 0..N {
        let mut acc: Option<F::Item> = None;
        for k in 0..N {
            let prod = f.cmul(&input_wires[k], 5).unwrap();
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

fn run_trial(channel: &mut TrackChannel<SymChannel<TcpStream>>) -> Result<u128> {
    let mut rng = AesRng::new();
    let mut ev =
        Evaluator::<_, _, AlszReceiver, fancy_garbling::AllWire>::new(channel.clone(), rng)
            .unwrap();

    let mod_vec = vec![MOD; N];
    let input_wires = ev.receive_many(&mod_vec).unwrap();

    let timer = Timer::start();
    let _outs = matmul(&mut ev, &input_wires);
    let elapsed = timer.elapsed_ms();
    Ok(elapsed)
}

fn main() -> Result<()> {
    let mut wtr = Writer::from_writer(
        OpenOptions::new()
            .create(true)
            .append(true)
            .open("two_party_results_evaluator.csv")?,
    );
    wtr.write_record([
        "trial",
        "phase",
        "evaluation_ms",
        "bytes_sent",
        "bytes_recv",
    ])?;

    // Wait a bit for garbler to listen
    for _ in 0..5 {
        match TcpStream::connect("127.0.0.1:9000") {
            Ok(stream) => {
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
                    let eval_ms = run_trial(&mut track)?;
                    let bytes_sent = track.kilobytes_written() * 1024.0;
                    let bytes_recv = track.kilobytes_read() * 1024.0;
                    println!(
                        "trial {}: eval {} ms, sent {:.0} B, recv {:.0} B",
                        t, eval_ms, bytes_sent, bytes_recv
                    );
                    wtr.write_record(&[
                        t.to_string(),
                        "evaluator".to_string(),
                        eval_ms.to_string(),
                        bytes_sent.round().to_string(),
                        bytes_recv.round().to_string(),
                    ])?;
                }
                wtr.flush()?;
                return Ok(());
            }
            Err(_) => {
                sleep(Duration::from_secs(1));
            }
        }
    }
    anyhow::bail!("failed to connect to garbler on port 9000");
}
