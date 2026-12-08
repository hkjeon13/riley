//! Choose a canonical seed band for the 15-slot routing-fuzz workflow.
use std::io::Read;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const MAX_BASE: u64 = u64::MAX - 150_000;
    let input = std::env::var("INPUT_ROTATION_BASE")?;
    if input.is_empty() {
        let mut random = std::fs::File::open("/dev/urandom")?;
        loop {
            let mut bytes = [0; 8];
            random.read_exact(&mut bytes)?;
            let value = u64::from_ne_bytes(bytes);
            if value <= MAX_BASE {
                println!("{value}");
                return Ok(());
            }
        }
    }
    let value = input.parse::<u64>()?;
    if value.to_string() != input || value > MAX_BASE {
        return Err("rotation_base must be canonical decimal and leave room for 15 slots".into());
    }
    println!("{value}");
    Ok(())
}
