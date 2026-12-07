use std::error::Error;

use riley_cuda::{
    BF16_SAMPLE_RECORD_WORDS, CudaBufferSpan, CudaBufferSpanMut, CudaContext, CudaDType,
    CudaDeviceBuffer, CudaPinnedHostBuffer, CudaRuntime, CudaStream, bf16_sample,
};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

fn upload(
    context: &CudaContext,
    stream: &mut CudaStream,
    staging: &mut CudaPinnedHostBuffer,
    bytes: &[u8],
) -> TestResult<CudaDeviceBuffer> {
    let mut buffer = context.allocate_device_buffer(u64::try_from(bytes.len())?)?;
    buffer.upload_from_slice(0, bytes, staging, stream)?;
    Ok(buffer)
}

fn bf16(value: f32) -> u16 {
    #[allow(clippy::cast_possible_truncation)]
    let bits = (value.to_bits() >> 16) as u16;
    bits
}

/// Samples `records` (row, word, inverse temperature, top-p) and returns
/// word 0 of each record.
fn sample(
    context: &CudaContext,
    stream: &mut CudaStream,
    logits: &[u16],
    vocabulary: usize,
    addressable: usize,
    records: &[[u32; 4]],
) -> TestResult<Vec<u32>> {
    let logit_bytes: Vec<u8> = logits.iter().flat_map(|bits| bits.to_ne_bytes()).collect();
    let record_bytes: Vec<u8> = records
        .iter()
        .flatten()
        .flat_map(|word| word.to_ne_bytes())
        .collect();
    let mut staging = context.allocate_pinned_host_buffer(u64::try_from(logit_bytes.len())?)?;
    let logits_device = upload(context, stream, &mut staging, &logit_bytes)?;
    let mut records_device = upload(context, stream, &mut staging, &record_bytes)?;
    {
        let logits_span =
            CudaBufferSpan::new(&logits_device, CudaDType::BF16, 0, logits_device.byte_len())?;
        let length = records_device.byte_len();
        let mut records_span =
            CudaBufferSpanMut::new(&mut records_device, CudaDType::U32, 0, length)?;
        bf16_sample(
            &logits_span,
            &mut records_span,
            u64::try_from(records.len())?,
            u64::try_from(logits.len() / vocabulary)?,
            u64::try_from(vocabulary)?,
            u64::try_from(addressable)?,
            stream,
        )?;
    }
    let mut out = vec![0_u8; record_bytes.len()];
    records_device.download_to_slice(0, &mut out, &mut staging, stream)?;
    Ok(out
        .chunks_exact(4 * BF16_SAMPLE_RECORD_WORDS)
        .map(|record| u32::from_ne_bytes([record[0], record[1], record[2], record[3]]))
        .collect())
}

#[test]
#[ignore = "remote GPU"]
fn device_sampling_follows_the_cumulative_rule_and_ignores_other_rows() -> TestResult {
    let runtime = CudaRuntime::initialize()?;
    let device = runtime.device(0)?;
    let context = device.create_context()?;
    let mut stream = context.create_stream()?;

    // Row 0: four tokens with probabilities 0.1, 0.2, 0.3, 0.4 at temperature 1
    // (log values), the rest far below. Words map to uniforms (w + 0.5) / 2^32.
    let vocabulary = 3000;
    let mut logits = vec![bf16(-60.0); 3 * vocabulary];
    for (token, probability) in [(10_usize, 0.1_f32), (20, 0.2), (30, 0.3), (40, 0.4)] {
        logits[token] = bf16(probability.ln());
    }
    // Rows 1 and 2: other content, used only as batch neighbours.
    for (index, value) in logits.iter_mut().enumerate().skip(vocabulary) {
        #[allow(clippy::cast_precision_loss)]
        let wave = ((index * 7919) % 97) as f32 / 10.0;
        *value = bf16(wave);
    }
    let one = 1.0_f32.to_bits();
    let word = |uniform: f64| -> u32 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let word = (uniform * 4_294_967_296.0) as u32;
        word
    };
    // Cumulative in token order: 10 -> 0.1, 20 -> 0.3, 30 -> 0.6, 40 -> 1.0.
    for (uniform, expected) in [(0.05, 10), (0.25, 20), (0.55, 30), (0.95, 40)] {
        let alone = sample(
            &context,
            &mut stream,
            &logits,
            vocabulary,
            vocabulary,
            &[[0, word(uniform), one, one]],
        )?;
        assert_eq!(alone, vec![expected], "uniform {uniform}");
        // The same record among other rows' records selects the same token.
        let batched = sample(
            &context,
            &mut stream,
            &logits,
            vocabulary,
            vocabulary,
            &[
                [1, 7, one, one],
                [0, word(uniform), one, one],
                [2, 99, one, one],
            ],
        )?;
        assert_eq!(batched[1], expected, "batched uniform {uniform}");
    }
    // top_p 0.65 keeps the values 0.4 and 0.3 (mass 0.7): the uniform scales
    // the kept mass, cumulative in token order 30 -> 0.3, 40 -> 0.7.
    let cut = 0.65_f32.to_bits();
    assert_eq!(
        sample(
            &context,
            &mut stream,
            &logits,
            vocabulary,
            vocabulary,
            &[[0, word(0.40), one, cut]]
        )?,
        vec![30]
    );
    assert_eq!(
        sample(
            &context,
            &mut stream,
            &logits,
            vocabulary,
            vocabulary,
            &[[0, word(0.45), one, cut]]
        )?,
        vec![40]
    );
    // Tokens past `addressable` are never chosen.
    assert_eq!(
        sample(
            &context,
            &mut stream,
            &logits,
            vocabulary,
            35,
            &[[0, word(0.95), one, one]]
        )?,
        vec![30]
    );
    // Invalid records report u32::MAX: row out of range, zero temperature scale.
    let invalid = sample(
        &context,
        &mut stream,
        &logits,
        vocabulary,
        vocabulary,
        &[[3, 0, one, one], [0, 0, 0, one]],
    )?;
    assert_eq!(invalid, vec![u32::MAX, u32::MAX]);
    Ok(())
}
