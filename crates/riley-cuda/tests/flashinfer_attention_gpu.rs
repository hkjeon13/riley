//! `FlashInfer` attention mode of the D128 two-stage attention (head size 64
//! and 128): every row's
//! output bytes (prompt and decode) must not depend on its tile alignment,
//! neighbouring rows, run order, the chunk a prompt arrives in or whether the
//! step also holds prompt rows; padding rows are zeros; and the output stays
//! within rounding distance of Riley's per-page path. Checked for every head
//! geometry in `GEOMETRIES` at short and long contexts.
#![allow(clippy::too_many_lines)]

use std::error::Error;

use riley_cuda::{
    CudaBufferSpan, CudaBufferSpanMut, CudaContext, CudaDType, CudaDeviceBuffer,
    CudaExecutionStream, CudaPinnedHostBuffer, CudaRuntime, CudaStream,
    DecodePartialReductionOrder, NativeBf16RaggedPagedSplitGqaD128TwoStageParams,
    NativeBf16RaggedPagedSplitGqaD128TwoStageWorkspaceLayout, PackedBatchHostV1, PackedBatchV1,
    begin_step_capture, end_step_capture, launch_step_graph,
    native_bf16_ragged_paged_split_gqa_d128_tensor_core_global_merge,
    native_bf16_ragged_paged_split_gqa_d128_tensor_core_global_merge_prompt_mma,
    set_native_d128_attention_flashinfer, set_native_flashinfer_full_grid,
    set_native_flashinfer_generated_kv_chunk, set_native_flashinfer_kv_chunk,
};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

type RowOutputs = (std::collections::HashMap<Row, Vec<u8>>, Vec<Vec<u8>>);

/// Query and key/value head counts and head size of one checked geometry.
#[derive(Clone, Copy, Debug)]
struct Heads {
    query: usize,
    key_value: usize,
    head: usize,
}

impl Heads {
    const fn row_width(self) -> usize {
        self.query * self.head
    }
}

/// Head size 128: Qwen2.5-3B first, then groups of 6, 7, 5, 2, 4, 3 and 1
/// query heads per key/value head. Head size 64: Llama-3.2-1B,
/// SmolLM2-1.7B, SmolLM2-360M, SmolLM2-135M and Qwen2.5-0.5B.
const GEOMETRIES: [Heads; 13] = [
    Heads {
        query: 16,
        key_value: 2,
        head: 128,
    },
    Heads {
        query: 12,
        key_value: 2,
        head: 128,
    },
    Heads {
        query: 28,
        key_value: 4,
        head: 128,
    },
    Heads {
        query: 40,
        key_value: 8,
        head: 128,
    },
    Heads {
        query: 16,
        key_value: 8,
        head: 128,
    },
    Heads {
        query: 32,
        key_value: 8,
        head: 128,
    },
    Heads {
        query: 24,
        key_value: 8,
        head: 128,
    },
    Heads {
        query: 4,
        key_value: 4,
        head: 128,
    },
    Heads {
        query: 32,
        key_value: 8,
        head: 64,
    },
    Heads {
        query: 32,
        key_value: 32,
        head: 64,
    },
    Heads {
        query: 15,
        key_value: 5,
        head: 64,
    },
    Heads {
        query: 9,
        key_value: 3,
        head: 64,
    },
    Heads {
        query: 14,
        key_value: 2,
        head: 64,
    },
];
const PAGE_SIZE: usize = 16;
const SCALE: f32 = 0.088_388_346;
const SEQUENCES: usize = 6;
/// Output rows launched past the active rows; they must come back as zeros.
const PADDING_ROWS: usize = 3;

/// One logical row: sequence and position.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Row {
    sequence: u32,
    position: u32,
}

fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn bf16_value(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn pattern(count: usize, multiplier: usize, offset: usize, modulus: u16, scale: f32) -> Vec<u8> {
    (0..count)
        .flat_map(|index| {
            let centered = f32::from(
                u16::try_from((index * multiplier + offset) % usize::from(modulus))
                    .expect("bounded fixture value"),
            ) - f32::from(modulus) / 2.0;
            bf16_bits(centered / scale).to_ne_bytes()
        })
        .collect()
}

// Non-periodic, high-dynamic-range scores expose rounding at softmax maxima
// that the small periodic fixture can miss. Keep each logical row's seed
// independent of its position in the packed batch.
fn random_pattern(count: usize, mut state: u64, scale: f32) -> Vec<u8> {
    (0..count)
        .flat_map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            #[allow(
                clippy::cast_precision_loss,
                reason = "The shifted state has 24 bits, all exactly representable in f32"
            )]
            let unit = (state >> 40) as f32 / 16_777_216.0;
            let value = (unit - 0.5) * scale;
            bf16_bits(value).to_ne_bytes()
        })
        .collect()
}

fn encode_u32(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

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

fn download(
    context: &CudaContext,
    stream: &mut CudaStream,
    buffer: &mut CudaDeviceBuffer,
) -> TestResult<Vec<u8>> {
    let mut staging = context.allocate_pinned_host_buffer(buffer.byte_len())?;
    buffer
        .copy_to_pinned_async(0, &mut staging, 0, buffer.byte_len(), stream)?
        .synchronize()?;
    let bytes = staging.to_vec()?;
    staging.close()?;
    Ok(bytes)
}

/// The query of a logical row is a function of the row alone, so the same row
/// carries the same query in every arrangement.
fn row_query(row: Row, row_width: usize, random_seed: Option<u64>, random_scale: f32) -> Vec<u8> {
    let seed = row.sequence as usize * 7_919 + row.position as usize * 104_729;
    if let Some(fixture) = random_seed {
        return random_pattern(row_width, fixture.wrapping_add(seed as u64), random_scale);
    }
    pattern(row_width, 11, seed % 9_973, 29, 9.0)
}

struct Pools {
    heads: Heads,
    random_seed: Option<u64>,
    random_scale: f32,
    graph: bool,
    pages_per_sequence: usize,
    page_capacity: usize,
    key_pool: CudaDeviceBuffer,
    value_pool: CudaDeviceBuffer,
    offsets: CudaDeviceBuffer,
    ids: CudaDeviceBuffer,
    valid: CudaDeviceBuffer,
    sequence_block_offsets: Vec<u32>,
    block_ids: Vec<u32>,
    valid_tokens: Vec<u16>,
}

fn execute<S: CudaExecutionStream + ?Sized>(
    params: &mut NativeBf16RaggedPagedSplitGqaD128TwoStageParams<'_>,
    prompt: Option<(u64, Option<(u64, u64)>)>,
    stream: &mut S,
) -> TestResult {
    if let Some((rows, generated)) = prompt {
        native_bf16_ragged_paged_split_gqa_d128_tensor_core_global_merge_prompt_mma(
            params, rows, generated, stream,
        )?;
    } else {
        native_bf16_ragged_paged_split_gqa_d128_tensor_core_global_merge(params, stream)?;
    }
    Ok(())
}

/// Runs the attention over `rows` in the given order and returns each active
/// row's output bytes, padding rows included. `prompt_kinds` selects the
/// prompt-row producer with those row kinds (and the generated-row list).
fn run(
    context: &CudaContext,
    stream: &mut CudaStream,
    staging: &mut CudaPinnedHostBuffer,
    pools: &Pools,
    rows: &[Row],
    prompt_kinds: Option<(&[u32], bool)>,
) -> TestResult<Vec<Vec<u8>>> {
    let row_count = rows.len();
    let row_width = pools.heads.row_width();
    let output_rows = row_count + PADDING_ROWS;
    let slots: Vec<u32> = rows.iter().map(|row| row.sequence).collect();
    let positions: Vec<u32> = rows.iter().map(|row| row.position).collect();
    let host = PackedBatchHostV1::new(
        &pools.sequence_block_offsets,
        &pools.block_ids,
        &pools.valid_tokens,
        &slots,
        &positions,
        u64::try_from(SEQUENCES * pools.pages_per_sequence)?,
    )?;
    let mut query_bytes: Vec<u8> = rows
        .iter()
        .flat_map(|row| row_query(*row, row_width, pools.random_seed, pools.random_scale))
        .collect();
    query_bytes.resize(output_rows * row_width * 2, 0);
    let query = upload(context, stream, staging, &query_bytes)?;
    let row_slots = upload(context, stream, staging, &encode_u32(&slots))?;
    // Row kinds follow the positions, then the `[count, rows...]` list of the
    // rows that are not prompt rows.
    let mut position_words = positions.clone();
    let mut generated = None;
    if let Some((kinds, with_list)) = prompt_kinds {
        position_words.extend_from_slice(kinds);
        if with_list {
            let list: Vec<u32> = (0..u32::try_from(row_count).expect("fixture dimensions fit"))
                .filter(|row| kinds[*row as usize] != 1)
                .collect();
            generated = Some((position_words.len() as u64, row_count as u64));
            position_words.push(u32::try_from(list.len()).expect("fixture dimensions fit"));
            position_words.extend_from_slice(&list);
            position_words.resize(position_words.len() + row_count - list.len(), 0);
        }
    }
    let position_buffer = upload(context, stream, staging, &encode_u32(&position_words))?;
    let layout = NativeBf16RaggedPagedSplitGqaD128TwoStageWorkspaceLayout::with_query_heads(
        u64::try_from(output_rows)?,
        u64::try_from(pools.page_capacity)?,
        u64::try_from(pools.heads.query)?,
    )?;
    let mut partial_states = context.allocate_device_buffer(layout.partial_state_bytes())?;
    let mut reduction_steps = context.allocate_device_buffer(layout.reduction_step_bytes())?;
    let mut reduction_normalizers =
        context.allocate_device_buffer(layout.reduction_normalizer_bytes())?;
    let mut output = upload(
        context,
        stream,
        staging,
        &vec![0x5a_u8; output_rows * row_width * 2],
    )?;
    {
        let (states_len, steps_len, normalizers_len, output_len) = (
            partial_states.byte_len(),
            reduction_steps.byte_len(),
            reduction_normalizers.byte_len(),
            output.byte_len(),
        );
        let mut params = NativeBf16RaggedPagedSplitGqaD128TwoStageParams {
            query: CudaBufferSpan::new(&query, CudaDType::BF16, 0, query.byte_len())?,
            key_pool: CudaBufferSpan::new(
                &pools.key_pool,
                CudaDType::BF16,
                0,
                pools.key_pool.byte_len(),
            )?,
            value_pool: CudaBufferSpan::new(
                &pools.value_pool,
                CudaDType::BF16,
                0,
                pools.value_pool.byte_len(),
            )?,
            partial_states: CudaBufferSpanMut::new(
                &mut partial_states,
                CudaDType::F32,
                0,
                states_len,
            )?,
            reduction_steps: CudaBufferSpanMut::new(
                &mut reduction_steps,
                CudaDType::F32,
                0,
                steps_len,
            )?,
            reduction_normalizers: CudaBufferSpanMut::new(
                &mut reduction_normalizers,
                CudaDType::F32,
                0,
                normalizers_len,
            )?,
            output: CudaBufferSpanMut::new(&mut output, CudaDType::BF16, 0, output_len)?,
            batch: PackedBatchV1::new(
                host,
                CudaBufferSpan::new(&pools.offsets, CudaDType::U32, 0, pools.offsets.byte_len())?,
                CudaBufferSpan::new(&pools.ids, CudaDType::U32, 0, pools.ids.byte_len())?,
                CudaBufferSpan::new(&pools.valid, CudaDType::U16, 0, pools.valid.byte_len())?,
                CudaBufferSpan::new(&row_slots, CudaDType::U32, 0, row_slots.byte_len())?,
                CudaBufferSpan::new(
                    &position_buffer,
                    CudaDType::U32,
                    0,
                    position_buffer.byte_len(),
                )?,
            )?,
            query_head_count: u64::try_from(pools.heads.query)?,
            key_value_head_count: u64::try_from(pools.heads.key_value)?,
            head_size: u64::try_from(pools.heads.head)?,
            output_row_count: u64::try_from(output_rows)?,
            partial_state_capacity: u64::try_from(pools.page_capacity)?,
            scale: SCALE,
            reduction_order: DecodePartialReductionOrder::LogicalAscending,
        };
        let prompt = prompt_kinds.map(|_| (row_count as u64, generated));
        if pools.graph {
            let graph = {
                let mut batch = stream.begin_command_batch()?;
                let graph = {
                    let mut commands = batch.commands();
                    begin_step_capture(&mut commands)?;
                    // Two layers share a plan, and every capture must still
                    // record its first planner even after an eager call.
                    execute(&mut params, prompt, &mut commands)?;
                    execute(&mut params, prompt, &mut commands)?;
                    end_step_capture(&mut commands)?
                };
                batch.finish()?;
                graph
            };
            for _ in 0..2 {
                let mut batch = stream.begin_command_batch()?;
                launch_step_graph(&mut batch.commands(), &graph)?;
                batch.finish()?;
            }
            graph.close()?;
        } else {
            execute(&mut params, prompt, stream)?;
        }
    }
    stream.synchronize()?;
    let bytes = download(context, stream, &mut output)?;
    for buffer in [
        query,
        row_slots,
        position_buffer,
        partial_states,
        reduction_steps,
        reduction_normalizers,
        output,
    ] {
        buffer.close()?;
    }
    Ok(bytes
        .chunks_exact(row_width * 2)
        .map(<[u8]>::to_vec)
        .collect())
}

fn rows(sequence: u32, positions: impl IntoIterator<Item = u32>) -> Vec<Row> {
    positions
        .into_iter()
        .map(|position| Row { sequence, position })
        .collect()
}

#[test]
#[ignore = "remote GPU"]
fn flashinfer_rows_are_batch_invariant_and_close_to_the_page_path() -> TestResult {
    let runtime = CudaRuntime::initialize()?;
    for heads in GEOMETRIES {
        check_geometry(&runtime, heads, 20, 24, None, 0, None)?;
        check_geometry(&runtime, heads, 60, 64, None, 0, None)?;
        check_geometry(
            &runtime,
            heads,
            60,
            64,
            Some(0x9e37_79b9_7f4a_7c15),
            0,
            None,
        )?;
    }
    check_high_amplitude_against_f64(&runtime, HIGH_AMPLITUDE, 12.0)?;
    check_high_amplitude_against_f64(&runtime, HIGH_AMPLITUDE_D64, 12.0)?;
    // Qwen2.5-7B's last layer reaches |QK| ~ 1e5, beyond FlashInfer's finite
    // -5e4 mask value in raw QK units.
    let largest = check_high_amplitude_against_f64(&runtime, QWEN25_7B, 192.0)?;
    assert!(
        largest > 5.0e4,
        "fixture must exceed the mask range, got {largest}"
    );
    // Fixed KV chunks: 256 tokens (the screened size) and 64 tokens (many
    // chunks per row at both context lengths).
    for chunk in [256, 64] {
        set_native_flashinfer_kv_chunk(chunk);
        for heads in GEOMETRIES
            .into_iter()
            .filter(|heads| heads.head == 64)
            .chain([GEOMETRIES[0]])
        {
            check_geometry(&runtime, heads, 20, 24, None, chunk, None)?;
            check_geometry(
                &runtime,
                heads,
                60,
                64,
                Some(0x9e37_79b9_7f4a_7c15),
                chunk,
                None,
            )?;
        }
        check_high_amplitude_against_f64(&runtime, HIGH_AMPLITUDE_D64, 12.0)?;
        println!("kv_chunk={chunk} done");
    }
    // The served default of two-KV-head models: prompt rows split at 512,
    // generated rows at 256.
    set_native_flashinfer_kv_chunk(512);
    assert!(!set_native_flashinfer_generated_kv_chunk(Some(128)));
    assert!(set_native_flashinfer_generated_kv_chunk(Some(256)));
    for heads in GEOMETRIES {
        check_geometry(
            &runtime,
            heads,
            60,
            64,
            Some(0x9e37_79b9_7f4a_7c15),
            512,
            Some(256),
        )?;
    }
    assert!(set_native_flashinfer_generated_kv_chunk(None));
    println!("kv_chunk=512 generated=256 done");
    set_native_flashinfer_kv_chunk(0);
    set_native_d128_attention_flashinfer(0);
    Ok(())
}

/// The KV pools of `SEQUENCES` sequences of `pages_per_sequence` pages, with
/// patterned or seeded random keys and values.
fn make_pools(
    context: &CudaContext,
    stream: &mut CudaStream,
    staging: &mut CudaPinnedHostBuffer,
    heads: Heads,
    pages_per_sequence: usize,
    page_capacity: usize,
    random_seed: Option<u64>,
) -> TestResult<Pools> {
    let physical_blocks = SEQUENCES * pages_per_sequence;
    let pool_elements = physical_blocks * heads.key_value * PAGE_SIZE * heads.head;
    let sequence_block_offsets: Vec<u32> = (0..=SEQUENCES)
        .map(|sequence| {
            u32::try_from(sequence * pages_per_sequence).expect("fixture dimensions fit")
        })
        .collect();
    let block_ids: Vec<u32> = (0..physical_blocks)
        .map(|block| {
            u32::try_from((block * 29 + 5) % physical_blocks).expect("fixture dimensions fit")
        })
        .collect();
    let valid_tokens =
        vec![u16::try_from(PAGE_SIZE).expect("fixture dimensions fit"); physical_blocks];
    Ok(Pools {
        heads,
        random_seed,
        random_scale: 4.0,
        graph: false,
        pages_per_sequence,
        page_capacity,
        key_pool: upload(
            context,
            stream,
            staging,
            &random_seed.map_or_else(
                || pattern(pool_elements, 5, 3, 31, 10.0),
                |seed| random_pattern(pool_elements, seed, 4.0),
            ),
        )?,
        value_pool: upload(
            context,
            stream,
            staging,
            &random_seed.map_or_else(
                || pattern(pool_elements, 13, 9, 37, 24.0),
                |seed| random_pattern(pool_elements, seed ^ 0xd1b5_4a32_d192_ed03, 2.0),
            ),
        )?,
        offsets: upload(
            context,
            stream,
            staging,
            &encode_u32(&sequence_block_offsets),
        )?,
        ids: upload(context, stream, staging, &encode_u32(&block_ids))?,
        valid: upload(
            context,
            stream,
            staging,
            &valid_tokens
                .iter()
                .flat_map(|value| value.to_ne_bytes())
                .collect::<Vec<u8>>(),
        )?,
        sequence_block_offsets,
        block_ids,
        valid_tokens,
    })
}

/// Steps above 1,024 rows take the planner that gives each thread two rows;
/// every row must keep the bytes it gets in steps the one-row-per-thread
/// planner plans.
fn check_wide_plan(runtime: &CudaRuntime, heads: Heads) -> TestResult {
    let context = runtime.device(0)?.create_context()?;
    let mut stream = context.create_stream()?;
    let mut staging = context.allocate_pinned_host_buffer(256 << 20)?;
    let pools = make_pools(
        &context,
        &mut stream,
        &mut staging,
        heads,
        80,
        80,
        Some(0x2545_f491_4f6c_dd1d),
    )?;
    let prompt = |sequence: u32, positions: std::ops::Range<u32>| -> Vec<(Row, u32)> {
        positions
            .map(|position| (Row { sequence, position }, 1))
            .collect()
    };
    // Four requests, 2,000 rows: the wide step, then the same rows in steps
    // of at most 1,024 rows.
    let parts = [
        prompt(0, 0..700),
        prompt(1, 100..700),
        prompt(2, 0..500),
        prompt(3, 1000..1200),
    ];
    let wide: Vec<(Row, u32)> = parts.concat();
    assert!(wide.len() > 1024 && wide.len() + PADDING_ROWS <= 2048);
    set_native_d128_attention_flashinfer(1);
    let (wide_rows, padding) = run_kinds(&context, &mut stream, &mut staging, &pools, &wide, true)?;
    assert!(
        padding.iter().flatten().all(|byte| *byte == 0),
        "padding rows must be zeros"
    );
    let (first, _) = run_kinds(
        &context,
        &mut stream,
        &mut staging,
        &pools,
        &[&parts[0][..], &parts[3][..]].concat(),
        true,
    )?;
    let (second, _) = run_kinds(
        &context,
        &mut stream,
        &mut staging,
        &pools,
        &[&parts[1][..], &parts[2][..]].concat(),
        true,
    )?;
    let mut narrow = first;
    narrow.extend(second);
    assert_eq!(narrow.len(), wide_rows.len());
    for (row, bytes) in &wide_rows {
        assert!(
            bytes
                .chunks_exact(2)
                .all(|pair| !bf16_value(u16::from_ne_bytes([pair[0], pair[1]])).is_nan()),
            "{row:?} is NaN"
        );
        assert_eq!(
            Some(bytes),
            narrow.get(row),
            "{row:?} differs in the wide step"
        );
    }
    set_native_d128_attention_flashinfer(0);
    Ok(())
}

#[test]
#[ignore = "remote GPU"]
fn wide_steps_keep_every_rows_bytes() -> TestResult {
    let runtime = CudaRuntime::initialize()?;
    for chunk in [0, 512] {
        set_native_flashinfer_kv_chunk(chunk);
        for heads in [GEOMETRIES[0], GEOMETRIES[2], GEOMETRIES[12]] {
            check_wide_plan(&runtime, heads)?;
        }
        println!("wide kv_chunk={chunk} done");
    }
    set_native_flashinfer_kv_chunk(0);
    Ok(())
}

/// Runs `rows` with their kinds and returns each row's bytes by address and
/// the padding rows.
fn run_kinds(
    context: &CudaContext,
    stream: &mut CudaStream,
    staging: &mut CudaPinnedHostBuffer,
    pools: &Pools,
    rows: &[(Row, u32)],
    with_list: bool,
) -> TestResult<RowOutputs> {
    let addresses: Vec<Row> = rows.iter().map(|(row, _)| *row).collect();
    let kinds: Vec<u32> = rows.iter().map(|(_, kind)| *kind).collect();
    let output = run(
        context,
        stream,
        staging,
        pools,
        &addresses,
        Some((&kinds, with_list)),
    )?;
    let by_row = addresses
        .iter()
        .copied()
        .zip(output.iter().cloned())
        .collect();
    Ok((by_row, output[rows.len()..].to_vec()))
}

#[allow(clippy::too_many_lines)]
fn check_geometry(
    runtime: &CudaRuntime,
    heads: Heads,
    pages_per_sequence: usize,
    page_capacity: usize,
    random_seed: Option<u64>,
    outer_chunk: u64,
    generated_chunk: Option<u64>,
) -> TestResult {
    let context = runtime.device(0)?.create_context()?;
    let mut stream = context.create_stream()?;
    let mut staging = context.allocate_pinned_host_buffer(128 << 20)?;

    let mut pools = make_pools(
        &context,
        &mut stream,
        &mut staging,
        heads,
        pages_per_sequence,
        page_capacity,
        random_seed,
    )?;

    let last = u32::try_from(pages_per_sequence * PAGE_SIZE - 1).expect("fixture dimensions fit");
    let prompt = |sequence: u32, positions: std::ops::RangeInclusive<u32>| -> Vec<(Row, u32)> {
        positions
            .map(|position| (Row { sequence, position }, 1))
            .collect()
    };
    let decode = |sequence: u32, positions: &[u32]| -> Vec<(Row, u32)> {
        positions
            .iter()
            .map(|&position| (Row { sequence, position }, 0))
            .collect()
    };
    // Prompt runs from position 0, across pages and query tiles, a late long
    // run and a short one; decode rows of every page class of other
    // sequences.
    let run_a = prompt(0, 0..=69);
    let run_b = prompt(1, 60..=100);
    let run_c = prompt(2, (last - 40)..=last);
    let run_d = prompt(3, 15..=17);
    let decodes = [
        decode(4, &[0, 15, 16, 255, last]),
        decode(5, &[64, 127, 300, last - 1]),
    ]
    .concat();
    let mut reference = Vec::new();
    for part in [&run_a, &decodes[..3], &run_b, &run_c, &decodes[3..], &run_d] {
        reference.extend_from_slice(part);
    }

    set_native_d128_attention_flashinfer(0);
    let (page_path, _) = run_kinds(
        &context,
        &mut stream,
        &mut staging,
        &pools,
        &reference,
        true,
    )?;
    set_native_d128_attention_flashinfer(1);
    let (flashinfer, padding) = run_kinds(
        &context,
        &mut stream,
        &mut staging,
        &pools,
        &reference,
        true,
    )?;
    assert!(
        padding.iter().flatten().all(|byte| *byte == 0),
        "padding rows must be zeros"
    );
    set_native_flashinfer_full_grid(true);
    let (full_grid, _) = run_kinds(
        &context,
        &mut stream,
        &mut staging,
        &pools,
        &reference,
        true,
    )?;
    set_native_flashinfer_full_grid(false);
    assert_eq!(
        full_grid, flashinfer,
        "the strided grid must match one CTA per item"
    );
    if let Some(generated) = generated_chunk {
        // Prompt rows take the bytes of the prompt chunk alone and every other
        // row those of the generated-row chunk alone.
        assert!(set_native_flashinfer_generated_kv_chunk(None));
        let (prompt_only, _) = run_kinds(
            &context,
            &mut stream,
            &mut staging,
            &pools,
            &reference,
            true,
        )?;
        set_native_flashinfer_kv_chunk(generated);
        let (generated_only, _) = run_kinds(
            &context,
            &mut stream,
            &mut staging,
            &pools,
            &reference,
            true,
        )?;
        set_native_flashinfer_kv_chunk(outer_chunk);
        assert!(set_native_flashinfer_generated_kv_chunk(Some(generated)));
        for (row, kind) in &reference {
            let expected = if *kind == 1 {
                &prompt_only
            } else {
                &generated_only
            };
            assert_eq!(
                flashinfer[row], expected[row],
                "{row:?} kind {kind}: wrong KV chunk"
            );
        }
    }
    if page_capacity > pages_per_sequence {
        // Every row fits one chunk that is smaller than the page capacity,
        // so the partial states and the merge run and must change nothing.
        set_native_flashinfer_kv_chunk((pages_per_sequence * PAGE_SIZE) as u64);
        let (one_chunk, _) = run_kinds(
            &context,
            &mut stream,
            &mut staging,
            &pools,
            &reference,
            true,
        )?;
        set_native_flashinfer_kv_chunk(outer_chunk);
        if outer_chunk == 0 {
            assert_eq!(one_chunk, flashinfer, "one chunk must match no split");
        }
    }
    pools.graph = true;
    let (graph_output, graph_padding) = run_kinds(
        &context,
        &mut stream,
        &mut staging,
        &pools,
        &reference,
        true,
    )?;
    assert!(graph_padding.iter().flatten().all(|byte| *byte == 0));
    assert_eq!(
        graph_output, flashinfer,
        "captured attention must match eager attention"
    );
    pools.graph = false;

    let mut checked = 0_usize;
    let mut expect =
        |output: &std::collections::HashMap<Row, Vec<u8>>, rows: &[(Row, u32)], what: &str| {
            for (row, _) in rows {
                assert_eq!(
                    output[row], flashinfer[row],
                    "{row:?}: output depends on {what}"
                );
                checked += 1;
            }
        };
    // Other orders and query-tile alignments, with and without the list.
    for (lead, with_list) in [(1, false), (2, true), (5, false)] {
        let mut rows = decodes[..lead].to_vec();
        for part in [&run_d, &run_c, &decodes[lead..], &run_b, &run_a] {
            rows.extend_from_slice(part);
        }
        let (output, _) = run_kinds(
            &context,
            &mut stream,
            &mut staging,
            &pools,
            &rows,
            with_list,
        )?;
        expect(&output, &rows, "order or alignment");
    }
    // Decode rows alone (a decode-only step), each run alone, and run A in
    // three prefill chunks (each chunk its own call).
    let (output, _) = run_kinds(&context, &mut stream, &mut staging, &pools, &decodes, false)?;
    expect(&output, &decodes, "the step holding prompt rows");
    for run_rows in [&run_a, &run_b, &run_c, &run_d] {
        let (output, _) = run_kinds(&context, &mut stream, &mut staging, &pools, run_rows, false)?;
        expect(&output, run_rows, "neighbours");
    }
    for chunk in [&run_a[..5], &run_a[5..37], &run_a[37..]] {
        let mut rows = chunk.to_vec();
        rows.extend_from_slice(&decodes[2..4]);
        let (output, _) = run_kinds(&context, &mut stream, &mut staging, &pools, &rows, false)?;
        expect(&output, &rows, "the prefill chunk");
    }
    // A long prompt (sequence 3 from position 20) in serving-like prefill
    // chunks of different sizes, next to decode rows: each split must give the
    // rows the bytes of the whole run.
    let long_last = last.min(419);
    let long_run = prompt(3, 20..=long_last);
    let mut long_checked = 0_usize;
    let (long_whole, _) = run_kinds(
        &context,
        &mut stream,
        &mut staging,
        &pools,
        &long_run,
        false,
    )?;
    for cuts in [
        vec![256],
        vec![100, 356],
        vec![17, 81, 300],
        vec![64, 128, 192, 256, 320],
    ] {
        let mut begin = 0_usize;
        for end in cuts.iter().copied().chain(std::iter::once(long_run.len())) {
            let end = end.min(long_run.len());
            if end <= begin {
                continue;
            }
            let mut rows = decodes[..2].to_vec();
            rows.extend_from_slice(&long_run[begin..end]);
            let (output, _) = run_kinds(&context, &mut stream, &mut staging, &pools, &rows, true)?;
            let chunk_rows = &long_run[begin..end];
            for (row, _) in chunk_rows {
                assert_eq!(
                    output[row], long_whole[row],
                    "{row:?}: long prompt output depends on the chunk {cuts:?}"
                );
            }
            expect(&output, &[], "nothing");
            long_checked += chunk_rows.len();
            begin = end;
        }
    }
    // Each decode row as a single-row step.
    for row in &decodes {
        let (output, _) = run_kinds(
            &context,
            &mut stream,
            &mut staging,
            &pools,
            std::slice::from_ref(row),
            false,
        )?;
        expect(&output, std::slice::from_ref(row), "being alone");
    }

    let mut elements = 0_usize;
    let mut identical = 0_usize;
    let mut worst = 0.0_f32;
    let mut reported = 0_usize;
    for (row, kind) in &reference {
        let mut row_worst = 0.0_f32;
        let mut worst_element = 0_usize;
        for (index, (a, b)) in flashinfer[row]
            .chunks_exact(2)
            .zip(page_path[row].chunks_exact(2))
            .enumerate()
        {
            let x = bf16_value(u16::from_ne_bytes([a[0], a[1]]));
            let y = bf16_value(u16::from_ne_bytes([b[0], b[1]]));
            if (x - y).abs() > row_worst {
                row_worst = (x - y).abs();
                worst_element = index;
            }
        }
        if row_worst > 0.03125 && reported < 12 {
            println!(
                "MISMATCH heads={heads:?} pages={pages_per_sequence} row={row:?} kind={kind} max={row_worst} at head={} depth={}",
                worst_element / heads.head,
                worst_element % heads.head
            );
            reported += 1;
        }
        for (a, b) in flashinfer[row]
            .chunks_exact(2)
            .zip(page_path[row].chunks_exact(2))
        {
            let x = bf16_value(u16::from_ne_bytes([a[0], a[1]]));
            let y = bf16_value(u16::from_ne_bytes([b[0], b[1]]));
            assert!(
                x.is_finite() && y.is_finite(),
                "non-finite attention output"
            );
            worst = worst.max((x - y).abs());
            elements += 1;
            identical += usize::from(a == b);
        }
    }
    assert!(
        worst <= 0.03125,
        "the FlashInfer path differs from the page path by {worst}"
    );
    println!(
        "flashinfer query_heads={} key_value_heads={} pages={pages_per_sequence} random_seed={random_seed:?} invariant_rows={checked} long_chunk_rows={long_checked} elements={elements} identical_to_page_path={identical} max_abs_difference={worst}",
        heads.query, heads.key_value,
    );

    let Pools {
        key_pool,
        value_pool,
        offsets,
        ids,
        valid,
        ..
    } = pools;
    for buffer in [key_pool, value_pool, offsets, ids, valid] {
        buffer.close()?;
    }
    staging.close()?;
    stream.close()?;
    context.synchronize()?;
    context.close()?;
    Ok(())
}

const HIGH_AMPLITUDE: Heads = Heads {
    query: 32,
    key_value: 8,
    head: 128,
};
const HIGH_AMPLITUDE_D64: Heads = Heads {
    query: 32,
    key_value: 8,
    head: 64,
};
const QWEN25_7B: Heads = Heads {
    query: 28,
    key_value: 4,
    head: 128,
};

// A large cross-mode difference is not by itself an accuracy oracle. Check
// the high-amplitude fixture that exceeded the page-path proximity bound
// against a separately implemented f64 softmax over the actual BF16 inputs.
// Queries and keys are uniform in [-amplitude / 2, amplitude / 2]; returns
// the largest |QK| (before scaling) of the checked rows.
fn check_high_amplitude_against_f64(
    runtime: &CudaRuntime,
    heads: Heads,
    amplitude: f32,
) -> TestResult<f64> {
    let context = runtime.device(0)?.create_context()?;
    let mut stream = context.create_stream()?;
    let mut staging = context.allocate_pinned_host_buffer(128 << 20)?;
    let pages_per_sequence = 60;
    let physical_blocks = SEQUENCES * pages_per_sequence;
    let seed = 0x9e37_79b9_7f4a_7c15;
    let elements = physical_blocks * heads.key_value * PAGE_SIZE * heads.head;
    let keys = random_pattern(elements, seed, amplitude);
    let values = random_pattern(elements, seed ^ 0xd1b5_4a32_d192_ed03, 2.0);
    let offsets: Vec<u32> = (0..=SEQUENCES)
        .map(|s| u32::try_from(s * pages_per_sequence).expect("fixture dimensions fit"))
        .collect();
    let ids: Vec<u32> = (0..physical_blocks)
        .map(|b| u32::try_from((b * 29 + 5) % physical_blocks).expect("fixture dimensions fit"))
        .collect();
    let valid = vec![u16::try_from(PAGE_SIZE).expect("fixture dimensions fit"); physical_blocks];
    let pools = Pools {
        heads,
        random_seed: Some(seed),
        random_scale: amplitude,
        graph: false,
        pages_per_sequence,
        page_capacity: 64,
        key_pool: upload(&context, &mut stream, &mut staging, &keys)?,
        value_pool: upload(&context, &mut stream, &mut staging, &values)?,
        offsets: upload(&context, &mut stream, &mut staging, &encode_u32(&offsets))?,
        ids: upload(&context, &mut stream, &mut staging, &encode_u32(&ids))?,
        valid: upload(
            &context,
            &mut stream,
            &mut staging,
            &valid
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect::<Vec<_>>(),
        )?,
        sequence_block_offsets: offsets,
        block_ids: ids,
        valid_tokens: valid,
    };
    let mut mixed: Vec<_> = rows(0, 0..70).into_iter().map(|r| (r, 1)).collect();
    mixed.extend(rows(3, 128..398).into_iter().map(|r| (r, 1)));
    let decodes: Vec<_> = [(4, 255), (4, 959), (5, 64), (5, 127), (5, 300), (5, 958)]
        .into_iter()
        .map(|(sequence, position)| (Row { sequence, position }, 0))
        .collect();
    mixed.extend_from_slice(&decodes);
    set_native_d128_attention_flashinfer(0);
    let (page, _) = run_kinds(&context, &mut stream, &mut staging, &pools, &mixed, true)?;
    set_native_d128_attention_flashinfer(1);
    let (candidate, _) = run_kinds(&context, &mut stream, &mut staging, &pools, &mixed, true)?;
    for row in &decodes {
        let (alone, _) = run_kinds(
            &context,
            &mut stream,
            &mut staging,
            &pools,
            std::slice::from_ref(row),
            false,
        )?;
        assert_eq!(
            alone[&row.0], candidate[&row.0],
            "high-amplitude row depends on its neighbours"
        );
    }
    let sampled: Vec<Row> = decodes
        .iter()
        .map(|r| r.0)
        .chain([
            Row {
                sequence: 0,
                position: 0,
            },
            Row {
                sequence: 0,
                position: 69,
            },
            Row {
                sequence: 3,
                position: 128,
            },
            Row {
                sequence: 3,
                position: 397,
            },
        ])
        .collect();
    let decode = |bytes: &[u8]| -> Vec<f64> {
        bytes
            .chunks_exact(2)
            .map(|b| f64::from(bf16_value(u16::from_ne_bytes([b[0], b[1]]))))
            .collect()
    };
    let keys = decode(&keys);
    let values = decode(&values);
    let mut candidate_error = 0.0_f64;
    let mut page_error = 0.0_f64;
    let mut checked = 0;
    let mut largest_logit = 0.0_f64;
    for row in sampled {
        let query = decode(&row_query(row, heads.row_width(), Some(seed), amplitude));
        let actual = decode(&candidate[&row]);
        let baseline = decode(&page[&row]);
        for head in 0..heads.query {
            let kv_head = head / (heads.query / heads.key_value);
            let offset = |token: usize| {
                let logical = pools.sequence_block_offsets[row.sequence as usize] as usize
                    + token / PAGE_SIZE;
                ((pools.block_ids[logical] as usize * heads.key_value + kv_head) * PAGE_SIZE
                    + token % PAGE_SIZE)
                    * heads.head
            };
            let mut scores: Vec<f64> = (0..=row.position as usize)
                .map(|token| {
                    let at = offset(token);
                    let logit = (0..heads.head)
                        .map(|d| query[head * heads.head + d] * keys[at + d])
                        .sum::<f64>();
                    largest_logit = largest_logit.max(logit.abs());
                    logit * f64::from(SCALE)
                })
                .collect();
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for score in &mut scores {
                *score = (*score - maximum).exp();
            }
            let denominator: f64 = scores.iter().sum();
            let mut numerator = vec![0.0_f64; heads.head];
            for (token, weight) in scores.into_iter().enumerate() {
                let at = offset(token);
                for d in 0..heads.head {
                    numerator[d] += weight * values[at + d];
                }
            }
            for d in 0..heads.head {
                let expected = numerator[d] / denominator;
                candidate_error =
                    candidate_error.max((actual[head * heads.head + d] - expected).abs());
                page_error = page_error.max((baseline[head * heads.head + d] - expected).abs());
                checked += 1;
            }
        }
    }
    assert!(
        candidate_error <= 0.007_812_5,
        "high-amplitude attention differs from f64 reference by {candidate_error}"
    );
    println!(
        "high_amplitude_f64 heads={heads:?} amplitude={amplitude} max_raw_logit={largest_logit} elements={checked} candidate_max_abs={candidate_error} page_max_abs={page_error}"
    );
    let Pools {
        key_pool,
        value_pool,
        offsets,
        ids,
        valid,
        ..
    } = pools;
    for buffer in [key_pool, value_pool, offsets, ids, valid] {
        buffer.close()?;
    }
    staging.close()?;
    stream.close()?;
    context.synchronize()?;
    context.close()?;
    Ok(largest_logit)
}
