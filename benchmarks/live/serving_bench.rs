//! Paired-run HTTP client for Riley and the vLLM reference server.
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::error::Error;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::time::Instant;

#[derive(Serialize)]
struct RequestResult {
    request: usize,
    prompt_sha256: String,
    output_sha256: String,
    prompt_tokens: u64,
    completion_tokens: u32,
    finish_reason: String,
    ttft_ms: f64,
    e2e_ms: f64,
    tpot_ms: Option<f64>,
    content_gaps_ms: Vec<f64>,
}

fn hash(text: &str) -> String {
    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(text.as_bytes()) {
        write!(hex, "{byte:02x}").expect("write into String");
    }
    hex
}

fn answer(
    base: &str,
    model: &str,
    request: usize,
    words: usize,
    max_tokens: usize,
) -> Result<RequestResult, Box<dyn Error + Send + Sync>> {
    let prompt = format!(
        "Case {request}. Summarize the following passage in detail. {}",
        "The river crosses a wide valley and provides water to nearby farms. "
            .split_ascii_whitespace()
            .cycle()
            .take(words)
            .collect::<Vec<_>>()
            .join(" ")
    );
    let body = json!({
        "model": model, "prompt": prompt, "temperature": 0,
        "max_tokens": max_tokens, "stream": true, "stream_options": {"include_usage": true}
    });
    let start = Instant::now();
    let mut curl = Command::new("curl")
        .args([
            "--silent",
            "--show-error",
            "--fail-with-body",
            "--no-buffer",
            "--connect-timeout",
            "5",
            "--max-time",
            "180",
            "-H",
            "Content-Type: application/json",
            "--data-binary",
        ])
        .arg(body.to_string())
        .arg(format!("{}/v1/completions", base.trim_end_matches('/')))
        .stdout(Stdio::piped())
        .spawn()?;

    let reader = BufReader::new(curl.stdout.take().expect("piped stdout"));
    let result = read_stream(reader, start, request, &prompt);
    if result.is_err() {
        let _ = curl.kill();
    }
    let status = curl.wait()?;
    let result = result?;
    if !status.success() {
        return Err(format!("curl exited with {status}").into());
    }
    Ok(result)
}

fn read_stream(
    reader: impl BufRead,
    start: Instant,
    request: usize,
    prompt: &str,
) -> Result<RequestResult, Box<dyn Error + Send + Sync>> {
    let mut output = String::new();
    let mut arrivals = Vec::new();
    let mut usage = (None, None);
    let mut reason = None;
    let mut done = false;
    for line in reader.lines() {
        let line = line?;
        let Some(payload) = line.strip_prefix("data:") else {
            continue;
        };
        if payload.trim() == "[DONE]" {
            done = true;
            continue;
        }
        let event: Value = serde_json::from_str(payload)?;
        if let Some(error) = event.get("error") {
            return Err(format!("stream error: {error}").into());
        }
        if let Some(text) = event["choices"][0]["text"]
            .as_str()
            .filter(|s| !s.is_empty())
        {
            output.push_str(text);
            arrivals.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        if let Some(finish) = event["choices"][0]["finish_reason"].as_str() {
            reason = Some(finish.to_owned());
        }
        if event["usage"].is_object() {
            usage = (
                event["usage"]["prompt_tokens"].as_u64(),
                event["usage"]["completion_tokens"].as_u64(),
            );
        }
    }
    if !done {
        return Err("stream ended before [DONE]".into());
    }
    let ttft_ms = *arrivals.first().ok_or("empty completion")?;
    let completion_tokens = u32::try_from(
        usage
            .1
            .filter(|&count| count > 0)
            .ok_or("missing completion usage")?,
    )?;
    let last = *arrivals.last().ok_or("empty completion")?;
    Ok(RequestResult {
        request,
        prompt_sha256: hash(prompt),
        output_sha256: hash(&output),
        prompt_tokens: usage.0.ok_or("missing prompt usage")?,
        completion_tokens,
        finish_reason: reason.ok_or("missing finish reason")?,
        ttft_ms,
        e2e_ms: start.elapsed().as_secs_f64() * 1000.0,
        tpot_ms: (completion_tokens > 1)
            .then(|| (last - ttft_ms) / (f64::from(completion_tokens) - 1.0)),
        content_gaps_ms: arrivals.windows(2).map(|pair| pair[1] - pair[0]).collect(),
    })
}

fn percentile(values: impl Iterator<Item = f64>, rank: usize) -> Option<f64> {
    let mut values: Vec<_> = values.collect();
    values.sort_by(f64::total_cmp);
    let index = (values.len() * rank).div_ceil(100).checked_sub(1)?;
    values.get(index).copied()
}

fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [base, model, concurrency, requests, words, max_tokens] = args.as_slice() else {
        return Err(
            "usage: serving_bench BASE_URL MODEL CONCURRENCY REQUESTS PROMPT_WORDS MAX_TOKENS"
                .into(),
        );
    };
    let concurrency: usize = concurrency.parse()?;
    let requests: usize = requests.parse()?;
    let words = words.parse()?;
    let max_tokens = max_tokens.parse()?;
    if !(1..=128).contains(&concurrency) || requests < concurrency || max_tokens == 0 {
        return Err(
            "require 1–128 concurrent clients, at least that many requests and positive max tokens"
                .into(),
        );
    }
    for request in 0..concurrency {
        answer(
            base,
            model,
            requests.checked_add(request).ok_or("too many requests")?,
            words,
            max_tokens,
        )?;
    }
    let started = Instant::now();
    let mut results = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..concurrency)
            .map(|worker| {
                scope.spawn(move || {
                    (worker..requests)
                        .step_by(concurrency)
                        .map(|request| answer(base, model, request, words, max_tokens))
                        .collect::<Result<Vec<_>, _>>()
                })
            })
            .collect();
        let mut responses = Vec::with_capacity(requests);
        for handle in handles {
            responses.extend(handle.join().map_err(|_| "HTTP worker panicked")??);
        }
        Ok::<_, Box<dyn Error + Send + Sync>>(responses)
    })?;
    let seconds = started.elapsed().as_secs_f64();
    results.sort_by_key(|row| row.request);
    let completed_tokens = results
        .iter()
        .map(|row| f64::from(row.completion_tokens))
        .sum::<f64>();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "model": model, "seconds": seconds, "concurrency": concurrency, "requests": requests,
            "prompt_words": words, "max_tokens": max_tokens, "output_tok_s": completed_tokens / seconds,
            "ttft_p50_ms": percentile(results.iter().map(|r| r.ttft_ms), 50),
            "ttft_p95_ms": percentile(results.iter().map(|r| r.ttft_ms), 95),
            "e2e_p95_ms": percentile(results.iter().map(|r| r.e2e_ms), 95),
            "tpot_p50_ms": percentile(results.iter().filter_map(|r| r.tpot_ms), 50),
            "content_gap_p99_ms": percentile(results.iter().flat_map(|r| r.content_gaps_ms.iter().copied()), 99),
            "records": results,
        }))?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_requires_usage_and_done() {
        let events = r#"data: {"choices":[{"text":"hello","finish_reason":null}]}

data: {"choices":[{"text":" world","finish_reason":"length"}]}

data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2}}

"#;
        assert!(read_stream(events.as_bytes(), Instant::now(), 0, "prompt").is_err());
        let complete = format!("{events}data: [DONE]\n\n");
        let row = read_stream(complete.as_bytes(), Instant::now(), 0, "prompt").unwrap();
        assert_eq!(row.prompt_tokens, 3);
        assert_eq!(row.completion_tokens, 2);
        assert_eq!(row.finish_reason, "length");
        assert_eq!(row.output_sha256, hash("hello world"));
        assert_eq!(row.content_gaps_ms.len(), 1);
    }
}
