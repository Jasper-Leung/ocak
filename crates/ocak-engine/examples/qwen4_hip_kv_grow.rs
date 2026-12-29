//! Growth and shrink integration check for the dynamic device KV cache.
//!
//! Usage: qwen4_hip_kv_grow [model] [prefill] [decode] [dump.bin]
//! Env: OCAK_QWEN4_KV_BASE (default 5120), MAX_CTX/AB_MAX_CTX (default 6000).
use ocak_engine::exec::{Executor, Out};
use ocak_engine::qwen4_hip::Qwen4HipExec;
use ocak_gguf::GgufFile;
use std::sync::Arc;

fn model_path() -> String {
    if let Some(p) = std::env::args().nth(1) {
        return p;
    }
    let home = std::env::var("HOME").unwrap_or_default();
    format!("{home}/PolyStrata-data/models/qwen4-gsq-swift-IQ3_XXS/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
}

fn main() {
    let path = model_path();
    let prefill_n: usize = std::env::args().nth(2).and_then(|v| v.parse().ok()).unwrap_or(4000);
    let decode_n: usize = std::env::args().nth(3).and_then(|v| v.parse().ok()).unwrap_or(2000);
    let dump = std::env::args().nth(4).unwrap_or_else(|| "/tmp/opencode/kv_grow.bin".into());
    let max_ctx: usize = std::env::var("MAX_CTX")
        .or_else(|_| std::env::var("AB_MAX_CTX"))
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6000);

    let g = Arc::new(GgufFile::open(&path).expect("open model"));
    let mut ex = Qwen4HipExec::new(Arc::clone(&g), max_ctx).expect("exec");
    ex.reset_recurrent().unwrap();
    let total = prefill_n + decode_n;
    let toks: Vec<u32> = (0..total).map(|i| (i as u32) % 3000 + 1).collect();
    let pt: Vec<u32> = Vec::new();
    let out = Out {
        logits: false,
        hidden: false,
    };

    // prefill
    ex.forward_batch(&toks[..prefill_n], 0, &pt, out).expect("prefill");

    // verify 3 tokens
    ex.reserve_verify_state(3);
    let chunk: Vec<u32> = toks[prefill_n..prefill_n + 3].to_vec();
    let _ = ex.forward_verify_logits(&chunk, prefill_n, &pt).expect("verify");
    ex.restore_recurrent_to(2).expect("restore");

    // decode rest
    let pos = prefill_n + 3;
    let end = total;
    for i in pos..end {
        ex.forward(
            toks[i],
            i,
            &pt,
            Out {
                logits: i + 1 == end,
                hidden: false,
            },
        )
        .expect("decode");
    }
    // ensure logits computed for final (if decode_n==3, last already logits true)
    if decode_n <= 3 {
        // recompute not needed
    }

    let lg = ex.logits().to_vec();
    let mut blob = Vec::with_capacity(lg.len() * 4);
    for v in &lg {
        blob.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&dump, &blob).expect("write dump");
    println!(
        "kv_grow max_ctx={} prefill={} decode={} first64sum={:.6}",
        max_ctx,
        prefill_n,
        decode_n,
        lg.iter().take(64).map(|&v| v as f64).sum::<f64>()
    );

    // Shrink back to the base tier (the engine does this on fresh requests / idle release) and
    // verify the smaller buffers can still run a forward.
    let base = std::env::var("OCAK_QWEN4_KV_BASE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(5120)
        .min(max_ctx);
    let shrink_on = !matches!(
        std::env::var("OCAK_QWEN4_SHRINK").ok().as_deref(),
        Some("0") | Some("false") | Some("FALSE")
    );
    let before_shrink = ex.kv_capacity().expect("kv capacity");
    if shrink_on && base > 0 && before_shrink > base {
        assert!(ex.idle_shrink_target().is_some(), "grown KV should have an idle shrink target");
        ex.reserve_context(0, true).expect("shrink");
        let after_shrink = ex.kv_capacity().expect("kv capacity");
        assert_eq!(after_shrink, base, "shrink target");
        ex.reset_recurrent().expect("reset after shrink");
        let sanity: Vec<u32> = (0..32).map(|i| (i as u32) % 3000 + 1).collect();
        ex.forward_batch(
            &sanity,
            0,
            &pt,
            Out {
                logits: true,
                hidden: false,
            },
        )
        .expect("post-shrink forward");
        assert!(ex.logits().iter().all(|v| v.is_finite()), "post-shrink logits must be finite");
        println!(
            "kv_shrink max_ctx={} {} -> {} tokens, post-shrink forward ok",
            max_ctx, before_shrink, after_shrink
        );
    }
}
