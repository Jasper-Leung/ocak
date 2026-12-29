use super::*;

#[test]
fn moe_prefill_batch_fits_vram_and_ring() {
    let row = 300 << 10; // Qwen3-30B-A3B: about 300 KB per token
    assert_eq!(fit_prefill_batch(PREFILL_BATCH_MOE, 4 << 30, row, None), 2048);
    assert_eq!(fit_prefill_batch(PREFILL_BATCH_MOE, 800 << 20, row, None), 1024);
    assert_eq!(fit_prefill_batch(PREFILL_BATCH_MOE, 100 << 20, row, None), PREFILL_BATCH_TIGHT);
    // A batch must never exceed what the sliding-window ring absorbs, however much VRAM is free.
    assert_eq!(fit_prefill_batch(PREFILL_BATCH_MOE, u64::MAX, row, Some(512)), 512);
    const { assert!(PREFILL_BATCH <= crate::swa_pool::SWA_CHUNK) };
}

/// Checking drafts gives the logits of single steps, bit for bit, or drafts could change the text:
/// `OCAK_VERIFY_MODEL=file.gguf cargo test --release -p ocak-engine verify_matches_single -- --ignored --nocapture`.
/// The model must fit in VRAM.
#[test]
#[ignore = "needs a Vulkan GPU and a model"]
fn verify_matches_single_steps_bitwise() {
    let Ok(p) = std::env::var("OCAK_VERIFY_MODEL") else {
        return;
    };
    let g = Arc::new(GgufFile::open(&p).unwrap());
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    crate::exec::set_max_verify(8);
    let mut e = VkExec::new(g, cfg, 128, 0, None).unwrap();
    assert!(e.reserve_verify_state(7) >= 7);
    let toks: Vec<u32> = (0..1400u32).map(|i| 1000 + (i * 7919) % 20000).collect();
    let pt: Vec<u32> = (0..100).collect();
    let out = Out {
        logits: true,
        hidden: false,
    };
    let (mut done, mut bad) = (0, 0);
    for (at, n) in [(3usize, 2usize), (12, 8), (300, 4), (400, 8), (1019, 8)] {
        e.forward_batch(&toks[done..at], done, &pt, out).unwrap();
        let state = e.export_recurrent().unwrap();
        let single: Vec<Vec<f32>> = (at..at + n)
            .map(|i| {
                e.forward(toks[i], i, &pt, out).unwrap();
                e.logits().to_vec()
            })
            .collect();
        if let Some(s) = &state {
            e.import_recurrent(s).unwrap();
        }
        let (rows, _) = e.forward_verify_logits(&toks[at..at + n], at, &pt).unwrap().unwrap();
        for (i, (a, b)) in single.iter().zip(&rows).enumerate() {
            let d = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            if a != b {
                bad += 1;
                eprintln!("token {} of {n} at {at}: logits differ by up to {d}", i + 1);
            }
        }
        done = at + n;
    }
    assert_eq!(bad, 0, "{p}: rows that differ");
    eprintln!("{p}: bit-identical");
}

/// The last rows alone, as the MTP head reads them after a prompt, are the same rows as in a full read:
/// `OCAK_VERIFY_MODEL=file.gguf cargo test --release -p ocak-engine hidden_tail -- --ignored --nocapture`.
#[test]
#[ignore = "needs a Vulkan GPU and a model"]
fn hidden_tail_is_the_end_of_all_rows() {
    let Ok(p) = std::env::var("OCAK_VERIFY_MODEL") else {
        return;
    };
    let g = Arc::new(GgufFile::open(&p).unwrap());
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    let mut e = VkExec::new(g, cfg, 128, 0, None).unwrap();
    let toks: Vec<u32> = (0..500u32).map(|i| 1000 + (i * 7919) % 20000).collect();
    let pt: Vec<u32> = (0..32).collect();
    let out = Out {
        logits: true,
        hidden: true,
    };
    e.reset_recurrent().unwrap();
    let all = e.forward_batch_collect_hiddens(&toks, 0, &pt, out).unwrap();
    e.reset_recurrent().unwrap();
    let tail = e.forward_batch_collect_hiddens_tail(&toks, 0, &pt, 100).unwrap();
    assert_eq!(tail.len(), 500);
    assert!(tail[400..] == all[400..], "the last 100 rows differ");
    assert!(e.hidden() == all[499], "the last hidden state differs");
}
