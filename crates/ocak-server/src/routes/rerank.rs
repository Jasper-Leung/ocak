//! Scores of documents for a query (`/v1/rerank`), with the request and reply of Jina, Cohere and llama.cpp, or those
//! of Hugging Face's text-embeddings-inference when the request has `texts`.
use crate::*;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use tokio::sync::oneshot;

const MAX_DOCUMENTS: usize = 1000;
/// Documents between two looks at whether the client still waits.
const STEP: usize = 16;
const NO_MODEL: &str = "no reranker in the models directories; bge-reranker-v2-m3 and Qwen3-Reranker work";

#[derive(serde::Deserialize)]
pub(crate) struct RerankRequest {
    model: Option<String>,
    query: String,
    /// Texts, or objects with a `text`.
    documents: Option<Vec<Value>>,
    texts: Option<Vec<Value>>,
    top_n: Option<usize>,
    #[serde(default)]
    return_documents: bool,
    #[serde(default)]
    return_text: bool,
    /// The model's own numbers instead of 0 to 1.
    #[serde(default)]
    raw_scores: bool,
}

pub(crate) async fn rerank(State(st): State<Arc<AppState>>, crate::body::Body(req): crate::body::Body<RerankRequest>) -> Response {
    st.requests_total.fetch_add(1, Ordering::Relaxed);
    let bad = |m: String| oai_error(StatusCode::BAD_REQUEST, m);
    let entry = match &req.model {
        Some(m) => match st.find_model(m) {
            Some(e) if e.is_reranker => e,
            Some(e) => return bad(format!("`{}` is not a reranker", e.id)),
            None => return oai_error(StatusCode::NOT_FOUND, "model not found"),
        },
        None => match st.catalog().iter().find(|e| e.is_reranker) {
            Some(e) => e.clone(),
            None => return oai_error(StatusCode::NOT_FOUND, NO_MODEL),
        },
    };
    let tei = req.texts.is_some();
    let Some(documents) = req.texts.or(req.documents) else {
        return bad("`documents` is missing".into());
    };
    if req.query.trim().is_empty() {
        return bad("`query` is empty".into());
    }
    if documents.is_empty() || documents.len() > MAX_DOCUMENTS {
        return bad(format!("`documents` takes 1 to {MAX_DOCUMENTS} texts"));
    }
    let text = |d: Value| match d {
        Value::String(s) => Some(s),
        Value::Object(mut o) => match o.remove("text") {
            Some(Value::String(s)) => Some(s),
            _ => None,
        },
        _ => None,
    };
    let Some(documents) = documents.into_iter().map(text).collect::<Option<Vec<String>>>() else {
        return bad("every document is a text, or an object with a `text`".into());
    };
    let encoder = entry.is_encoder();
    if !encoder {
        if let Err(e) = st.ensure_native(&entry).await {
            return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e);
        }
    }
    let (tx, rx) = oneshot::channel();
    let (query, model, raw) = (req.query, entry.id.clone(), req.raw_scores);
    tokio::task::spawn_blocking(move || {
        let left = "the client left".to_string();
        let mut scores = Vec::with_capacity(documents.len());
        let res = if encoder {
            st.with_encoder(&entry, |enc| {
                for part in documents.chunks(STEP) {
                    if tx.is_closed() {
                        return Err(left);
                    }
                    let part = enc.score(&query, part).map_err(|e| e.to_string())?;
                    // These models are trained with the sigmoid of their number as the probability.
                    scores.extend(part.into_iter().map(|(s, n)| (if raw { s } else { 1.0 / (1.0 + (-s).exp()) }, n)));
                }
                Ok(())
            })
        } else {
            st.with_native_blocking(&entry.id, |eng| {
                for d in &documents {
                    if tx.is_closed() {
                        return Ok(Err(left));
                    }
                    scores.push(eng.score_document(&query, d)?);
                }
                Ok(Ok(()))
            })
            .and_then(|r| r)
        };
        let _ = tx.send(res.map(|()| (scores, documents)));
    });
    let (scores, documents) = match rx.await {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(_) => return oai_error(StatusCode::INTERNAL_SERVER_ERROR, "scoring failed"),
    };
    let tokens: usize = scores.iter().map(|s| s.1).sum();
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|a, b| scores[*b].0.total_cmp(&scores[*a].0));
    order.truncate(req.top_n.unwrap_or(usize::MAX));
    let label = if tei { "score" } else { "relevance_score" };
    let results: Vec<Value> = order
        .into_iter()
        .map(|i| {
            let mut r = json!({ "index": i, label: scores[i].0 });
            if tei && req.return_text {
                r["text"] = json!(documents[i]);
            } else if !tei && req.return_documents {
                r["document"] = json!({ "text": documents[i] });
            }
            r
        })
        .collect();
    if tei {
        return Json(results).into_response();
    }
    Json(json!({
        "object": "list",
        "model": model,
        "results": results,
        "usage": { "prompt_tokens": tokens, "total_tokens": tokens }
    }))
    .into_response()
}
