//! Typed questions about a state for decision models (`/v1/systemone`, TypeSafe's System One API).
use crate::*;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use ocak_engine::exec::EngineError;
use serde_json::{json, Value};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use tokio::sync::oneshot;

const NO_MODEL: &str = "no decision model in the models directories; d1, T-Decision, pplx-decider and Nemotron Decision work";

pub(crate) async fn systemone(State(st): State<Arc<AppState>>, Json(body): Json<Value>) -> Response {
    st.requests_total.fetch_add(1, Ordering::Relaxed);
    let entry = match body.get("model").filter(|m| !m.is_null()) {
        Some(m) => {
            let Some(name) = m.as_str() else {
                return oai_error(StatusCode::BAD_REQUEST, "`model` must be a string");
            };
            match st.find_model(name) {
                Some(e) if e.is_decision => e,
                Some(e) => return oai_error(StatusCode::NOT_IMPLEMENTED, format!("`{}` is not a decision model", e.id)),
                None => return oai_error(StatusCode::NOT_FOUND, "model not found"),
            }
        }
        None => match st.catalog().iter().find(|e| e.is_decision) {
            Some(e) => e.clone(),
            None => return oai_error(StatusCode::NOT_FOUND, NO_MODEL),
        },
    };
    if let Err(e) = ocak_engine::decision::validate_request(&body) {
        return match e {
            EngineError::Unsupported(_) => oai_error(StatusCode::NOT_IMPLEMENTED, e),
            _ => oai_error(StatusCode::BAD_REQUEST, e),
        };
    }
    if let Err(e) = st.ensure_native(&entry).await {
        return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    let (tx, rx) = oneshot::channel();
    let model = entry.id.clone();
    tokio::task::spawn_blocking(move || {
        let res = st.with_native_blocking(&entry.id, |eng| match eng.decide(&body, &|| tx.is_closed()) {
            // The request's fault, not the engine's.
            Err(e @ (EngineError::Input(_) | EngineError::Context(_))) => Ok(Err((StatusCode::BAD_REQUEST, e.to_string()))),
            Err(e @ EngineError::Unsupported(_)) => Ok(Err((StatusCode::NOT_IMPLEMENTED, e.to_string()))),
            r => r.map(Ok),
        });
        let _ = tx.send(res);
    });
    match rx.await {
        Ok(Ok(Ok(Some((answers, tokens))))) => Json(json!({
            "model": model,
            "answers": answers,
            "usage": { "input_tokens": tokens, "output_tokens": 0 }
        }))
        .into_response(),
        Ok(Ok(Err((status, m)))) => oai_error(status, m),
        Ok(Err(e)) => oai_error(StatusCode::INTERNAL_SERVER_ERROR, e),
        _ => oai_error(StatusCode::INTERNAL_SERVER_ERROR, "the decision failed"),
    }
}
