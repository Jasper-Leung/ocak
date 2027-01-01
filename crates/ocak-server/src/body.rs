//! JSON request bodies, read the way clients write them.
use axum::extract::rejection::JsonRejection;
use axum::extract::{FromRequest, Request};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer};
use serde_json::{json, Value};

/// As `axum::Json`, except that a field of `null` counts as missing (many clients send every field that they know), and
/// that a body that cannot be used is a 400 with an error object in the shape of the API.
pub(crate) struct Body<T>(pub(crate) T);

impl<T: DeserializeOwned, S: Send + Sync> FromRequest<S> for Body<T> {
    type Rejection = Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Response> {
        let anthropic = req.uri().path().starts_with("/v1/messages");
        let fail = |status: StatusCode, message: String| {
            if anthropic {
                let error = json!({ "type": "invalid_request_error", "message": message });
                return (status, Json(json!({ "type": "error", "error": error }))).into_response();
            }
            crate::oai_error(status, message)
        };
        let mut body = match Json::<Value>::from_request(req, state).await {
            Ok(Json(v)) => v,
            Err(JsonRejection::JsonSyntaxError(e)) => return Err(fail(StatusCode::BAD_REQUEST, e.body_text())),
            Err(e) => return Err(fail(e.status(), e.body_text())),
        };
        if let Some(fields) = body.as_object_mut() {
            fields.retain(|_, v| !v.is_null());
        }
        serde_json::from_value(body)
            .map(Self)
            .map_err(|e| fail(StatusCode::BAD_REQUEST, format!("invalid request: {e}")))
    }
}

/// A count where a negative number means "no limit" (llama.cpp's -1).
pub(crate) fn limit<'de, D: Deserializer<'de>>(d: D) -> Result<Option<usize>, D::Error> {
    let n = Option::<serde_json::Number>::deserialize(d)?;
    n.map(|n| match (n.as_u64(), n.as_f64()) {
        (Some(n), _) => Ok(Some(n as usize)),
        (None, Some(f)) if f < 0.0 => Ok(None),
        (None, Some(f)) if f.fract() == 0.0 => Ok(Some(f as usize)),
        _ => Err(serde::de::Error::custom(format!("{n} is not a whole number"))),
    })
    .transpose()
    .map(Option::flatten)
}

/// `top_k`, where both 0 and a negative number turn it off.
pub(crate) fn top_k<'de, D: Deserializer<'de>>(d: D) -> Result<Option<usize>, D::Error> {
    limit(d).map(|k| Some(k.unwrap_or(0)))
}

/// OpenAI's `logit_bias`: token ids with a number from -100 (never) to 100 (always).
pub(crate) fn logit_bias<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<(u32, f32)>, D::Error> {
    use serde::de::Error;
    let map = std::collections::BTreeMap::<String, f32>::deserialize(d)?;
    if map.len() > 1024 {
        return Err(D::Error::custom("logit_bias takes at most 1024 tokens"));
    }
    map.into_iter()
        .map(|(t, b)| {
            let id = t
                .parse()
                .map_err(|_| D::Error::custom(format!("logit_bias: {t:?} is not the id of a token")))?;
            if !(-100.0..=100.0).contains(&b) {
                return Err(D::Error::custom("logit_bias must be between -100 and 100"));
            }
            Ok((id, b))
        })
        .collect()
}
