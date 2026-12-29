//! Server-side chat history persistence for the web UI (`.ocak-chats/` next to the models directory,
//! matching `.ocak-attachments/`). Allows accessing the same conversations across browsers/devices.
use crate::*;
use axum::body::Bytes;
use axum::extract::{Path as AxPath, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;

const MAX_CHAT_BYTES: usize = 4 * 1024 * 1024;
const MAX_CHATS: usize = 200;

static CHATS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn chats_dir(st: &AppState) -> Option<PathBuf> {
    st.cfg.models_dirs.first().map(|d| d.join(".ocak-chats"))
}

fn valid_chat_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn err(code: StatusCode, msg: &str) -> Response {
    (code, Json(json!({ "error": { "message": msg } }))).into_response()
}

pub(crate) async fn chats_list(State(st): State<Arc<AppState>>) -> Response {
    let Some(dir) = chats_dir(&st) else {
        return Json(json!([])).into_response();
    };
    let r = tokio::task::spawn_blocking(move || -> Vec<Value> {
        let _g = CHATS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(rd) = std::fs::read_dir(&dir) else {
            return Vec::new();
        };
        let mut items: Vec<Value> = rd
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".json"))
            .filter_map(|e| std::fs::read(e.path()).ok())
            .filter_map(|b| serde_json::from_slice::<Value>(&b).ok())
            .filter(|v| v.is_object() && v.get("id").and_then(|x| x.as_str()).is_some_and(valid_chat_id))
            .collect();
        items.sort_by(|a, b| {
            let ta = a.get("updated").and_then(|x| x.as_u64()).unwrap_or(0);
            let tb = b.get("updated").and_then(|x| x.as_u64()).unwrap_or(0);
            tb.cmp(&ta)
        });
        items.truncate(MAX_CHATS);
        items
    })
    .await;
    match r {
        Ok(items) => Json(items).into_response(),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

pub(crate) async fn chat_put(State(st): State<Arc<AppState>>, AxPath(id): AxPath<String>, body: Bytes) -> Response {
    if !valid_chat_id(&id) {
        return err(StatusCode::BAD_REQUEST, "invalid chat id");
    }
    if body.is_empty() || body.len() > MAX_CHAT_BYTES {
        return err(StatusCode::BAD_REQUEST, "chat payload empty or too large");
    }
    let Some(dir) = chats_dir(&st) else {
        return err(StatusCode::SERVICE_UNAVAILABLE, "no models directory configured");
    };
    let parsed: Value = match serde_json::from_slice::<Value>(&body) {
        Ok(v) if v.is_object() => v,
        _ => return err(StatusCode::BAD_REQUEST, "invalid JSON chat object"),
    };
    if parsed.get("id").and_then(|x| x.as_str()) != Some(id.as_str()) {
        return err(StatusCode::BAD_REQUEST, "chat id in body must match the URL id");
    }
    let bytes = match serde_json::to_vec(&parsed) {
        Ok(b) => b,
        Err(e) => return err(StatusCode::BAD_REQUEST, &e.to_string()),
    };
    // Same reading of `updated` as in `chats_list`: the oldest chat there is the first one evicted.
    let updated = std::time::Duration::from_millis(parsed.get("updated").and_then(|x| x.as_u64()).unwrap_or(0));
    let id_c = id.clone();
    let r = tokio::task::spawn_blocking(move || -> std::io::Result<()> {
        let _g = CHATS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        std::fs::create_dir_all(&dir)?;
        let path = dir.join(format!("{id_c}.json"));
        let tmp = dir.join(format!("{id_c}.tmp"));
        let written = std::fs::write(&tmp, &bytes);
        // Eviction goes by file time. A time that the system cannot store leaves the current one.
        if let Some(t) = std::time::UNIX_EPOCH.checked_add(updated) {
            let _ = std::fs::File::options().write(true).open(&tmp).and_then(|f| f.set_modified(t));
        }
        if let Err(e) = written.and_then(|_| std::fs::rename(&tmp, &path)) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        // Evict oldest chats past MAX_CHATS.
        if let Ok(rd) = std::fs::read_dir(&dir) {
            let mut files: Vec<(std::time::SystemTime, PathBuf)> = rd
                .filter_map(|e| e.ok())
                .filter(|e| e.file_name().to_string_lossy().ends_with(".json"))
                .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
                .collect();
            if files.len() > MAX_CHATS {
                files.sort();
                let drop_n = files.len() - MAX_CHATS;
                for (_, p) in files.into_iter().filter(|(_, p)| *p != path).take(drop_n) {
                    let _ = std::fs::remove_file(p);
                }
            }
        }
        Ok(())
    })
    .await;
    match r {
        Ok(Ok(())) => Json(json!({ "id": id })).into_response(),
        Ok(Err(e)) => err(StatusCode::INTERNAL_SERVER_ERROR, &format!("could not save chat: {e}")),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

pub(crate) async fn chat_delete(State(st): State<Arc<AppState>>, AxPath(id): AxPath<String>) -> Response {
    if !valid_chat_id(&id) {
        return err(StatusCode::BAD_REQUEST, "invalid chat id");
    }
    let Some(dir) = chats_dir(&st) else {
        return StatusCode::NO_CONTENT.into_response();
    };
    let _ = tokio::task::spawn_blocking(move || {
        let _g = CHATS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _ = std::fs::remove_file(dir.join(format!("{id}.json")));
    })
    .await;
    StatusCode::NO_CONTENT.into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_id_validation_blocks_traversal() {
        assert!(valid_chat_id("m5x9a2-abc_123"));
        assert!(!valid_chat_id(""));
        assert!(!valid_chat_id("../etc/passwd"));
        assert!(!valid_chat_id("a/b"));
        assert!(!valid_chat_id("a.json"));
    }

    #[tokio::test]
    async fn put_rejects_a_chat_id_that_differs_from_the_url() {
        let dir = std::env::temp_dir().join(format!("ocak-chats-id-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let state = AppState::new(ServerConfig {
            models_dirs: vec![dir.clone()],
            ..Default::default()
        });
        for body in [br#"{"id":"other"}"#.as_slice(), br#"{"title":"missing id"}"#.as_slice()] {
            let resp = chat_put(State(state.clone()), AxPath("wanted".into()), Bytes::from(body.to_vec())).await;
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        }
        assert!(!dir.join(".ocak-chats").join("wanted.json").exists());
        let resp = chat_put(
            State(state),
            AxPath("wanted".into()),
            Bytes::from_static(br#"{"id":"wanted","title":"ok"}"#),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(dir.join(".ocak-chats").join("wanted.json").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn eviction_keeps_the_limit_when_the_new_chat_has_the_oldest_time() {
        let dir = std::env::temp_dir().join(format!("ocak-chats-evict-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let chats = dir.join(".ocak-chats");
        std::fs::create_dir_all(&chats).unwrap();
        // Saved before the system clock was set back: every old chat is newer than the next one.
        let future = std::time::SystemTime::now() + std::time::Duration::from_secs(3600);
        for i in 0..MAX_CHATS {
            let f = std::fs::File::create(chats.join(format!("old-{i:03}.json"))).unwrap();
            f.set_modified(future + std::time::Duration::from_secs(i as u64)).unwrap();
        }
        let state = AppState::new(ServerConfig {
            models_dirs: vec![dir.clone()],
            ..Default::default()
        });
        let resp = chat_put(State(state), AxPath("new".into()), Bytes::from_static(br#"{"id":"new"}"#)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(std::fs::read_dir(&chats).unwrap().count(), MAX_CHATS);
        assert!(chats.join("new.json").exists());
        assert!(!chats.join("old-000.json").exists());
        assert!(chats.join("old-001.json").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn eviction_drops_the_chat_with_the_oldest_updated_not_the_oldest_file() {
        const BASE_MS: u64 = 1_700_000_000_000;
        let dir = std::env::temp_dir().join(format!("ocak-chats-updated-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let chats = dir.join(".ocak-chats");
        std::fs::create_dir_all(&chats).unwrap();
        for i in 1..MAX_CHATS as u64 {
            let p = chats.join(format!("chat-{i:03}.json"));
            std::fs::write(&p, json!({ "id": format!("chat-{i:03}"), "updated": BASE_MS + i }).to_string()).unwrap();
            let t = std::time::UNIX_EPOCH + std::time::Duration::from_millis(BASE_MS + i);
            std::fs::File::options().write(true).open(&p).unwrap().set_modified(t).unwrap();
        }
        let state = AppState::new(ServerConfig {
            models_dirs: vec![dir.clone()],
            ..Default::default()
        });
        // A browser sends its old local chat again (chat 200), then a new chat is saved.
        for (id, updated) in [("stale", BASE_MS), ("new", BASE_MS + 1000)] {
            let body = json!({ "id": id, "updated": updated }).to_string();
            let resp = chat_put(State(state.clone()), AxPath(id.into()), Bytes::from(body)).await;
            assert_eq!(resp.status(), StatusCode::OK);
        }
        assert_eq!(std::fs::read_dir(&chats).unwrap().count(), MAX_CHATS);
        assert!(chats.join("new.json").exists());
        assert!(chats.join("chat-001.json").exists(), "a chat with a newer `updated` was dropped");
        assert!(!chats.join("stale.json").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn put_saves_a_chat_with_an_unusable_updated() {
        let dir = std::env::temp_dir().join(format!("ocak-chats-bad-updated-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let state = AppState::new(ServerConfig {
            models_dirs: vec![dir.clone()],
            ..Default::default()
        });
        for updated in [
            json!(null),
            json!("soon"),
            json!(-1),
            json!(1.5),
            json!(0),
            json!(4_102_444_800_000u64),
            json!(u64::MAX),
        ] {
            let body = json!({ "id": "odd", "updated": updated }).to_string();
            let resp = chat_put(State(state.clone()), AxPath("odd".into()), Bytes::from(body.clone())).await;
            assert_eq!(resp.status(), StatusCode::OK, "{body}");
            assert_eq!(std::fs::read(dir.join(".ocak-chats").join("odd.json")).unwrap(), body.as_bytes());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
