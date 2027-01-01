//! HTTP handlers, grouped by API surface.

mod admin;
mod anthropic;
mod attachments;
mod audio;
mod chats;
mod completions;
mod decision;
mod hf;
mod openai;
mod realtime;
mod rerank;
mod responses;
mod speech;

pub(crate) use admin::*;
pub(crate) use anthropic::*;
pub(crate) use attachments::*;
pub(crate) use audio::*;
pub(crate) use chats::*;
pub(crate) use completions::*;
pub(crate) use decision::*;
pub(crate) use hf::*;
pub(crate) use openai::*;
pub(crate) use realtime::*;
pub(crate) use rerank::*;
pub(crate) use responses::*;
pub(crate) use speech::*;
