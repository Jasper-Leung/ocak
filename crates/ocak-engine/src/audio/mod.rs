//! Audio input: decoding files (`decode`, `resample`), spectrograms (`mel`), the encoders, and the speech-to-text engines
//! behind `asr::AsrEngine`. Audio output: `tts`. Gemma 4 (`gemma`) takes audio in chat messages.
pub mod asr;
pub mod cohere;
pub(crate) mod conformer;
pub(crate) mod conv;
pub mod decode;
mod encoder;
pub mod gemma;
#[cfg(feature = "vulkan")]
pub mod gemma_vk;
pub mod kokoro;
pub(crate) mod mel;
pub mod minicpmo;
pub mod parakeet;
pub mod qwen3;
mod resample;
pub mod tts;
pub mod whisper;
