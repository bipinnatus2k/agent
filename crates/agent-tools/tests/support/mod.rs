//! Shared test support: a [`ToolContext`] that records Hand work and returns scripted outcomes.
//!
//! Nothing here touches the real file system or starts a process: a test says what the Hand
//! returns and later inspects the [`HandWork`] the tool asked for.

#![allow(dead_code)]

use std::sync::Mutex;

use agent_core::{ImageRef, OutputRef, ToolCallId};
use agent_plugin::{HandOutput, HandWork, ImageBytes, ToolCallRequest, ToolContext, ToolError};
use async_trait::async_trait;

/// A [`ToolContext`] that records every [`HandWork`] and answers from a script.
pub struct RecordingContext {
    work: Mutex<Vec<HandWork>>,
    stored: Mutex<Vec<ImageBytes>>,
    outputs: Mutex<Vec<HandOutput>>,
}

impl RecordingContext {
    /// Creates a context that returns `outputs` in order and then succeeds with an empty string.
    pub fn with_outputs(outputs: Vec<HandOutput>) -> Self {
        Self {
            work: Mutex::new(Vec::new()),
            stored: Mutex::new(Vec::new()),
            outputs: Mutex::new(outputs),
        }
    }

    /// Creates a context with exactly one scripted outcome.
    pub fn with_output(output: HandOutput) -> Self {
        Self::with_outputs(vec![output])
    }

    /// Creates a context whose Hand always succeeds with an empty string.
    pub fn empty() -> Self {
        Self::with_outputs(Vec::new())
    }

    /// Returns the work the tools asked the Hand to run, in order.
    pub fn work(&self) -> Vec<HandWork> {
        self.work.lock().expect("the work lock").clone()
    }

    /// Returns the image bytes the tools stored, in order.
    pub fn stored(&self) -> Vec<ImageBytes> {
        self.stored.lock().expect("the stored-image lock").clone()
    }
}

#[async_trait]
impl ToolContext for RecordingContext {
    async fn run_in_hand(&self, work: HandWork) -> Result<HandOutput, ToolError> {
        self.work.lock().expect("the work lock").push(work);
        let mut outputs = self.outputs.lock().expect("the output lock");
        if outputs.is_empty() {
            Ok(HandOutput::success(""))
        } else {
            Ok(outputs.remove(0))
        }
    }

    async fn store_image(&self, image: ImageBytes) -> Result<ImageRef, ToolError> {
        let mime_type = image.mime_type().to_owned();
        let original_bytes = image.original_bytes();
        let index = {
            let mut stored = self.stored.lock().expect("the stored-image lock");
            stored.push(image);
            stored.len() - 1
        };
        let reference = OutputRef::new(format!("archive:{index}"))
            .map_err(|error| ToolError::image(error.to_string()))?;
        ImageRef::new(reference, mime_type, original_bytes)
            .map_err(|error| ToolError::image(error.to_string()))
    }
}

/// Builds a request for `tool` with `arguments`, using a deterministic call id.
pub fn call(tool: &str, arguments: &str) -> ToolCallRequest {
    ToolCallRequest::new(
        ToolCallId::new("call-1").expect("a valid test call id"),
        tool,
        arguments,
    )
}

/// Image bytes with a valid `image/png` media type.
pub fn png_bytes(size: usize) -> ImageBytes {
    ImageBytes::new("image/png", vec![0x89; size]).expect("valid test image bytes")
}

/// Asserts that the result is an invalid-arguments error naming `tool`.
#[track_caller]
pub fn assert_invalid_arguments<T: std::fmt::Debug>(result: Result<T, ToolError>, tool: &str) {
    match result {
        Err(ToolError::InvalidArguments { tool: named, .. }) => assert_eq!(named, tool),
        Err(other) => panic!("expected invalid arguments for `{tool}`, got {other:?}"),
        Ok(value) => panic!("expected invalid arguments for `{tool}`, got {value:?}"),
    }
}
