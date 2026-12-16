//! The Tool seam: what the model can call and how a Hand tool delegates its work.
//!
//! A [`Tool`] knows its name, the description and JSON Schema the model is shown, and whether it
//! acts on the outside world ([`ToolKind::Hand`]) or only on the Conversation's own state
//! ([`ToolKind::Brain`]). A Hand tool does not do the outside-world work in the Brain's process:
//! it describes the work as a [`HandWork`] value and asks the [`ToolContext`] to run it. When the
//! work produces an image, the Tool stores the bytes through the context and the response keeps
//! only the [`ImageRef`].

use async_trait::async_trait;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use thiserror::Error;

use agent_core::{ImageRef, ImageRefError, ToolCallId};

use crate::ToolError;

/// Whether a Tool acts on the outside world or only on the Conversation's own state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolKind {
    /// The Tool's effects happen in the Conversation's Hand: shell commands, file reads and
    /// writes. Its failure is a result for the model, not the end of the Run.
    Hand,
    /// The Tool only touches the Conversation's state, for example spawning a Child or asking a
    /// human. It never goes through a Hand.
    Brain,
}

/// A model-requested tool call.
///
/// `arguments` is the raw JSON string exactly as the model produced it. Parsing it is the Tool's
/// job, usually through [`ToolCallRequest::parse_arguments`], so that a malformed call can be
/// reported as a tool-level error instead of silently losing information.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallRequest {
    /// The identifier the runtime assigned to this call.
    pub call_id: ToolCallId,
    /// The name of the Tool being called.
    pub tool_name: String,
    /// The arguments JSON exactly as the model produced it.
    pub arguments: String,
}

impl ToolCallRequest {
    /// Creates a tool call from already validated parts.
    pub fn new(
        call_id: ToolCallId,
        tool_name: impl Into<String>,
        arguments: impl Into<String>,
    ) -> Self {
        Self {
            call_id,
            tool_name: tool_name.into(),
            arguments: arguments.into(),
        }
    }

    /// Parses the raw arguments into a typed value.
    ///
    /// # Errors
    ///
    /// Returns [`ToolError::InvalidArguments`] naming this call's tool when the string is not
    /// JSON or does not match `T`.
    pub fn parse_arguments<T: DeserializeOwned>(&self) -> Result<T, ToolError> {
        serde_json::from_str(&self.arguments).map_err(|error| {
            ToolError::invalid_arguments(self.tool_name.as_str(), error.to_string())
        })
    }
}

/// The result of a tool call, ready to be stored as a ToolResult Entry.
///
/// It carries exactly what [`agent_core::EntryKind::ToolResult`] needs in addition to the call id
/// and the tool name: the output text the model sees, whether the call failed, and the images the
/// result returned. Images are carried as [`ImageRef`] references, never as bytes: the bytes go
/// to the archive through [`ToolContext::store_image`], so the Transcript stays small.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallResponse {
    /// The output text shown to the model.
    pub output: String,
    /// Whether the tool call failed. A failure is shown to the model and does not end the Run.
    pub failed: bool,
    /// References to the images stored in the archive, in the order the tool produced them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImageRef>,
}

impl ToolCallResponse {
    /// Creates a response with an explicit failure flag and no images.
    pub fn new(output: impl Into<String>, failed: bool) -> Self {
        Self {
            output: output.into(),
            failed,
            images: Vec::new(),
        }
    }

    /// Creates a successful response with no images.
    pub fn success(output: impl Into<String>) -> Self {
        Self::new(output, false)
    }

    /// Creates a failed response with no images.
    pub fn failure(output: impl Into<String>) -> Self {
        Self::new(output, true)
    }

    /// Returns this response with the given image references, replacing any already attached.
    ///
    /// The references must name bytes already stored through [`ToolContext::store_image`];
    /// [`ToolContext::run_in_hand_with_images`] does both steps for a Hand result.
    pub fn with_images(mut self, images: Vec<ImageRef>) -> Self {
        self.images = images;
        self
    }
}

impl From<HandOutput> for ToolCallResponse {
    /// Keeps only the text and the failure flag.
    ///
    /// A Hand image cannot become an [`ImageRef`] without the archive, so this conversion drops
    /// it. A Tool that may receive an image must call [`ToolContext::store_image`] and attach the
    /// reference itself, or use [`ToolContext::run_in_hand_with_images`].
    fn from(output: HandOutput) -> Self {
        Self {
            output: output.text,
            failed: output.failed,
            images: Vec::new(),
        }
    }
}

/// Work a Hand tool asks its Hand to perform.
///
/// This is plain, serializable data. The runtime maps it onto the execution environment behind
/// the Conversation's Hand (for example `agent-hand`); this crate does not depend on that crate
/// and does not know how the work is run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HandWork {
    /// Run a command line through the Hand's shell.
    Exec {
        /// The command line to run.
        command: String,
        /// Working directory, or `None` for the Hand's root.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cwd: Option<String>,
        /// Give up and kill the process after this many seconds, when set.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        timeout_seconds: Option<u64>,
    },
    /// Read a text file from the Hand's file system.
    ReadFile {
        /// Path to read, interpreted by the Hand.
        path: String,
    },
    /// Read an image file from the Hand's file system.
    ///
    /// The Hand returns the bytes and their mime type in [`HandOutput::image`] and a short
    /// description in [`HandOutput::text`]. A text file that should be shown as text is read
    /// with [`HandWork::ReadFile`] instead.
    ReadImage {
        /// Path to read, interpreted by the Hand.
        path: String,
    },
    /// Write a whole text file in the Hand's file system.
    WriteFile {
        /// Path to write, interpreted by the Hand.
        path: String,
        /// The complete new contents.
        content: String,
    },
    /// Replace an exact string in a file in the Hand's file system.
    EditFile {
        /// Path to edit, interpreted by the Hand.
        path: String,
        /// The exact text to find.
        old: String,
        /// The text to put in its place.
        new: String,
    },
}

/// Image bytes a Hand read, together with their media type.
///
/// This is the payload a [`HandOutput`] carries back from [`HandWork::ReadImage`]. The bytes are
/// never part of the Transcript: a Tool hands them to the runtime through
/// [`ToolContext::store_image`], which returns the [`ImageRef`] the Transcript keeps.
///
/// [`ImageBytes::new`] validates the mime type, but derived deserialization deliberately does
/// not, so bytes that arrive over a serialized Hand channel are still checked when the archive
/// builds the [`ImageRef`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageBytes {
    mime_type: String,
    data: Vec<u8>,
}

impl ImageBytes {
    /// Creates image bytes with their media type.
    ///
    /// `mime_type` must be non-empty and shaped like `type/subtype`, for example `image/png`.
    ///
    /// # Errors
    ///
    /// Returns [`ImageBytesError::EmptyMimeType`] for an empty mime type, and
    /// [`ImageBytesError::InvalidMimeType`] when it does not look like `type/subtype`.
    pub fn new(mime_type: impl Into<String>, data: Vec<u8>) -> Result<Self, ImageBytesError> {
        let mime_type = mime_type.into();
        validate_mime_type(&mime_type)?;
        Ok(Self { mime_type, data })
    }

    /// Returns the image's media type, for example `image/png`.
    pub fn mime_type(&self) -> &str {
        &self.mime_type
    }

    /// Returns the raw image bytes without copying them.
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Returns the image size in bytes without copying the data.
    pub fn original_bytes(&self) -> usize {
        self.data.len()
    }
}

/// An error raised when image bytes carry a malformed mime type.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ImageBytesError {
    /// The mime type is empty.
    #[error("an image mime type cannot be empty")]
    EmptyMimeType,
    /// The mime type is not shaped like `type/subtype`.
    #[error("`{0}` is not a valid mime type; expected `type/subtype`")]
    InvalidMimeType(String),
}

impl From<ImageBytesError> for ToolError {
    fn from(error: ImageBytesError) -> Self {
        Self::image(error.to_string())
    }
}

impl From<ImageRefError> for ToolError {
    fn from(error: ImageRefError) -> Self {
        Self::image(error.to_string())
    }
}

/// Checks a mime type the same way [`agent_core::ImageRef::new`] does, because that validator is
/// not exposed on its own.
fn validate_mime_type(mime_type: &str) -> Result<(), ImageBytesError> {
    if mime_type.is_empty() {
        return Err(ImageBytesError::EmptyMimeType);
    }
    let mut segments = mime_type.split('/');
    let well_formed = match (segments.next(), segments.next(), segments.next()) {
        (Some(main), Some(subtype), None) => {
            !main.is_empty()
                && !subtype.is_empty()
                && main.chars().all(is_mime_token_char)
                && subtype.chars().all(is_mime_token_char)
        }
        _ => false,
    };
    if well_formed {
        Ok(())
    } else {
        Err(ImageBytesError::InvalidMimeType(mime_type.to_owned()))
    }
}

/// Accepts the RFC 6838 restricted-name characters used by registered media types.
fn is_mime_token_char(value: char) -> bool {
    value.is_ascii_alphanumeric()
        || matches!(value, '!' | '#' | '$' | '&' | '^' | '_' | '.' | '+' | '-')
}

/// The outcome of running one [`HandWork`] in a Hand.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandOutput {
    /// The text the model sees, including any error text when the work failed.
    pub text: String,
    /// Whether the work failed.
    pub failed: bool,
    /// The image a [`HandWork::ReadImage`] read, when the work produced one.
    ///
    /// The bytes are not part of the Transcript. A Tool that receives them stores them through
    /// [`ToolContext::store_image`] and returns the resulting [`ImageRef`] in
    /// [`ToolCallResponse::images`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<ImageBytes>,
}

impl HandOutput {
    /// Creates a Hand outcome with an explicit failure flag and no image.
    pub fn new(text: impl Into<String>, failed: bool) -> Self {
        Self {
            text: text.into(),
            failed,
            image: None,
        }
    }

    /// Creates a successful Hand outcome with no image.
    pub fn success(text: impl Into<String>) -> Self {
        Self::new(text, false)
    }

    /// Creates a failed Hand outcome with no image.
    pub fn failure(text: impl Into<String>) -> Self {
        Self::new(text, true)
    }

    /// Returns this outcome with the image a [`HandWork::ReadImage`] read attached.
    pub fn with_image(mut self, image: ImageBytes) -> Self {
        self.image = Some(image);
        self
    }
}

/// The context the runtime supplies while a Tool executes.
///
/// It lets a Hand tool delegate its work and hands image bytes to the archive. The runtime owns
/// the Hand and the archive; the Tool describes the work and never performs the outside-world
/// effects itself.
#[async_trait]
pub trait ToolContext: Send + Sync {
    /// Runs work in the Conversation's Hand.
    ///
    /// # Errors
    ///
    /// Returns a [`ToolError`] when the Hand cannot run the work at all. A work request that
    /// runs but fails returns `Ok` with [`HandOutput::failed`] set, because that is a result for
    /// the model rather than an error for the runtime.
    async fn run_in_hand(&self, work: HandWork) -> Result<HandOutput, ToolError>;

    /// Stores image bytes in the archive and returns the reference the Transcript will hold.
    ///
    /// The Transcript never stores image bytes. A Tool that receives an image from the Hand
    /// calls this and puts the returned [`ImageRef`] in [`ToolCallResponse::images`].
    ///
    /// # Errors
    ///
    /// Returns a [`ToolError`] when the bytes cannot be stored, for example because the archive
    /// is unavailable or the image is too large.
    async fn store_image(&self, image: ImageBytes) -> Result<ImageRef, ToolError>;

    /// Runs `work` in the Hand and, if it returns an image, stores it and attaches the reference.
    ///
    /// This is [`ToolContext::run_in_hand`] followed, when [`HandOutput::image`] is present, by
    /// [`ToolContext::store_image`]. The returned [`ToolCallResponse`] carries the text, the
    /// failure flag and any image by reference. Implementors of [`ToolContext`] get this method
    /// from the default body and only provide the two methods above.
    ///
    /// # Errors
    ///
    /// Returns the error from either step.
    async fn run_in_hand_with_images(&self, work: HandWork) -> Result<ToolCallResponse, ToolError> {
        let output = self.run_in_hand(work).await?;
        let mut response = ToolCallResponse::new(output.text, output.failed);
        if let Some(image) = output.image {
            let reference = self.store_image(image).await?;
            response = response.with_images(vec![reference]);
        }
        Ok(response)
    }
}

/// A Tool the model can call.
///
/// The trait is object-safe so plugins can hand out `Arc<dyn Tool>`. Implementations are
/// `Send + Sync` and may be called concurrently.
#[async_trait]
pub trait Tool: Send + Sync {
    /// The name the model calls.
    fn name(&self) -> &str;

    /// The description the model is shown.
    fn description(&self) -> &str;

    /// The JSON Schema for the arguments the model must produce.
    ///
    /// The runtime re-validates arguments against this schema, including arguments a
    /// [`before_tool`](crate::Hook::before_tool) hook rewrote.
    fn parameters_schema(&self) -> serde_json::Value;

    /// Whether this Tool acts through a Hand or only on the Conversation's state.
    fn kind(&self) -> ToolKind;

    /// Executes one call.
    ///
    /// A [`ToolKind::Hand`] tool must describe its work as [`HandWork`] and run it through
    /// [`ToolContext::run_in_hand`] or [`ToolContext::run_in_hand_with_images`]; it must not
    /// perform the work in the Brain's process. A [`ToolKind::Brain`] tool only touches the
    /// Conversation's state.
    ///
    /// # Errors
    ///
    /// Returns a [`ToolError`] when the call cannot be turned into a
    /// [`ToolCallResponse`] at all.
    async fn execute(
        &self,
        call: ToolCallRequest,
        ctx: &dyn ToolContext,
    ) -> Result<ToolCallResponse, ToolError>;
}
