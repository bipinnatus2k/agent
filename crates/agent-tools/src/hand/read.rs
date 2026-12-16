//! The `read` tool.

use agent_plugin::{
    HandWork, Tool, ToolCallRequest, ToolCallResponse, ToolContext, ToolError, ToolKind,
};
use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::arguments::ArgumentError;
use crate::image::image_mime_type;
use crate::schema::parameters_schema;

/// The `read` tool: returns a file from the Hand, as text or as an image.
///
/// A path with an image extension (see the crate docs) is read with
/// [`HandWork::ReadImage`](agent_plugin::HandWork::ReadImage) and returned as an image reference,
/// so a vision-capable model can see it. Any other path is read as text.
///
/// A line range is applied by this tool after the Hand returns the whole file, because
/// [`HandWork::ReadFile`](agent_plugin::HandWork::ReadFile) has no range field. Lines are 1-based
/// and inclusive, and the text response holds exactly the selected lines joined by `\n`, ending
/// with a single `\n`; a ranged read therefore normalises `\r\n` line endings. An `end_line` past
/// the end of the file is clamped to the last line. A `start_line` past the end is a failed result
/// (the file was read, so this is information for the model rather than an error) that says how
/// many lines the file has. A line range on an image is an invalid call.
///
/// When the Hand reports a failure, its text is returned unchanged with `failed` set.
#[derive(Debug, Clone, Copy, Default)]
pub struct ReadTool;

/// The arguments `read` accepts.
#[derive(Debug, Deserialize, JsonSchema)]
struct ReadArguments {
    /// Path to read, interpreted by the Hand.
    path: String,
    /// First line to return, 1-based and inclusive; `None` starts at line 1.
    start_line: Option<u32>,
    /// Last line to return, 1-based and inclusive; `None` reads to the end of the file.
    end_line: Option<u32>,
}

impl ReadTool {
    /// Validates the arguments and returns the requested line range, when there is one.
    fn line_range(
        &self,
        start_line: Option<u32>,
        end_line: Option<u32>,
    ) -> Result<Option<(u32, Option<u32>)>, ToolError> {
        if let Some(start) = start_line
            && start == 0
        {
            return Err(ArgumentError::invalid(
                "`start_line` is 1-based, so it must be at least 1",
            )
            .for_tool(self.name()));
        }
        if let Some(end) = end_line
            && end == 0
        {
            return Err(
                ArgumentError::invalid("`end_line` is 1-based, so it must be at least 1")
                    .for_tool(self.name()),
            );
        }
        match (start_line, end_line) {
            (None, Some(_)) => Err(ArgumentError::invalid(
                "`end_line` needs `start_line`; a range must start at a known line",
            )
            .for_tool(self.name())),
            (Some(start), Some(end)) if end < start => Err(ArgumentError::invalid(format!(
                "`end_line` ({end}) is before `start_line` ({start})"
            ))
            .for_tool(self.name())),
            (Some(start), end) => Ok(Some((start, end))),
            (None, None) => Ok(None),
        }
    }
}

#[async_trait]
impl Tool for ReadTool {
    fn name(&self) -> &str {
        "read"
    }

    fn description(&self) -> &str {
        "Returns a file's text from the Hand, optionally only the given 1-based, inclusive line \
         range. A path ending in png, jpg, jpeg, gif, webp or bmp is returned as an image instead, \
         so you can see it."
    }

    fn parameters_schema(&self) -> serde_json::Value {
        parameters_schema::<ReadArguments>()
    }

    fn kind(&self) -> ToolKind {
        ToolKind::Hand
    }

    async fn execute(
        &self,
        call: ToolCallRequest,
        ctx: &dyn ToolContext,
    ) -> Result<ToolCallResponse, ToolError> {
        let arguments: ReadArguments = call.parse_arguments()?;
        let range = self.line_range(arguments.start_line, arguments.end_line)?;
        let path = arguments.path;

        if image_mime_type(&path).is_some() {
            if range.is_some() {
                return Err(ArgumentError::invalid(
                    "a line range cannot be applied to an image; `read` returns the whole image",
                )
                .for_tool(self.name()));
            }
            let mut response = ctx
                .run_in_hand_with_images(HandWork::ReadImage { path: path.clone() })
                .await?;
            describe_image(&mut response, &path);
            return Ok(response);
        }

        let response = ctx
            .run_in_hand_with_images(HandWork::ReadFile { path: path.clone() })
            .await?;
        Ok(match range {
            Some((start_line, end_line)) => select_lines(response, &path, start_line, end_line),
            None => response,
        })
    }
}

/// Replaces the Hand's text with a description of the image it returned.
///
/// The description names the path and the image's media type, because that is what the model
/// needs to know about the result. A failed outcome, or one without image bytes, keeps the Hand's
/// text unchanged.
fn describe_image(response: &mut ToolCallResponse, path: &str) {
    if response.failed {
        return;
    }
    let Some(image) = response.images.first() else {
        return;
    };
    let mime_type = image.mime_type().to_owned();
    let original_bytes = image.original_bytes();
    response.output = format!("`{path}` is an image of type {mime_type} ({original_bytes} bytes)");
}

/// Keeps exactly the requested 1-based, inclusive line range of a successful text read.
///
/// A start past the end becomes a failed result that names the file's line count; an end past the
/// end is clamped. The returned text is the selected lines joined by `\n` and terminated by one
/// `\n`, so line endings in a ranged read are normalised.
fn select_lines(
    mut response: ToolCallResponse,
    path: &str,
    start_line: u32,
    end_line: Option<u32>,
) -> ToolCallResponse {
    if response.failed {
        return response;
    }
    let lines: Vec<&str> = response.output.lines().collect();
    let total = lines.len();
    let start = start_line as usize - 1;
    if start >= total {
        return ToolCallResponse::failure(format!(
            "`{path}` has {total} {}, so `start_line` {start_line} is past the end",
            if total == 1 { "line" } else { "lines" }
        ));
    }
    let requested_end = end_line.map_or(total, |end| end as usize);
    let end = requested_end.min(total);
    let selected = lines[start..end].join("\n");
    response.output = if selected.is_empty() {
        String::new()
    } else {
        format!("{selected}\n")
    };
    response
}
