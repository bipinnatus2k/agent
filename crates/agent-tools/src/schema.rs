//! JSON Schema generation for tool arguments.

use schemars::JsonSchema;

/// Builds the JSON Schema the model is shown for a tool's arguments.
///
/// Each tool derives [`schemars::JsonSchema`] on the same arguments type it deserializes, so the
/// schema the model sees and the shape the tool accepts cannot drift apart.
pub(crate) fn parameters_schema<T: JsonSchema>() -> serde_json::Value {
    schemars::SchemaGenerator::default()
        .into_root_schema_for::<T>()
        .to_value()
}
