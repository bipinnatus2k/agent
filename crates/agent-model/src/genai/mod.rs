//! The `genai` adapter: the first real provider implementation of [`crate::Model`].
//!
//! [`GenaiModel`] wraps a `genai::Client` and a model name. The API key is never stored: a
//! custom auth resolver reads it from the configured environment variable at call time. When a
//! base URL is configured, a service-target resolver routes the model to that endpoint.
//!
//! Conversions live in [`convert`] and stream assembly in [`stream`]; neither performs I/O, so
//! both are unit-tested without a network. `genai` types appear only here and in those
//! conversions, never in the [`crate::Model`] interface.

mod convert;
mod stream;

pub use convert::{from_genai_response, to_genai_options, to_genai_request, to_genai_tools};
pub use stream::StreamAccumulator;

use async_trait::async_trait;
use futures_util::StreamExt;
use genai::chat::ChatOptions;
use genai::resolver::{AuthData, AuthResolver, Endpoint, ServiceTargetResolver};
use genai::{Client, ModelIden, ServiceTarget};

use crate::error::ModelError;
use crate::model::Model;
use crate::progress::ProgressSink;
use crate::reply::ModelReply;
use crate::request::ModelRequest;

/// Configuration for one [`GenaiModel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenaiConfig {
    model_name: String,
    api_key_env: String,
    base_url: Option<String>,
}

impl GenaiConfig {
    /// Creates a configuration from a model name and the environment variable holding its key.
    pub fn new(model_name: impl Into<String>, api_key_env: impl Into<String>) -> Self {
        Self {
            model_name: model_name.into(),
            api_key_env: api_key_env.into(),
            base_url: None,
        }
    }

    /// Routes this model to `base_url` instead of the provider's default endpoint.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// Returns the provider model name.
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// Returns the environment variable consulted for the API key.
    pub fn api_key_env(&self) -> &str {
        &self.api_key_env
    }

    /// Returns the configured base URL, if any.
    pub fn base_url(&self) -> Option<&str> {
        self.base_url.as_deref()
    }
}

/// A [`Model`] backed by `genai` and one provider model name.
///
/// `genai` infers the provider adapter from the model name and falls back to its local Ollama
/// adapter for names it does not recognize, so a custom `base_url` normally needs a name the
/// adapter recognizes (or an explicit `namespace::model` prefix).
#[derive(Debug, Clone)]
pub struct GenaiModel {
    client: Client,
    model_name: String,
}

impl GenaiModel {
    /// Builds a client for `config`.
    ///
    /// Fails without any network access when the configured API-key variable is unset or empty,
    /// naming the variable in the error. The key itself is only read again by the auth resolver
    /// at call time, so it is never stored on this value.
    pub fn new(config: GenaiConfig) -> Result<Self, ModelError> {
        if config.model_name.trim().is_empty() {
            return Err(ModelError::InvalidConfig {
                message: "the model name cannot be empty".to_owned(),
            });
        }
        if config.api_key_env.trim().is_empty() {
            return Err(ModelError::InvalidConfig {
                message: "api_key_env must name an environment variable".to_owned(),
            });
        }
        // Validate that the variable is usable now, then discard the value.
        read_env_api_key(&config.api_key_env)?;

        let api_key_env = config.api_key_env.clone();
        let auth_resolver = AuthResolver::from_resolver_fn(
            move |_model: ModelIden| -> Result<Option<AuthData>, genai::resolver::Error> {
                match read_env_api_key(&api_key_env) {
                    Ok(api_key) => Ok(Some(AuthData::from_single(api_key.trim()))),
                    Err(error) => Err(genai::resolver::Error::Custom(error.to_string())),
                }
            },
        );
        let mut builder = Client::builder().with_auth_resolver(auth_resolver);
        if let Some(base_url) = config.base_url.clone() {
            let target_resolver =
                ServiceTargetResolver::from_resolver_fn(move |mut target: ServiceTarget| {
                    target.endpoint = Endpoint::from_owned(base_url.as_str());
                    Ok(target)
                });
            builder = builder.with_service_target_resolver(target_resolver);
        }
        let client = builder.build().map_err(provider_error)?;
        Ok(Self {
            client,
            model_name: config.model_name,
        })
    }

    /// Returns the provider model name this adapter calls.
    pub fn model_name(&self) -> &str {
        &self.model_name
    }
}

#[async_trait]
impl Model for GenaiModel {
    /// Streams one reply and returns it complete.
    ///
    /// Text and reasoning deltas are forwarded to `progress` as they arrive; the returned reply
    /// is the only durable result.
    async fn complete(
        &self,
        request: ModelRequest,
        progress: ProgressSink,
    ) -> Result<ModelReply, ModelError> {
        let chat_request = to_genai_request(&request);
        let options = stream_options(&request);
        let response = self
            .client
            .exec_chat_stream(self.model_name.as_str(), chat_request, Some(&options))
            .await
            .map_err(provider_error)?;
        let mut stream = response.stream;
        let mut accumulator = StreamAccumulator::new();
        while let Some(event) = stream.next().await {
            let event = event.map_err(provider_error)?;
            accumulator.push(event, &progress);
        }
        Ok(accumulator.finish())
    }
}

/// Chat options for a streaming call: seam limits plus the capture flags the adapter needs.
fn stream_options(request: &ModelRequest) -> ChatOptions {
    to_genai_options(request.limits())
        .with_capture_usage(true)
        .with_capture_content(true)
        .with_capture_reasoning_content(true)
        .with_capture_tool_calls(true)
}

/// Reads the API key named by `env_name` and rejects an unset, empty, or unreadable value.
fn read_env_api_key(env_name: &str) -> Result<String, ModelError> {
    let value = std::env::var(env_name).map_err(|error| match error {
        std::env::VarError::NotPresent => ModelError::MissingApiKey {
            name: env_name.to_owned(),
        },
        std::env::VarError::NotUnicode(_) => ModelError::InvalidApiKey {
            name: env_name.to_owned(),
            reason: "the value is not valid unicode".to_owned(),
        },
    })?;
    check_api_key(env_name, &value)?;
    Ok(value)
}

/// Checks that an API-key value for `env_name` is present and not blank.
///
/// Exposed so callers and tests can validate a candidate value without touching the
/// process environment.
pub fn check_api_key(env_name: &str, value: &str) -> Result<(), ModelError> {
    if value.trim().is_empty() {
        return Err(ModelError::EmptyApiKey {
            name: env_name.to_owned(),
        });
    }
    Ok(())
}

/// Wraps a `genai` error without exposing the crate's error type to callers.
fn provider_error(error: genai::Error) -> ModelError {
    ModelError::Provider {
        message: error.to_string(),
    }
}
