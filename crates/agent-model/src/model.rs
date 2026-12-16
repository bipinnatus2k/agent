//! The model trait: one complete reply per Step.

use std::sync::Arc;

use async_trait::async_trait;

use crate::error::ModelError;
use crate::progress::ProgressSink;
use crate::reply::ModelReply;
use crate::request::ModelRequest;

/// A model that produces one complete reply for a [`ModelRequest`].
///
/// Implementations are the only place that talks to a provider. Token-level deltas, if the
/// provider streams them, are reported through the [`ProgressSink`]; they are best-effort and
/// the complete reply is the only durable result.
#[async_trait]
pub trait Model: Send + Sync {
    /// Produces one complete reply. Token-level deltas, if any, are reported through `progress`.
    async fn complete(
        &self,
        request: ModelRequest,
        progress: ProgressSink,
    ) -> Result<ModelReply, ModelError>;
}

/// A shared model can be used wherever a model is expected.
#[async_trait]
impl<T> Model for Arc<T>
where
    T: Model + ?Sized,
{
    async fn complete(
        &self,
        request: ModelRequest,
        progress: ProgressSink,
    ) -> Result<ModelReply, ModelError> {
        (**self).complete(request, progress).await
    }
}
