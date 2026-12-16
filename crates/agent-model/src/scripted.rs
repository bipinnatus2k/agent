//! A scripted [`Model`] test double that other crates can use in their tests.

use std::collections::VecDeque;
use std::sync::{Mutex, PoisonError};

use async_trait::async_trait;

use crate::error::ModelError;
use crate::model::Model;
use crate::progress::ProgressSink;
use crate::reply::ModelReply;
use crate::request::ModelRequest;

/// A model that returns prepared replies in order and records every request it receives.
///
/// Each `complete` call takes the next queued item: a queued `Err` is returned to the caller.
/// Asking for more replies than were queued is [`ModelError::ScriptedModelExhausted`].
#[derive(Debug)]
pub struct ScriptedModel {
    replies: Mutex<VecDeque<Result<ModelReply, ModelError>>>,
    requests: Mutex<Vec<ModelRequest>>,
}

impl ScriptedModel {
    /// Creates a scripted model from the replies it should hand out, in order.
    pub fn new(replies: Vec<Result<ModelReply, ModelError>>) -> Self {
        Self {
            replies: Mutex::new(replies.into()),
            requests: Mutex::new(Vec::new()),
        }
    }

    /// Returns the requests received so far, in call order.
    pub fn requests(&self) -> Vec<ModelRequest> {
        self.requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Returns how many replies are still queued.
    pub fn remaining(&self) -> usize {
        self.replies
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }
}

#[async_trait]
impl Model for ScriptedModel {
    async fn complete(
        &self,
        request: ModelRequest,
        _progress: ProgressSink,
    ) -> Result<ModelReply, ModelError> {
        self.requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(request);
        let next = self
            .replies
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front();
        match next {
            Some(reply) => reply,
            None => Err(ModelError::ScriptedModelExhausted),
        }
    }
}
