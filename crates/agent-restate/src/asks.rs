//! The global `Asks` Virtual Object: the single list of open Attentions.
//!
//! The CLI reads this list with its `asks` verb and answers an Attention by calling the owning
//! Conversation's `submit` with [`SubmitInput::Answer`](crate::SubmitInput::Answer). The list is
//! keyed by the object key `"global"`; Conversations raise and resolve entries through durable
//! sends to that key.

use restate_sdk::prelude::*;

use crate::protocol::{AskRecord, AskResolution};

/// Object state key holding the open Attention records.
const ASKS_KEY: &str = "asks";

/// The single `Asks` object; the CLI uses it with the key `"global"`.
pub struct Asks;

impl Asks {
    /// Creates the `Asks` service value bound into an endpoint.
    pub fn new() -> Self {
        Self
    }
}

impl Default for Asks {
    fn default() -> Self {
        Self::new()
    }
}

#[object]
impl Asks {
    /// Adds an open Attention to the list; adding the same conversation and Attention twice is a
    /// no-op.
    #[handler]
    async fn raise(&self, ctx: ObjectContext<'_>, record: Json<AskRecord>) -> HandlerResult<()> {
        let record = record.into_inner();
        let mut asks = load_asks(&ctx).await?;
        let already_present = asks.iter().any(|existing| {
            existing.conversation == record.conversation
                && existing.attention_id == record.attention_id
        });
        if !already_present {
            asks.push(record);
            ctx.set(ASKS_KEY, Json(asks));
        }
        Ok(())
    }

    /// Removes the Attention for a conversation; removing an absent Attention is a no-op.
    #[handler]
    async fn resolve(
        &self,
        ctx: ObjectContext<'_>,
        resolution: Json<AskResolution>,
    ) -> HandlerResult<()> {
        let resolution = resolution.into_inner();
        let mut asks = load_asks(&ctx).await?;
        let before = asks.len();
        asks.retain(|existing| {
            !(existing.conversation == resolution.conversation
                && existing.attention_id == resolution.attention_id)
        });
        if asks.len() != before {
            if asks.is_empty() {
                ctx.clear(ASKS_KEY);
            } else {
                ctx.set(ASKS_KEY, Json(asks));
            }
        }
        Ok(())
    }

    /// Lists the open Attentions; an object that was never written returns an empty list.
    #[handler]
    async fn list(&self, ctx: SharedObjectContext<'_>) -> HandlerResult<Json<Vec<AskRecord>>> {
        Ok(Json(load_asks_shared(&ctx).await?))
    }
}

/// Loads the open Attention list from exclusive state.
async fn load_asks(ctx: &ObjectContext<'_>) -> Result<Vec<AskRecord>, TerminalError> {
    Ok(ctx
        .get::<Json<Vec<AskRecord>>>(ASKS_KEY)
        .await?
        .map(Json::into_inner)
        .unwrap_or_default())
}

/// Loads the open Attention list from shared state.
async fn load_asks_shared(ctx: &SharedObjectContext<'_>) -> Result<Vec<AskRecord>, TerminalError> {
    Ok(ctx
        .get::<Json<Vec<AskRecord>>>(ASKS_KEY)
        .await?
        .map(Json::into_inner)
        .unwrap_or_default())
}
