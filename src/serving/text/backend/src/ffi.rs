//! The Rust side of `gufo/text_model.h`.

use crate::calls::{Caller, Completion, Model, OwnSampling, Sampling};
use crate::error::Stop;
use crate::model::{
    GufoTextBackendOptions, GufoTextModelBytes, GufoTextModelCaller, GufoTextModelCancel,
};
use crate::request::{Backend, Start};
use crate::scheduled::{Limits, OnScheduler, Owner, Requests};
use gufo_ffi::{Text, export_free, guard, guard_or, input, try_box};
use gufo_text_scheduler::Scheduler;
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Duration;

export_free! {
    /// Frees a backend from `gufo_text_backend_new`. Its scheduler ends with
    /// its last request.
    gufo_text_backend_free(Backend)
}

/// Starts the scheduler that the options describe.
///
/// # Safety
/// As for `gufo_text_backend_new`.
#[allow(unsafe_code)]
pub(crate) unsafe fn requests(options: *const GufoTextBackendOptions) -> Option<Arc<Requests>> {
    // SAFETY: the caller's contract.
    unsafe {
        let options = options.as_ref()?;
        // First: it is released on every way out, after the scheduler.
        let owner = Owner { release: options.release, owner: options.owner };
        let model = Model::new(*options.model.as_ref()?);
        let scheduler = Scheduler::from_options(options.scheduler)?;
        let limits = Limits {
            max_context: options.max_context,
            state_bytes_per_token: options.state_bytes_per_token,
            state_budget_bytes: options.state_budget_bytes,
            request_timeout: Duration::from_millis(options.request_timeout_ms),
            stream_start_delay: Duration::from_millis(options.stream_start_delay_ms),
        };
        Some(Arc::new(Requests { model, limits, scheduler, owner }))
    }
}

/// Starts the scheduler; null after an internal failure.
///
/// # Safety
/// The options and what they point to are valid for the call, the scheduler's
/// table until `release` is called, and the model's table until the backend
/// and every request of it are gone.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_text_backend_new(
    options: *const GufoTextBackendOptions,
) -> *mut Backend {
    guard_or(std::ptr::null_mut(), || {
        // SAFETY: the caller's contract.
        let requests = unsafe { requests(options) }?;
        Some(try_box(Backend::new(requests.model, OnScheduler(requests))))
    })
}

/// Starts another scheduler for new requests; false after an internal failure.
///
/// # Safety
/// `backend` is live; otherwise as for `gufo_text_backend_new`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_text_backend_replace(
    backend: *const Backend,
    options: *const GufoTextBackendOptions,
) -> bool {
    guard(false, || {
        // SAFETY: the caller's contract.
        let (requests, backend) = unsafe { (requests(options), backend.as_ref()) };
        let (Some(requests), Some(backend)) = (requests, backend) else { return false };
        backend.replace(OnScheduler(requests));
        true
    })
}

/// Refuses new requests and ends the scheduler.
///
/// # Safety
/// `backend` is live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_text_backend_stop(backend: *const Backend) {
    guard((), || {
        // SAFETY: the caller's contract.
        if let Some(backend) = unsafe { backend.as_ref() } {
            backend.stop();
        }
    });
}

/// # Safety
/// `backend` is live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_text_backend_device_lost(backend: *const Backend) -> bool {
    guard(false, || {
        // SAFETY: the caller's contract.
        unsafe { backend.as_ref() }.is_some_and(|backend| backend.source().device_lost())
    })
}

/// What a prefill that did not end tells its caller.
fn message(stop: &Stop) -> &[u8] {
    match stop {
        Stop::Missing => b"the model cannot do this",
        Stop::Rejected { text, .. } | Stop::Invalid(text) | Stop::Threw(text) => text,
        Stop::TooLong { message, .. } => message,
        Stop::Generation(refusal) => &refusal.message,
        Stop::Unknown => b"unknown error",
    }
}

/// Runs a prompt in tokens that nobody reads, for its cache checkpoints.
///
/// # Safety
/// `backend` is live; `caller` is null or live with its views; `tokens`
/// holds `token_count` tokens; `own_sampling` is a live
/// `sampling::SamplingConfig`; `cancel` is valid as the interface says; and
/// `failed` may be called with `context`. All for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_text_backend_prefill(
    backend: *const Backend,
    caller: *const GufoTextModelCaller,
    tokens: *const u32,
    token_count: usize,
    own_sampling: *const c_void,
    cancel: GufoTextModelCancel,
    failed: Option<unsafe extern "C" fn(context: *mut c_void, message: GufoTextModelBytes)>,
    context: *mut c_void,
) -> bool {
    let ended = guard(Err(Stop::threw("the prefill failed internally")), || {
        // SAFETY: the caller's contract.
        unsafe {
            let Some(backend) = backend.as_ref() else { return Err(Stop::Unknown) };
            let text = |view: Text| std::str::from_utf8(view.get().unwrap_or_default());
            let caller = match caller.as_ref() {
                Some(caller) => Caller {
                    id: text(caller.request_id).unwrap_or_default(),
                    client: text(caller.client).unwrap_or_default(),
                },
                None => Caller { id: "", client: "" },
            };
            let tokens = input(tokens, token_count).unwrap_or_default();
            let sampling = OwnSampling::new(own_sampling);
            let completion = Completion {
                prompt: &[],
                tokens,
                sampling: Sampling::Own(&sampling),
                stops: &[],
                lora: &[],
                cache_prompt: true,
                cache_persist: true,
                cache_capture: true,
                ignore_eos: false,
                logprobs: None,
            };
            let start = Start { max_tokens: 1, observe: false, return_progress: false, cancel };
            backend.source().complete(caller, &completion, start).map(drop)
        }
    });
    match ended {
        Ok(()) => true,
        Err(stop) => {
            if let Some(failed) = failed {
                // SAFETY: the caller's contract.
                unsafe { failed(context, Text::within(message(&stop))) };
            }
            false
        }
    }
}
