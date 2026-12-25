//! `rotation.*` metadata: which tensors of a file are stored rotated, and how.
//! The C interface is `gufo/tensor_rotation.h`.

mod ffi;
mod read;

pub use ffi::*;
pub use read::{File, Record, Side, Tensor, Value, read};

#[cfg(test)]
mod tests;
