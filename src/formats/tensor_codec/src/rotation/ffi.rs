use std::ffi::{c_int, c_void};

use gufo_ffi::{guard_or, input};

pub use gufo_ffi::Text as GufoRotationText;

use super::read::{File, Tensor, Value, read};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoRotationKind {
    Other = 0,
    Unsigned = 1,
    Texts = 2,
    Unsigneds = 3,
    Signeds = 4,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoRotationValue {
    pub kind: GufoRotationKind,
    pub number: u64,
    pub texts: *const GufoRotationText,
    pub unsigneds: *const u64,
    pub signeds: *const i64,
    pub len: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoRotationTensor {
    pub ggml_type: u32,
    pub dimensions: *const u64,
    pub dimension_count: usize,
    pub bytes: GufoRotationText,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoRotationRecord {
    pub tensor: GufoRotationText,
    pub input_block: u32,
    pub output_block: u32,
    pub input_signs: GufoRotationText,
    pub output_signs: GufoRotationText,
}

pub type GufoRotationFindValueFn = unsafe extern "C" fn(
    context: *mut c_void,
    key: GufoRotationText,
    value: *mut GufoRotationValue,
) -> c_int;
pub type GufoRotationFindTensorFn = unsafe extern "C" fn(
    context: *mut c_void,
    name: GufoRotationText,
    tensor: *mut GufoRotationTensor,
) -> c_int;
pub type GufoRotationRecordFn =
    unsafe extern "C" fn(context: *mut c_void, record: *const GufoRotationRecord);
pub type GufoRotationErrorFn =
    unsafe extern "C" fn(context: *mut c_void, message: GufoRotationText);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoRotationFile {
    pub context: *mut c_void,
    pub find_value: Option<GufoRotationFindValueFn>,
    pub find_tensor: Option<GufoRotationFindTensorFn>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoRotationStatus {
    Ok = 0,
    Refused = 1,
    Internal = 2,
}

/// A file behind the caller's two lookups, whose results stay valid for 'a.
struct Lookups<'a> {
    context: *mut c_void,
    find_value: GufoRotationFindValueFn,
    find_tensor: GufoRotationFindTensorFn,
    lifetime: std::marker::PhantomData<&'a [u8]>,
}

/// A null range with a length is a caller bug, which `guard_or` reports.
fn required<T>(range: Option<T>) -> T {
    range.expect("null range from a rotation lookup")
}

impl<'a> File<'a> for Lookups<'a> {
    #[allow(unsafe_code)]
    fn value(&self, key: &str) -> Option<Value<'a>> {
        let mut value = GufoRotationValue {
            kind: GufoRotationKind::Other,
            number: 0,
            texts: std::ptr::null(),
            unsigneds: std::ptr::null(),
            signeds: std::ptr::null(),
            len: 0,
        };
        // SAFETY: the caller of `gufo_rotation_read` supplied the callback for
        // this context, and `value` is writable.
        let found = unsafe {
            (self.find_value)(self.context, GufoRotationText::new(key.as_bytes()), &raw mut value)
        };
        if found == 0 {
            return None;
        }
        // SAFETY: the callback fills the array `kind` names with `len` values
        // that stay valid for 'a.
        Some(unsafe {
            match value.kind {
                GufoRotationKind::Other => Value::Other,
                GufoRotationKind::Unsigned => Value::Unsigned(value.number),
                GufoRotationKind::Texts => {
                    let texts = required(input(value.texts, value.len));
                    Value::Texts(texts.iter().map(|text| required(text.get())).collect())
                }
                GufoRotationKind::Unsigneds => {
                    Value::Unsigneds(required(input(value.unsigneds, value.len)))
                }
                GufoRotationKind::Signeds => {
                    Value::Signeds(required(input(value.signeds, value.len)))
                }
            }
        })
    }

    #[allow(unsafe_code)]
    fn tensor(&self, name: &[u8]) -> Option<Tensor<'a>> {
        let mut tensor = GufoRotationTensor {
            ggml_type: 0,
            dimensions: std::ptr::null(),
            dimension_count: 0,
            bytes: GufoRotationText::EMPTY,
        };
        // SAFETY: as in `value`.
        let found = unsafe {
            (self.find_tensor)(self.context, GufoRotationText::new(name), &raw mut tensor)
        };
        // SAFETY: the callback fills both ranges, which stay valid for 'a.
        (found != 0).then(|| unsafe {
            Tensor {
                ggml_type: tensor.ggml_type,
                dimensions: required(input(tensor.dimensions, tensor.dimension_count)),
                bytes: required(tensor.bytes.get()),
            }
        })
    }
}

/// Reads and checks the rotation records of a file; see `read`.
///
/// # Safety
/// The callbacks accept `file.context` and do not unwind. What the lookups
/// fill in is valid, and not written to, until this call returns.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_rotation_read(
    file: GufoRotationFile,
    record: Option<GufoRotationRecordFn>,
    error: Option<GufoRotationErrorFn>,
) -> GufoRotationStatus {
    guard_or(GufoRotationStatus::Internal, || {
        let (record, error) = (record?, error?);
        let lookups = Lookups {
            context: file.context,
            find_value: file.find_value?,
            find_tensor: file.find_tensor?,
            lifetime: std::marker::PhantomData,
        };
        let records = match read(&lookups) {
            Ok(records) => records,
            Err(message) => {
                // SAFETY: the message lives through the call.
                unsafe { error(file.context, GufoRotationText::new(message.as_bytes())) };
                return Some(GufoRotationStatus::Refused);
            }
        };
        for found in records {
            let found = GufoRotationRecord {
                tensor: GufoRotationText::new(found.tensor),
                input_block: found.input.block,
                output_block: found.output.block,
                input_signs: GufoRotationText::new(found.input.signs),
                output_signs: GufoRotationText::new(found.output.signs),
            };
            // SAFETY: the record and what it names live through the call.
            unsafe { record(file.context, &raw const found) };
        }
        Some(GufoRotationStatus::Ok)
    })
}
