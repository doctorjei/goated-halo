use std::collections::BTreeSet;

/// A metadata value of one of the types rotation keys have.
#[derive(Debug, Clone, PartialEq)]
pub enum Value<'a> {
    Unsigned(u64),
    Texts(Vec<&'a [u8]>),
    Unsigneds(&'a [u64]),
    Signeds(&'a [i64]),
    /// Any other type.
    Other,
}

#[derive(Debug, Clone, Copy)]
pub struct Tensor<'a> {
    pub ggml_type: u32,
    /// The row length first.
    pub dimensions: &'a [u64],
    pub bytes: &'a [u8],
}

/// What the reader looks up in a file.
pub trait File<'a> {
    fn value(&self, key: &str) -> Option<Value<'a>>;
    fn tensor(&self, name: &[u8]) -> Option<Tensor<'a>>;
}

/// One side of a rotated tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Side<'a> {
    /// Values per transform, a power of two.
    pub block: u32,
    /// The f16 tensor with a factor per value of the side.
    pub signs: &'a [u8],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Record<'a> {
    pub tensor: &'a [u8],
    /// Along the row length.
    pub input: Side<'a>,
    /// Along the rows.
    pub output: Side<'a>,
}

const VERSION: u64 = 1;
const VERSION_KEY: &str = "rotation.version";
const TENSORS: &str = "rotation.tensors";
const TRANSFORM: &str = "rotation.transform";
const INPUT_BLOCK: &str = "rotation.input_block";
const OUTPUT_BLOCK: &str = "rotation.output_block";
const INPUT_SIGNS: &str = "rotation.input_signs";
const OUTPUT_SIGNS: &str = "rotation.output_signs";
const SHARED_WIDTHS: &str = "rotation.shared_sign_widths";
const SHARED_VALUES: &str = "rotation.shared_sign_values";
const LOOKUP_INVERSE: &str = "rotation.lookup_inverse";
const KEYS: [&str; 10] = [
    VERSION_KEY,
    TENSORS,
    TRANSFORM,
    INPUT_BLOCK,
    OUTPUT_BLOCK,
    INPUT_SIGNS,
    OUTPUT_SIGNS,
    SHARED_WIDTHS,
    SHARED_VALUES,
    LOOKUP_INVERSE,
];

const WALSH_HADAMARD: &[u8] = b"normalized-sylvester-walsh-hadamard";
const IDENTITY: &[u8] = b"identity";
const SHARED: &[u8] = b"shared";
const GGML_F16: u32 = 1;
/// All ones in an infinity and a NaN.
const F16_EXPONENT: u16 = 0x7C00;

/// The records of `file`, none when it has no `rotation.*` keys. Anything
/// malformed, unknown or not supported yet is an error, with a message that
/// may quote bytes of the file.
pub fn read<'a>(file: &impl File<'a>) -> Result<Vec<Record<'a>>, String> {
    if KEYS.iter().all(|key| file.value(key).is_none()) {
        return Ok(Vec::new());
    }
    match file.value(VERSION_KEY) {
        Some(Value::Unsigned(VERSION)) => {}
        Some(Value::Unsigned(version)) if version <= u64::from(u32::MAX) => {
            return Err(format!(
                "{VERSION_KEY} {version} is unknown; this build reads version {VERSION}"
            ));
        }
        _ => {
            return Err(format!("the file has rotation.* keys but no unsigned {VERSION_KEY}"));
        }
    }
    let tensors = match file.value(TENSORS) {
        Some(Value::Texts(tensors)) if !tensors.is_empty() => tensors,
        _ => return Err(format!("{TENSORS} must be a non-empty array of strings")),
    };
    let count = tensors.len();
    let texts = |key| match file.value(key) {
        Some(Value::Texts(texts)) if texts.len() == count => Ok(texts),
        _ => Err(format!("{key} must be an array of {count} strings, one per {TENSORS} entry")),
    };
    let transforms = texts(TRANSFORM)?;
    let input_signs = texts(INPUT_SIGNS)?;
    let output_signs = texts(OUTPUT_SIGNS)?;
    let blocks = |key| match file.value(key) {
        Some(Value::Unsigneds(blocks)) if blocks.len() == count => Ok(blocks),
        _ => Err(format!(
            "{key} must be an array of {count} unsigned integers, one per {TENSORS} entry"
        )),
    };
    let input_blocks = blocks(INPUT_BLOCK)?;
    let output_blocks = blocks(OUTPUT_BLOCK)?;

    let mut reader = Reader { file, unsupported: None };
    reader.shared_signs()?;
    reader.lookup_inverse()?;
    let mut names = BTreeSet::new();
    let mut records = Vec::new();
    for (i, &tensor) in tensors.iter().enumerate() {
        let name = quote(tensor);
        let Some(info) = file.tensor(tensor) else {
            return Err(format!("{TENSORS} names {name}, which is not in the file"));
        };
        if transforms[i] != WALSH_HADAMARD {
            let transform = quote(transforms[i]);
            return Err(format!("{name} has unknown rotation transform '{transform}'"));
        }
        let length = |i: usize| info.dimensions.get(i).copied().unwrap_or(1);
        let input = Side { block: 0, signs: input_signs[i] };
        let input = reader.side(&format!("{name} input"), input, input_blocks[i], length(0))?;
        let output = Side { block: 0, signs: output_signs[i] };
        let output = reader.side(&format!("{name} output"), output, output_blocks[i], length(1))?;
        match (input.block, output.block) {
            (0, 0) => {
                return Err(format!("{name} has a rotation record that rotates neither side"));
            }
            (0, _) => reader.unsupported(|| format!("{name} rotates only its output side")),
            (_, 0) => reader.unsupported(|| format!("{name} rotates only its input side")),
            _ => {}
        }
        if !names.insert(tensor) {
            return Err(format!("{name} has more than one rotation record"));
        }
        records.push(Record { tensor, input, output });
    }
    match reader.unsupported {
        Some(feature) => Err(format!("{feature}, which is not supported yet")),
        None => Ok(records),
    }
}

/// Text of the file for a message.
fn quote(text: &[u8]) -> String {
    String::from_utf8_lossy(text).into_owned()
}

struct Reader<'f, F> {
    file: &'f F,
    /// The first feature this build recognizes but cannot run yet. A malformed
    /// record is reported before it.
    unsupported: Option<String>,
}

impl<'a, F: File<'a>> Reader<'_, F> {
    fn unsupported(&mut self, feature: impl FnOnce() -> String) {
        self.unsupported.get_or_insert_with(feature);
    }

    /// The shared sign table: distinct widths, each with a vector of +-1.
    fn shared_signs(&mut self) -> Result<(), String> {
        let (widths, values) =
            match (self.file.value(SHARED_WIDTHS), self.file.value(SHARED_VALUES)) {
                (None, None) => return Ok(()),
                (Some(Value::Signeds(widths)), Some(Value::Signeds(values))) => (widths, values),
                _ => {
                    return Err(format!(
                        "{SHARED_WIDTHS} and {SHARED_VALUES} must both be arrays of signed integers"
                    ));
                }
            };
        let mut seen = BTreeSet::new();
        if !widths.iter().all(|&width| width > 0 && seen.insert(width)) {
            return Err(format!("{SHARED_WIDTHS} must hold distinct positive widths"));
        }
        let total: u128 = widths.iter().map(|width| u128::from(width.unsigned_abs())).sum();
        let count = values.len();
        if total != count as u128 {
            return Err(format!("{SHARED_VALUES} has {count} values, the widths add to {total}"));
        }
        if !values.iter().all(|value| matches!(value, 1 | -1)) {
            return Err(format!("{SHARED_VALUES} holds a value other than +-1"));
        }
        self.unsupported(|| format!("shared signs ({SHARED_WIDTHS})"));
        Ok(())
    }

    fn lookup_inverse(&mut self) -> Result<(), String> {
        let names = match self.file.value(LOOKUP_INVERSE) {
            None => return Ok(()),
            Some(Value::Texts(names)) => names,
            Some(_) => return Err(format!("{LOOKUP_INVERSE} must be an array of strings")),
        };
        if let Some(name) = names.iter().find(|name| self.file.tensor(name).is_none()) {
            let name = quote(name);
            return Err(format!("{LOOKUP_INVERSE} names {name}, which is not in the file"));
        }
        self.unsupported(|| LOOKUP_INVERSE.to_owned());
        Ok(())
    }

    /// `side` with its block, for the side `at` of a tensor, `length` long. A
    /// block of 0 means that the side is not rotated.
    fn side(
        &mut self,
        at: &str,
        side: Side<'a>,
        block: u64,
        length: u64,
    ) -> Result<Side<'a>, String> {
        let signs = quote(side.signs);
        if block == 0 {
            if !side.signs.is_empty() {
                return Err(format!(
                    "{at} has block 0 but signs '{signs}'; a side that is not rotated takes empty signs"
                ));
            }
            return Ok(side);
        }
        let narrow = match u32::try_from(block) {
            Ok(narrow) if narrow.is_power_of_two() => narrow,
            _ => return Err(format!("{at} block {block} is not a power of two")),
        };
        if !length.is_multiple_of(block) {
            return Err(format!("{at} block {block} does not divide its length {length}"));
        }
        if side.signs == SHARED && self.file.value(SHARED_WIDTHS).is_none() {
            return Err(format!("{at} takes shared signs, but the file has no {SHARED_WIDTHS}"));
        }
        if side.signs == SHARED || side.signs == IDENTITY {
            self.unsupported(|| format!("{at} signs '{signs}'"));
        } else {
            self.sign_tensor(side.signs, length)
                .map_err(|problem| format!("{at} signs {signs}{problem}"))?;
        }
        Ok(Side { block: narrow, ..side })
    }

    /// Checks the f16 tensor `name`: one dimension of `length` finite values,
    /// signs that may carry a scale.
    fn sign_tensor(&self, name: &[u8], length: u64) -> Result<(), String> {
        let Some(info) = self.file.tensor(name) else {
            return Err(" are not in the file".to_owned());
        };
        if info.ggml_type != GGML_F16 || info.dimensions != [length] {
            return Err(format!(" must be f16 [{length}]"));
        }
        let values = usize::try_from(length).ok();
        let Some(values) = values.and_then(|n| info.bytes.as_chunks::<2>().0.get(..n)) else {
            return Err(" are truncated".to_owned());
        };
        let finite = |half: &[u8; 2]| u16::from_le_bytes(*half) & F16_EXPONENT != F16_EXPONENT;
        match values.iter().position(|half| !finite(half)) {
            Some(i) => Err(format!("[{i}] is not finite")),
            None => Ok(()),
        }
    }
}
