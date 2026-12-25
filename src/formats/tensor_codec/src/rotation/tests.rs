use super::*;
use std::collections::BTreeMap;

/// The metadata and tensors of a file.
#[derive(Clone)]
struct Fake<'a> {
    values: BTreeMap<&'static str, Value<'a>>,
    tensors: BTreeMap<&'a [u8], Stored<'a>>,
}

/// The type, dimensions and bytes of a tensor.
type Stored<'a> = (u32, Vec<u64>, &'a [u8]);

impl<'a> File<'a> for &'a Fake<'a> {
    fn value(&self, key: &str) -> Option<Value<'a>> {
        self.values.get(key).cloned()
    }
    fn tensor(&self, name: &[u8]) -> Option<Tensor<'a>> {
        self.tensors.get(name).map(|(ggml_type, dimensions, bytes)| Tensor {
            ggml_type: *ggml_type,
            dimensions,
            bytes,
        })
    }
}

const SIGNS: [u8; 512] = {
    let mut signs = [0; 512];
    let mut i = 1;
    while i < 512 {
        signs[i] = 0xBC;
        i += 2;
    }
    signs
};

/// Tensor `w` of 128 rows of 256, rotated on both sides.
fn good() -> Fake<'static> {
    let texts = |text: &'static str| Value::Texts(vec![text.as_bytes()]);
    Fake {
        values: BTreeMap::from([
            ("rotation.version", Value::Unsigned(1)),
            ("rotation.tensors", texts("w")),
            ("rotation.transform", texts("normalized-sylvester-walsh-hadamard")),
            ("rotation.input_block", Value::Unsigneds(&[128])),
            ("rotation.output_block", Value::Unsigneds(&[64])),
            ("rotation.input_signs", texts("su")),
            ("rotation.output_signs", texts("sv")),
        ]),
        tensors: BTreeMap::from([
            (&b"w"[..], (30, vec![256, 128, 2], &[][..])),
            (b"su", (1, vec![256], &SIGNS)),
            (b"sv", (1, vec![128], &SIGNS[..256])),
        ]),
    }
}

/// The message for the good file after `change`.
fn refusal(change: impl FnOnce(&mut Fake<'static>)) -> String {
    let mut file = good();
    change(&mut file);
    read(&&file).unwrap_err()
}

#[test]
fn reads_records_and_files_without_them() {
    let record = Record {
        tensor: b"w",
        input: Side { block: 128, signs: b"su" },
        output: Side { block: 64, signs: b"sv" },
    };
    assert_eq!(read(&&good()), Ok(vec![record]));
    let mut plain = good();
    plain.values.clear();
    assert_eq!(read(&&plain), Ok(vec![]));
}

#[test]
fn refuses_malformed_keys() {
    for key in KEYS_OF_A_RECORD {
        for value in
            [None, Some(Value::Other), Some(Value::Texts(vec![])), Some(Value::Unsigneds(&[]))]
        {
            let message = refusal(|file| {
                file.values.remove(key);
                file.values.extend(value.map(|value| (key, value)));
            });
            assert!(message.contains(key), "{message}");
        }
    }
    let version = |version| {
        refusal(|file| _ = file.values.insert("rotation.version", Value::Unsigned(version)))
    };
    assert_eq!(version(2), "rotation.version 2 is unknown; this build reads version 1");
    assert!(version(1 << 32).contains("no unsigned rotation.version"));
}

const KEYS_OF_A_RECORD: [&str; 7] = [
    "rotation.version",
    "rotation.tensors",
    "rotation.transform",
    "rotation.input_block",
    "rotation.output_block",
    "rotation.input_signs",
    "rotation.output_signs",
];

#[test]
fn refuses_records_that_do_not_fit_their_tensors() {
    let set = |key: &'static str, value: Value<'static>| {
        refusal(|file| _ = file.values.insert(key, value))
    };
    let text = |text: &'static [u8]| Value::Texts(vec![text]);
    assert_eq!(
        set("rotation.tensors", text(b"x")),
        "rotation.tensors names x, which is not in the file"
    );
    assert_eq!(
        set("rotation.transform", text(b"dct\xFF")),
        "w has unknown rotation transform 'dct\u{FFFD}'"
    );
    for (block, problem) in [
        (96, "w input block 96 is not a power of two"),
        (1 << 32, "w input block 4294967296 is not a power of two"),
        (512, "w input block 512 does not divide its length 256"),
        (0, "w input has block 0 but signs 'su'; a side that is not rotated takes empty signs"),
    ] {
        let blocks: &'static [u64] = Box::leak(Box::new([block]));
        assert_eq!(set("rotation.input_block", Value::Unsigneds(blocks)), problem);
    }
    assert_eq!(set("rotation.output_signs", text(b"x")), "w output signs x are not in the file");

    let signs = |ggml_type, length, bytes| {
        refusal(|file| _ = file.tensors.insert(b"su", (ggml_type, vec![length], bytes)))
    };
    assert_eq!(signs(0, 256, &SIGNS), "w input signs su must be f16 [256]");
    assert_eq!(signs(1, 128, &SIGNS), "w input signs su must be f16 [256]");
    assert_eq!(signs(1, 256, &SIGNS[1..]), "w input signs su are truncated");
    let mut infinite = SIGNS;
    infinite[2 * 77 + 1] = 0x7C;
    let infinite = Box::leak(Box::new(infinite));
    assert_eq!(signs(1, 256, infinite), "w input signs su[77] is not finite");

    let twice = refusal(|file| {
        for value in file.values.values_mut() {
            match value {
                Value::Texts(texts) => texts.push(texts[0]),
                Value::Unsigneds(blocks) => *blocks = &[128, 128],
                _ => {}
            }
        }
    });
    assert_eq!(twice, "w has more than one rotation record");
}

#[test]
fn names_features_that_are_not_supported_yet() {
    let one_side = |file: &mut Fake<'static>| {
        file.values.insert("rotation.output_block", Value::Unsigneds(&[0]));
        file.values.insert("rotation.output_signs", Value::Texts(vec![b""]));
    };
    assert_eq!(refusal(one_side), "w rotates only its input side, which is not supported yet");
    let neither = refusal(|file| {
        one_side(file);
        file.values.insert("rotation.input_block", Value::Unsigneds(&[0]));
        file.values.insert("rotation.input_signs", Value::Texts(vec![b""]));
    });
    assert_eq!(neither, "w has a rotation record that rotates neither side");

    let signs = |signs: &'static [u8]| {
        refusal(|file| _ = file.values.insert("rotation.input_signs", Value::Texts(vec![signs])))
    };
    assert_eq!(signs(b"identity"), "w input signs 'identity', which is not supported yet");
    assert_eq!(
        signs(b"shared"),
        "w input takes shared signs, but the file has no rotation.shared_sign_widths"
    );
    let shared = |widths, values| {
        refusal(|file| {
            file.values.insert("rotation.shared_sign_widths", Value::Signeds(widths));
            file.values.insert("rotation.shared_sign_values", Value::Signeds(values));
        })
    };
    assert_eq!(
        shared(&[2, 1], &[1, -1, 1]),
        "shared signs (rotation.shared_sign_widths), which is not supported yet"
    );
    let distinct = "rotation.shared_sign_widths must hold distinct positive widths";
    assert_eq!(shared(&[1, 1], &[1, 1]), distinct);
    assert_eq!(shared(&[-1], &[]), distinct);
    assert_eq!(
        shared(&[i64::MAX, 2], &[1]),
        "rotation.shared_sign_values has 1 values, the widths add to 9223372036854775809"
    );
    assert_eq!(shared(&[1], &[0]), "rotation.shared_sign_values holds a value other than +-1");

    let lookup = |value| refusal(|file| _ = file.values.insert("rotation.lookup_inverse", value));
    assert_eq!(
        lookup(Value::Texts(vec![b"w"])),
        "rotation.lookup_inverse, which is not supported yet"
    );
    assert_eq!(
        lookup(Value::Texts(vec![b"x"])),
        "rotation.lookup_inverse names x, which is not in the file"
    );
    assert_eq!(lookup(Value::Other), "rotation.lookup_inverse must be an array of strings");
}
