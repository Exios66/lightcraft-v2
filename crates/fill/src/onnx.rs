//! The weights of an ONNX model: a hand-written walk over the protobuf encoding that reads the
//! graph's FLOAT initializers and nothing else. The file is untrusted input: every length is
//! checked against the bytes that are there, and the walk is three fixed levels deep
//! (`ModelProto` → `GraphProto` → `TensorProto`), with no recursion.

use crate::Error;

/// One FLOAT initializer of the graph: its name, shape and little-endian data.
#[derive(Clone, Debug, PartialEq)]
pub struct Initializer {
    pub name: String,
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

// Field numbers from onnx.proto.
const MODEL_GRAPH: u64 = 7;
const GRAPH_INITIALIZER: u64 = 5;
const TENSOR_DIMS: u64 = 1;
const TENSOR_DATA_TYPE: u64 = 2;
const TENSOR_NAME: u64 = 8;
const TENSOR_RAW_DATA: u64 = 9;
const TENSOR_EXTERNAL_DATA: u64 = 13;
const TENSOR_DATA_LOCATION: u64 = 14;
/// `TensorProto.DataType.FLOAT`.
const FLOAT: u64 = 1;
/// `TensorProto.DataLocation.EXTERNAL`.
const EXTERNAL: u64 = 1;

/// The FLOAT initializers of the model's graph, in file order. Initializers of other types are
/// skipped. Fails on malformed protobuf, a length that runs past the input, weights stored outside
/// the file, or a FLOAT tensor whose data doesn't match its shape.
pub fn read_initializers(bytes: &[u8]) -> Result<Vec<Initializer>, Error> {
    let mut out = Vec::new();
    let mut graphs = 0;
    let mut model = Reader::new(bytes);
    while let Some((field, value)) = model.field()? {
        if let (MODEL_GRAPH, Value::Bytes(graph)) = (field, value) {
            graphs += 1;
            let mut graph = Reader::new(graph);
            while let Some((field, value)) = graph.field()? {
                if let (GRAPH_INITIALIZER, Value::Bytes(tensor)) = (field, value)
                    && let Some(t) = tensor_proto(tensor)?
                {
                    out.push(t);
                }
            }
        }
    }
    if graphs == 0 {
        return Err(bad("no graph in the model"));
    }
    Ok(out)
}

/// One `TensorProto`, if it is FLOAT.
fn tensor_proto(bytes: &[u8]) -> Result<Option<Initializer>, Error> {
    let mut dims = Vec::new();
    let mut data_type = 0;
    let mut name = None;
    let mut raw = None;
    let mut t = Reader::new(bytes);
    while let Some((field, value)) = t.field()? {
        match (field, value) {
            (TENSOR_DIMS, Value::Varint(d)) => dims.push(d),
            (TENSOR_DIMS, Value::Bytes(packed)) => {
                let mut p = Reader::new(packed);
                while !p.done() {
                    dims.push(p.varint()?);
                }
            }
            (TENSOR_DATA_TYPE, Value::Varint(v)) => data_type = v,
            (TENSOR_NAME, Value::Bytes(n)) => {
                name = Some(String::from_utf8(n.to_vec()).map_err(|_| bad("a tensor name is not UTF-8"))?);
            }
            (TENSOR_RAW_DATA, Value::Bytes(r)) => raw = Some(r),
            (TENSOR_EXTERNAL_DATA, _) => return Err(bad("tensor data stored outside the file is not supported")),
            (TENSOR_DATA_LOCATION, Value::Varint(EXTERNAL)) => {
                return Err(bad("tensor data stored outside the file is not supported"));
            }
            _ => {}
        }
    }
    if data_type != FLOAT {
        return Ok(None);
    }
    let name = name.unwrap_or_default();
    let dims = dims
        .into_iter()
        .map(|d| usize::try_from(d).map_err(|_| bad(&format!("tensor {name}: dimension {d} is too large"))))
        .collect::<Result<Vec<_>, _>>()?;
    let count = dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d)).ok_or_else(|| bad(&format!("tensor {name}: too many elements")))?;
    let raw = raw.ok_or_else(|| bad(&format!("tensor {name}: no raw data")))?;
    if count.checked_mul(4) != Some(raw.len()) {
        return Err(bad(&format!("tensor {name}: {} data bytes for shape {dims:?}", raw.len())));
    }
    let data = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    Ok(Some(Initializer { name, dims, data }))
}

fn bad(what: &str) -> Error {
    Error::Model(format!("not a readable ONNX file: {what}"))
}

/// A field's value. Fixed-width values are skipped by the callers, so their bytes are not kept.
enum Value<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Fixed,
}

/// A cursor over one protobuf message.
struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn done(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn varint(&mut self) -> Result<u64, Error> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = *self.bytes.get(self.pos).ok_or_else(|| bad("truncated"))?;
            self.pos += 1;
            v |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(bad("a varint is too long"))
    }

    fn take(&mut self, n: u64) -> Result<&'a [u8], Error> {
        let n = usize::try_from(n).map_err(|_| bad("a length runs past the end"))?;
        let end = self.pos.checked_add(n).filter(|&e| e <= self.bytes.len()).ok_or_else(|| bad("a length runs past the end"))?;
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    /// The next field number and value, or `None` at the end of the message.
    fn field(&mut self) -> Result<Option<(u64, Value<'a>)>, Error> {
        if self.done() {
            return Ok(None);
        }
        let key = self.varint()?;
        let value = match key & 7 {
            0 => Value::Varint(self.varint()?),
            1 => {
                self.take(8)?;
                Value::Fixed
            }
            2 => {
                let n = self.varint()?;
                Value::Bytes(self.take(n)?)
            }
            5 => {
                self.take(4)?;
                Value::Fixed
            }
            w => return Err(bad(&format!("unsupported wire type {w}"))),
        };
        Ok(Some((key >> 3, value)))
    }
}
