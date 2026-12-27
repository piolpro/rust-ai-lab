//! Minimal byte-level Byte Pair Encoding (BPE) tokenizer.
//!
//! Training starts from the 256 raw bytes and repeatedly merges the most
//! frequent adjacent pair of tokens. Encoding replays the learned merges in
//! rank order, so `decode(encode(x)) == x` for every byte string.

use std::collections::HashMap;
use std::fmt;

/// Errors returned when decoding token ids.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    /// The id is not part of the vocabulary.
    UnknownToken(u32),
    /// The decoded bytes are not valid UTF-8.
    InvalidUtf8,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeError::UnknownToken(id) => write!(f, "unknown token id {id}"),
            DecodeError::InvalidUtf8 => write!(f, "decoded bytes are not valid UTF-8"),
        }
    }
}

impl std::error::Error for DecodeError {}

/// A trained byte-level BPE tokenizer.
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    /// `vocab[id]` holds the byte sequence represented by that token.
    vocab: Vec<Vec<u8>>,
    /// Merges in learned order: `(left, right) -> merged id`.
    merges: Vec<((u32, u32), u32)>,
    /// Pair -> (rank, merged id). Lower rank means earlier / higher priority.
    ranks: HashMap<(u32, u32), (usize, u32)>,
}

impl Default for BpeTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl BpeTokenizer {
    /// Creates an untrained tokenizer whose vocabulary is exactly the 256 bytes.
    pub fn new() -> Self {
        let vocab = (0..=255u8).map(|b| vec![b]).collect();
        Self {
            vocab,
            merges: Vec::new(),
            ranks: HashMap::new(),
        }
    }

    /// Trains BPE merges on `corpus` until the vocabulary reaches
    /// `vocab_size` (including the 256 base bytes) or no pair occurs twice.
    ///
    /// Each slice in `corpus` is treated as a separate document, so merges
    /// never cross document boundaries. Ties are broken by choosing the
    /// lexicographically smallest pair, which makes training deterministic.
    pub fn train(corpus: &[&[u8]], vocab_size: usize) -> Self {
        let mut tok = Self::new();
        let target = vocab_size.max(256);
        let mut docs: Vec<Vec<u32>> = corpus
            .iter()
            .map(|d| d.iter().map(|&b| u32::from(b)).collect())
            .collect();

        while tok.vocab.len() < target {
            let mut counts: HashMap<(u32, u32), usize> = HashMap::new();
            for doc in &docs {
                for pair in doc.windows(2) {
                    *counts.entry((pair[0], pair[1])).or_insert(0) += 1;
                }
            }

            let best = counts
                .iter()
                .filter(|(_, &c)| c >= 2)
                .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)))
                .map(|(&pair, _)| pair);

            let Some(pair) = best else { break };

            let new_id = tok.vocab.len() as u32;
            for doc in &mut docs {
                merge_pair(doc, pair, new_id);
            }
            tok.add_merge(pair, new_id);
        }
        tok
    }

    fn add_merge(&mut self, pair: (u32, u32), new_id: u32) {
        let mut bytes = self.vocab[pair.0 as usize].clone();
        bytes.extend_from_slice(&self.vocab[pair.1 as usize]);
        debug_assert_eq!(new_id as usize, self.vocab.len());
        self.vocab.push(bytes);
        self.ranks.insert(pair, (self.merges.len(), new_id));
        self.merges.push((pair, new_id));
    }

    /// Number of tokens in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// The learned merges in rank order.
    pub fn merges(&self) -> &[((u32, u32), u32)] {
        &self.merges
    }

    /// Bytes represented by `id`, if it exists.
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.vocab.get(id as usize).map(Vec::as_slice)
    }

    /// Encodes raw bytes into token ids.
    pub fn encode(&self, text: &[u8]) -> Vec<u32> {
        let mut ids: Vec<u32> = text.iter().map(|&b| u32::from(b)).collect();
        loop {
            // Find the adjacent pair with the lowest merge rank.
            let mut best: Option<(usize, (u32, u32), u32)> = None;
            for pair in ids.windows(2) {
                let key = (pair[0], pair[1]);
                if let Some(&(rank, new_id)) = self.ranks.get(&key) {
                    if best.is_none_or(|(r, _, _)| rank < r) {
                        best = Some((rank, key, new_id));
                    }
                }
            }
            let Some((_, pair, new_id)) = best else { break };
            merge_pair(&mut ids, pair, new_id);
        }
        ids
    }

    /// Encodes a UTF-8 string into token ids.
    pub fn encode_str(&self, text: &str) -> Vec<u32> {
        self.encode(text.as_bytes())
    }

    /// Decodes token ids back into raw bytes.
    pub fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, DecodeError> {
        let mut out = Vec::new();
        for &id in ids {
            let bytes = self.token_bytes(id).ok_or(DecodeError::UnknownToken(id))?;
            out.extend_from_slice(bytes);
        }
        Ok(out)
    }

    /// Decodes token ids into a UTF-8 string.
    pub fn decode_str(&self, ids: &[u32]) -> Result<String, DecodeError> {
        String::from_utf8(self.decode(ids)?).map_err(|_| DecodeError::InvalidUtf8)
    }

    /// Exports the vocabulary as lines of `<id>\t<hex bytes>`, followed by the
    /// merges as `<rank>\t<left>\t<right>\t<new id>` after a `# merges` marker.
    pub fn export_vocab(&self) -> String {
        let mut out = String::from("# vocab\n");
        for (id, bytes) in self.vocab.iter().enumerate() {
            out.push_str(&id.to_string());
            out.push('\t');
            for b in bytes {
                out.push_str(&format!("{b:02x}"));
            }
            out.push('\n');
        }
        out.push_str("# merges\n");
        for (rank, ((l, r), new_id)) in self.merges.iter().enumerate() {
            out.push_str(&format!("{rank}\t{l}\t{r}\t{new_id}\n"));
        }
        out
    }
}

/// Replaces every non-overlapping occurrence of `pair` in `ids` with `new_id`.
fn merge_pair(ids: &mut Vec<u32>, pair: (u32, u32), new_id: u32) {
    let mut out = Vec::with_capacity(ids.len());
    let mut i = 0;
    while i < ids.len() {
        if i + 1 < ids.len() && (ids[i], ids[i + 1]) == pair {
            out.push(new_id);
            i += 2;
        } else {
            out.push(ids[i]);
            i += 1;
        }
    }
    *ids = out;
}

#[cfg(test)]
mod tests {
    use super::*;

    const CORPUS: &[&[u8]] = &[
        b"the quick brown fox jumps over the lazy dog",
        b"the fox and the dog and the quick fox",
        b"low lower lowest newer newest wider",
    ];

    #[test]
    fn untrained_roundtrip_is_identity_bytes() {
        let tok = BpeTokenizer::new();
        let ids = tok.encode(b"hello");
        assert_eq!(ids, vec![104, 101, 108, 108, 111]);
        assert_eq!(tok.decode(&ids).unwrap(), b"hello");
        assert_eq!(tok.vocab_size(), 256);
    }

    #[test]
    fn training_grows_vocab_and_compresses() {
        let tok = BpeTokenizer::train(CORPUS, 300);
        assert!(tok.vocab_size() > 256);
        assert!(tok.vocab_size() <= 300);
        assert_eq!(tok.merges().len(), tok.vocab_size() - 256);

        let text = b"the quick fox and the dog";
        let ids = tok.encode(text);
        assert!(ids.len() < text.len(), "expected compression, got {ids:?}");
    }

    #[test]
    fn roundtrip_after_training() {
        let tok = BpeTokenizer::train(CORPUS, 320);
        for text in [
            &b""[..],
            b"the",
            b"the quick brown fox",
            b"unseen \\x00 bytes \xff\xfe and unicode: \xc3\xa4\xc3\xb6\xc3\xbc",
            "Grüße aus Berlin 🚀".as_bytes(),
        ] {
            let ids = tok.encode(text);
            assert_eq!(tok.decode(&ids).unwrap(), text);
        }
    }

    #[test]
    fn training_is_deterministic() {
        let a = BpeTokenizer::train(CORPUS, 290);
        let b = BpeTokenizer::train(CORPUS, 290);
        assert_eq!(a.export_vocab(), b.export_vocab());
    }

    #[test]
    fn merges_do_not_cross_documents() {
        // "ab" never appears inside one document, only across the boundary.
        let tok = BpeTokenizer::train(&[b"xa", b"bx"], 300);
        assert!(tok.merges().iter().all(|&((l, r), _)| !(l == u32::from(b'a') && r == u32::from(b'b'))));
    }

    #[test]
    fn stops_when_no_pair_repeats() {
        let tok = BpeTokenizer::train(&[b"abc"], 1000);
        assert_eq!(tok.vocab_size(), 256);
    }

    #[test]
    fn decode_rejects_unknown_ids() {
        let tok = BpeTokenizer::new();
        assert_eq!(tok.decode(&[1, 999]), Err(DecodeError::UnknownToken(999)));
        assert_eq!(tok.decode_str(&[0xff]), Err(DecodeError::InvalidUtf8));
    }

    #[test]
    fn vocab_export_lists_all_tokens_and_merges() {
        let tok = BpeTokenizer::train(CORPUS, 270);
        let export = tok.export_vocab();
        let vocab_lines = export
            .lines()
            .skip_while(|l| *l != "# vocab")
            .skip(1)
            .take_while(|l| *l != "# merges")
            .count();
        assert_eq!(vocab_lines, tok.vocab_size());
        let merge_lines = export.lines().skip_while(|l| *l != "# merges").skip(1).count();
        assert_eq!(merge_lines, tok.merges().len());
        assert!(export.contains("\n97\t61\n"), "byte 'a' should export as hex 61");
    }
}
