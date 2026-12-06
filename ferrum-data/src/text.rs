//! Text data for language models: tokenizers, a positional train/validation
//! split, and a seeded sampler of random `[batch, seq]` token windows.
//!
//! The random generator is SplitMix64 with a single `u64` of state, so a run is
//! reproducible from its seed, the state can be saved in a checkpoint, and the
//! same stream is easy to reproduce outside Rust (the PyTorch comparison script
//! does).

use std::collections::HashMap;

use ferrum_core::{Device, FerrumError, Result, Tensor};

/// Maps text to token ids and back. `decode(encode(s)) == s` for every `s` the
/// tokenizer can represent.
pub trait Tokenizer {
    /// Number of distinct token ids; ids are `0..vocab_size()`.
    fn vocab_size(&self) -> usize;
    /// Token ids for `text`. Errors on text the tokenizer cannot represent.
    fn encode(&self, text: &str) -> Result<Vec<u32>>;
    /// Text for `ids`. Errors on an id outside the vocabulary.
    fn decode(&self, ids: &[u32]) -> Result<String>;
}

/// One token per Unicode scalar value. The vocabulary is the sorted set of
/// characters seen when it was built, so id order is stable for a given text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharTokenizer {
    chars: Vec<char>,
    ids: HashMap<char, u32>,
}

impl CharTokenizer {
    /// Vocabulary of every distinct character in `text`, sorted by code point.
    pub fn from_text(text: &str) -> Self {
        let mut chars: Vec<char> = text.chars().collect();
        chars.sort_unstable();
        chars.dedup();
        Self::from_chars(chars).expect("deduplicated characters")
    }

    /// Vocabulary from an explicit list (id = position). Errors on duplicates.
    pub fn from_chars(chars: Vec<char>) -> Result<Self> {
        let mut ids = HashMap::with_capacity(chars.len());
        for (i, &c) in chars.iter().enumerate() {
            if ids.insert(c, i as u32).is_some() {
                return Err(FerrumError::InvalidShape {
                    message: format!("CharTokenizer: duplicate character {c:?}"),
                });
            }
        }
        Ok(Self { chars, ids })
    }

    /// The vocabulary, in id order (for saving: `from_chars` restores it).
    pub fn chars(&self) -> &[char] {
        &self.chars
    }
}

impl Tokenizer for CharTokenizer {
    fn vocab_size(&self) -> usize {
        self.chars.len()
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        text.chars()
            .map(|c| {
                self.ids.get(&c).copied().ok_or_else(|| FerrumError::InvalidShape {
                    message: format!("CharTokenizer: character {c:?} is not in the vocabulary"),
                })
            })
            .collect()
    }

    fn decode(&self, ids: &[u32]) -> Result<String> {
        ids.iter()
            .map(|&i| {
                self.chars.get(i as usize).copied().ok_or_else(|| FerrumError::InvalidShape {
                    message: format!("CharTokenizer: id {i} is outside a vocabulary of {}", self.chars.len()),
                })
            })
            .collect()
    }
}

/// Split a token sequence by position: the first `train_fraction` of the
/// tokens (rounded down) train, the rest validate. No shuffling, so the
/// validation text is a contiguous stretch the model never trains on.
pub fn split_by_position(tokens: &[u32], train_fraction: f64) -> (&[u32], &[u32]) {
    let cut = ((tokens.len() as f64) * train_fraction.clamp(0.0, 1.0)) as usize;
    tokens.split_at(cut)
}

/// SplitMix64 (Steele, Lea & Flood 2014): a 64-bit generator with one word of
/// state. Not cryptographic; chosen because it is tiny, fast, passes BigCrush,
/// and is trivial to reproduce exactly in other languages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The full generator state; `from_state` resumes the same stream.
    pub fn state(&self) -> u64 {
        self.state
    }

    pub fn from_state(state: u64) -> Self {
        Self { state }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Integer in `0..n` by multiply-shift (Lemire). The bias is below
    /// `n / 2^64`, which is negligible for window offsets.
    pub fn below(&mut self, n: u64) -> u64 {
        ((self.next_u64() as u128 * n as u128) >> 64) as u64
    }

    /// Uniform float in `[0, 1)` with 53 random bits.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// Random `[batch, seq]` windows of a token sequence for next-token training:
/// each row starts at an independent uniform offset `s`, the input is
/// `tokens[s..s + seq]` and the target `tokens[s + 1..s + seq + 1]`.
///
/// Offsets come from a [`SplitMix64`], drawn row by row, so the batches are
/// fixed by the seed; `rng_state` / `set_rng_state` save and restore the
/// position in the stream.
#[derive(Debug, Clone)]
pub struct WindowSampler {
    tokens: Vec<u32>,
    batch: usize,
    seq: usize,
    rng: SplitMix64,
}

impl WindowSampler {
    pub fn new(tokens: &[u32], batch: usize, seq: usize, seed: u64) -> Result<Self> {
        if batch == 0 || seq == 0 || tokens.len() < seq + 1 {
            return Err(FerrumError::InvalidShape {
                message: format!(
                    "WindowSampler: need batch, seq > 0 and at least seq + 1 = {} tokens, got batch {batch}, \
                     seq {seq}, {} tokens",
                    seq + 1,
                    tokens.len()
                ),
            });
        }
        Ok(Self { tokens: tokens.to_vec(), batch, seq, rng: SplitMix64::new(seed) })
    }

    /// Start offsets of the next batch (advances the generator).
    pub fn next_offsets(&mut self) -> Vec<usize> {
        let n = (self.tokens.len() - self.seq) as u64;
        (0..self.batch).map(|_| self.rng.below(n) as usize).collect()
    }

    /// Next `(inputs, targets)`, both `[batch, seq]` I64 tensors on the CPU.
    pub fn next_batch(&mut self) -> Result<(Tensor, Tensor)> {
        let offsets = self.next_offsets();
        let mut x = Vec::with_capacity(self.batch * self.seq);
        let mut y = Vec::with_capacity(self.batch * self.seq);
        for s in offsets {
            x.extend(self.tokens[s..s + self.seq].iter().map(|&t| t as i64));
            y.extend(self.tokens[s + 1..s + self.seq + 1].iter().map(|&t| t as i64));
        }
        let shape = vec![self.batch, self.seq];
        Ok((Tensor::from_slice(&x, shape.clone(), Device::Cpu)?, Tensor::from_slice(&y, shape, Device::Cpu)?))
    }

    pub fn rng_state(&self) -> u64 {
        self.rng.state()
    }

    pub fn set_rng_state(&mut self, state: u64) {
        self.rng = SplitMix64::from_state(state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\nSpeak, speak.\n";

    #[test]
    fn char_round_trip_is_exact() {
        let tok = CharTokenizer::from_text(SAMPLE);
        let ids = tok.encode(SAMPLE).unwrap();
        assert_eq!(ids.len(), SAMPLE.chars().count());
        assert_eq!(tok.decode(&ids).unwrap(), SAMPLE);
        // Multi-byte characters are one token each.
        let text = "naïve — ünïcödé ✓";
        let tok = CharTokenizer::from_text(text);
        assert_eq!(tok.encode(text).unwrap().len(), text.chars().count());
        assert_eq!(tok.decode(&tok.encode(text).unwrap()).unwrap(), text);
    }

    #[test]
    fn char_vocab_is_sorted_and_restorable() {
        let tok = CharTokenizer::from_text("cabbage\n");
        assert_eq!(tok.chars(), &['\n', 'a', 'b', 'c', 'e', 'g']);
        assert_eq!(tok.encode("bag").unwrap(), vec![2, 1, 5]);
        let back = CharTokenizer::from_chars(tok.chars().to_vec()).unwrap();
        assert_eq!(back, tok);
        assert!(CharTokenizer::from_chars(vec!['a', 'a']).is_err());
    }

    #[test]
    fn unknown_characters_and_ids_are_errors() {
        let tok = CharTokenizer::from_text("abc");
        assert!(tok.encode("abd").is_err());
        assert!(tok.decode(&[0, 3]).is_err());
        assert_eq!(tok.decode(&[]).unwrap(), "");
    }

    #[test]
    fn split_is_positional() {
        let tokens: Vec<u32> = (0..10).collect();
        let (train, val) = split_by_position(&tokens, 0.9);
        assert_eq!(train, &tokens[..9]);
        assert_eq!(val, &tokens[9..]);
    }

    #[test]
    fn splitmix_matches_reference_values() {
        // Reference outputs for seed 1234567 from the published C code.
        let mut r = SplitMix64::new(1234567);
        let got: Vec<u64> = (0..3).map(|_| r.next_u64()).collect();
        assert_eq!(got, vec![6457827717110365317, 3203168211198807973, 9817491932198370423]);
    }

    #[test]
    fn sampler_is_reproducible_and_resumable() {
        let tokens: Vec<u32> = (0..1000).collect();
        let mut a = WindowSampler::new(&tokens, 4, 8, 42).unwrap();
        let mut b = WindowSampler::new(&tokens, 4, 8, 42).unwrap();
        for _ in 0..3 {
            assert_eq!(a.next_offsets(), b.next_offsets());
        }
        // Resume from a saved state.
        let saved = a.rng_state();
        let expected: Vec<Vec<usize>> = (0..3).map(|_| a.next_offsets()).collect();
        let mut c = WindowSampler::new(&tokens, 4, 8, 0).unwrap();
        c.set_rng_state(saved);
        let resumed: Vec<Vec<usize>> = (0..3).map(|_| c.next_offsets()).collect();
        assert_eq!(resumed, expected);
        // A different seed gives different windows.
        let mut d = WindowSampler::new(&tokens, 4, 8, 43).unwrap();
        assert_ne!(d.next_offsets(), WindowSampler::new(&tokens, 4, 8, 42).unwrap().next_offsets());
    }

    #[test]
    fn targets_are_inputs_shifted_by_one() {
        let tokens: Vec<u32> = (0..50).collect();
        let mut s = WindowSampler::new(&tokens, 3, 5, 7).unwrap();
        let (x, y) = s.next_batch().unwrap();
        assert_eq!(x.shape(), &[3, 5]);
        let (x, y) = (x.to_vec::<i64>().unwrap(), y.to_vec::<i64>().unwrap());
        for (a, b) in x.iter().zip(&y) {
            assert_eq!(a + 1, *b);
        }
        for row in x.chunks(5) {
            assert!(row[4] < 49, "window must leave room for its target");
        }
        assert!(WindowSampler::new(&tokens, 1, 50, 0).is_err(), "needs seq + 1 tokens");
    }
}
