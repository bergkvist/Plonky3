use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use p3_field::{ExtensionField, Field, PrimeField, PrimeField32};
use p3_symmetric::{CryptographicPermutation, Hash};
use serde::{Deserialize, Serialize};

use crate::{CanObserve, CanSample, CanSampleBits, FieldChallenger};

/// Duplex challenger with a `PF` sponge and challenges in `F`.
///
/// Absorb scalars as little-endian power-of-two digits and hashes as native
/// words. Squeeze little-endian base-`|F|` digits, consumed last digit first.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound(serialize = "[PF; WIDTH]: Serialize, P: Serialize"))]
#[serde(bound(deserialize = "[PF; WIDTH]: Deserialize<'de>, P: Deserialize<'de>"))]
pub struct MultiField32Challenger<F, PF, P, const WIDTH: usize, const RATE: usize>
where
    F: PrimeField32,
    PF: Field,
    P: CryptographicPermutation<[PF; WIDTH]>,
{
    pub sponge_state: [PF; WIDTH],
    pub input_buffer: Vec<F>,
    pub output_buffer: Vec<F>,
    pub permutation: P,
    /// Number of scalars packed into each rate word.
    pub num_duplex_elms: usize,
    /// Number of challenge digits retained from each rate word.
    pub num_f_elms: usize,
}

impl<F, PF, P, const WIDTH: usize, const RATE: usize> MultiField32Challenger<F, PF, P, WIDTH, RATE>
where
    F: PrimeField32,
    PF: Field,
    P: CryptographicPermutation<[PF; WIDTH]>,
{
    const RADIX_BITS: u32 = u32::BITS - (F::ORDER_U32 - 1).leading_zeros();

    pub fn new(permutation: P) -> Result<Self, String> {
        if RATE == 0 || RATE >= WIDTH {
            return Err(String::from("need a nonempty rate and a capacity slot"));
        }
        let order = PF::order();
        if F::order() >= order {
            return Err(String::from("F::order() must be less than PF::order()"));
        }

        // Count digits using the largest possible packed value, including
        // the high digit, so the encoding never wraps in PF.
        let mut max_packed = F::order() - 1u32;
        let mut num_duplex_elms = 0;
        while max_packed < order {
            num_duplex_elms += 1;
            max_packed = (max_packed << Self::RADIX_BITS) + (F::ORDER_U32 - 1);
        }
        if num_duplex_elms > u8::MAX as usize / RATE {
            return Err(String::from("absorb length tag must fit in a u8"));
        }

        // Retain k digits only when |F|^(k+1) < |PF|, as in Plonky3.
        let mut power = F::order() * F::ORDER_U32;
        let mut num_f_elms = 0;
        while power < order {
            num_f_elms += 1;
            power *= F::ORDER_U32;
        }
        if num_f_elms == 0 {
            return Err(String::from(
                "sponge field too small to squeeze a challenge",
            ));
        }
        Ok(Self {
            sponge_state: [PF::default(); WIDTH],
            input_buffer: vec![],
            output_buffer: vec![],
            permutation,
            num_duplex_elms,
            num_f_elms,
        })
    }
}

impl<F, PF, P, const WIDTH: usize, const RATE: usize> MultiField32Challenger<F, PF, P, WIDTH, RATE>
where
    F: PrimeField32,
    PF: PrimeField,
    P: CryptographicPermutation<[PF; WIDTH]>,
{
    /// Pack the pending scalars and optionally reserve a zero digit for a grinding witness.
    fn packed_state(&self, reserve_witness: bool) -> [PF; WIDTH] {
        let count = self.input_buffer.len() + usize::from(reserve_witness);
        assert!(count <= self.num_duplex_elms * RATE);
        let mut state = self.sponge_state;
        // A squeeze with no pending input permutes the entire current state.
        if count == 0 {
            return state;
        }
        let radix = PF::from_canonical_u64(1u64 << Self::RADIX_BITS);
        state[..RATE].fill(PF::zero());
        for (i, chunk) in self.input_buffer.chunks(self.num_duplex_elms).enumerate() {
            state[i] = chunk.iter().rev().fold(PF::zero(), |acc, digit| {
                acc * radix + PF::from_canonical_u32(digit.as_canonical_u32())
            });
        }
        state[RATE] +=
            PF::from_canonical_u8(count.try_into().expect("absorb length must fit in a u8"));
        state
    }

    fn duplexing(&mut self) {
        self.sponge_state = self.packed_state(false);
        self.input_buffer.clear();
        self.permute();
    }

    /// Prepare the candidate-independent part of observe(witness) + sample_bits(bits).
    pub(crate) fn pow_check_fn(&self, bits: usize) -> impl Fn(&F) -> bool + Sync + '_ {
        let base = self.packed_state(true);
        let slot = self.input_buffer.len() / self.num_duplex_elms;
        let position = self.input_buffer.len() % self.num_duplex_elms;
        let weight = PF::from_canonical_u64(1u64 << Self::RADIX_BITS).exp_u64(position as u64);
        // sample() pops the highest retained digit of the last rate word.
        let divisor = F::order().pow((self.num_f_elms - 1) as u32);
        let mask = (1u32 << bits) - 1;
        move |witness| {
            let mut state = base;
            state[slot] += weight * PF::from_canonical_u32(witness.as_canonical_u32());
            self.permutation.permute_mut(&mut state);
            let value = state[RATE - 1].as_canonical_biguint() / &divisor;
            let digit = (value % F::ORDER_U32).iter_u32_digits().next().unwrap_or(0);
            digit & mask == 0
        }
    }

    fn permute(&mut self) {
        self.permutation.permute_mut(&mut self.sponge_state);

        // Keep the expanded output buffer in the format used by the GPU.
        self.output_buffer.clear();
        for word in &self.sponge_state[..RATE] {
            let mut value = word.as_canonical_biguint();
            for _ in 0..self.num_f_elms {
                let digit = (&value % F::ORDER_U32)
                    .iter_u32_digits()
                    .next()
                    .unwrap_or(0);
                self.output_buffer.push(F::from_canonical_u32(digit));
                value /= F::ORDER_U32;
            }
        }
    }
}

impl<F, PF, P, const WIDTH: usize, const RATE: usize> FieldChallenger<F>
    for MultiField32Challenger<F, PF, P, WIDTH, RATE>
where
    F: PrimeField32,
    PF: PrimeField,
    P: CryptographicPermutation<[PF; WIDTH]>,
{
}

impl<F, PF, P, const WIDTH: usize, const RATE: usize> CanObserve<F>
    for MultiField32Challenger<F, PF, P, WIDTH, RATE>
where
    F: PrimeField32,
    PF: PrimeField,
    P: CryptographicPermutation<[PF; WIDTH]>,
{
    fn observe(&mut self, value: F) {
        // Any buffered output is now invalid.
        self.output_buffer.clear();

        self.input_buffer.push(value);

        if self.input_buffer.len() == self.num_duplex_elms * RATE {
            self.duplexing();
        }
    }
}

impl<F, PF, const N: usize, P, const WIDTH: usize, const RATE: usize> CanObserve<[F; N]>
    for MultiField32Challenger<F, PF, P, WIDTH, RATE>
where
    F: PrimeField32,
    PF: PrimeField,
    P: CryptographicPermutation<[PF; WIDTH]>,
{
    fn observe(&mut self, values: [F; N]) {
        for value in values {
            self.observe(value);
        }
    }
}

impl<F, PF, const N: usize, P, const WIDTH: usize, const RATE: usize> CanObserve<Hash<F, PF, N>>
    for MultiField32Challenger<F, PF, P, WIDTH, RATE>
where
    F: PrimeField32,
    PF: PrimeField,
    P: CryptographicPermutation<[PF; WIDTH]>,
{
    fn observe(&mut self, values: Hash<F, PF, N>) {
        self.output_buffer.clear();
        if !self.input_buffer.is_empty() {
            self.duplexing();
        }
        for chunk in values.as_ref().chunks(RATE) {
            self.sponge_state[..chunk.len()].copy_from_slice(chunk);
            self.sponge_state[chunk.len()..RATE].fill(PF::zero());
            // RATE fits the same byte-sized length tag as a scalar batch.
            self.sponge_state[RATE] += PF::from_canonical_usize(chunk.len());
            self.permute();
        }
    }
}

// for TrivialPcs
impl<F, PF, P, const WIDTH: usize, const RATE: usize> CanObserve<Vec<Vec<F>>>
    for MultiField32Challenger<F, PF, P, WIDTH, RATE>
where
    F: PrimeField32,
    PF: PrimeField,
    P: CryptographicPermutation<[PF; WIDTH]>,
{
    fn observe(&mut self, valuess: Vec<Vec<F>>) {
        for values in valuess {
            for value in values {
                self.observe(value);
            }
        }
    }
}

impl<F, EF, PF, P, const WIDTH: usize, const RATE: usize> CanSample<EF>
    for MultiField32Challenger<F, PF, P, WIDTH, RATE>
where
    F: PrimeField32,
    EF: ExtensionField<F>,
    PF: PrimeField,
    P: CryptographicPermutation<[PF; WIDTH]>,
{
    fn sample(&mut self) -> EF {
        EF::from_base_fn(|_| {
            // If we have buffered inputs, we must perform a duplexing so that the challenge will
            // reflect them. Or if we've run out of outputs, we must perform a duplexing to get more.
            if !self.input_buffer.is_empty() || self.output_buffer.is_empty() {
                self.duplexing();
            }

            self.output_buffer
                .pop()
                .expect("Output buffer should be non-empty")
        })
    }
}

impl<F, PF, P, const WIDTH: usize, const RATE: usize> CanSampleBits<usize>
    for MultiField32Challenger<F, PF, P, WIDTH, RATE>
where
    F: PrimeField32,
    PF: PrimeField,
    P: CryptographicPermutation<[PF; WIDTH]>,
{
    fn sample_bits(&mut self, bits: usize) -> usize {
        assert!(bits < usize::BITS as usize);
        assert!((1u64 << bits) < F::ORDER_U64);
        let rand_f: F = self.sample();
        let rand_usize = rand_f.as_canonical_u64() as usize;
        rand_usize & ((1 << bits) - 1)
    }
}

#[cfg(test)]
mod tests {
    use p3_field::{AbstractField, PrimeField64};
    use p3_goldilocks::Goldilocks as PF;
    use p3_koala_bear::KoalaBear as F;
    use p3_symmetric::Permutation;

    use super::*;
    use crate::GrindingChallenger;

    #[derive(Clone)]
    struct Rotate;

    impl<const W: usize> Permutation<[PF; W]> for Rotate {
        fn permute_mut(&self, state: &mut [PF; W]) {
            state.rotate_left(1);
        }
    }
    impl<const W: usize> CryptographicPermutation<[PF; W]> for Rotate {}

    type Challenger = MultiField32Challenger<F, PF, Rotate, 3, 2>;

    #[test]
    fn packed_absorb_native_hash_and_empty_squeeze() {
        let mut c = Challenger::new(Rotate).unwrap();
        assert_eq!((c.num_duplex_elms, c.num_f_elms), (2, 1));
        c.observe([F::two(), F::one(), F::neg_one(), F::zero()]);
        let packed = PF::from_canonical_u64(2 + (1 << 31));
        let four = PF::from_canonical_u32(4);
        assert_eq!(
            c.sponge_state,
            [PF::from_canonical_u32(F::ORDER_U32 - 1), four, packed]
        );
        assert_eq!(CanSample::<F>::sample(&mut c), F::from_canonical_u32(4));

        // A pending scalar is flushed before the two native hash blocks.
        c.observe(F::one());
        c.observe(Hash::from([PF::neg_one(), PF::two(), PF::neg_one()]));
        assert_eq!(c.sponge_state, [PF::zero(), PF::zero(), PF::neg_one()]);
        assert_eq!(
            CanSample::<F>::sample_array::<2>(&mut c),
            [F::zero(), F::zero()]
        );
        let next: F = c.sample();
        assert_eq!(next, F::from_wrapped_u64(PF::ORDER_U64 - 1));
    }

    #[test]
    fn partial_batches_clear_unused_words_and_tag_scalar_count() {
        let mut c = Challenger::new(Rotate).unwrap();
        c.sponge_state = [PF::one(); 3];
        c.observe([F::one(), F::zero()]);
        c.duplexing();
        assert_eq!(
            c.sponge_state,
            [PF::zero(), PF::from_canonical_u32(3), PF::one()]
        );
        c.observe(F::two());
        let before = c.clone();
        assert_eq!(c.grind(0), F::zero());
        assert!(c.check_witness(0, F::one()));
        assert_eq!(c.input_buffer, before.input_buffer);
        assert_eq!(c.sponge_state, before.sponge_state);
    }

    #[test]
    fn grinding_matches_direct_sampling_at_each_packing_position() {
        #[derive(Clone)]
        struct Mix;
        impl Permutation<[PF; 3]> for Mix {
            fn permute_mut(&self, state: &mut [PF; 3]) {
                state[1] += state[0] + state[2];
            }
        }
        impl CryptographicPermutation<[PF; 3]> for Mix {}

        let mut c = MultiField32Challenger::<F, PF, _, 3, 2>::new(Mix).unwrap();
        for i in 0..4 {
            for candidate in [F::zero(), F::one(), F::neg_one()] {
                assert_eq!(
                    c.pow_check_fn(3)(&candidate),
                    c.clone().check_witness(3, candidate)
                );
            }
            c.observe(F::from_canonical_u32(i));
        }
    }

    #[test]
    fn invalid_parameters_are_rejected() {
        assert!(MultiField32Challenger::<F, PF, _, 2, 2>::new(Rotate).is_err());
        assert!(MultiField32Challenger::<F, PF, _, 2, 0>::new(Rotate).is_err());
        assert!(MultiField32Challenger::<F, PF, _, 129, 128>::new(Rotate).is_err());
    }
}
