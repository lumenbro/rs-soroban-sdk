//! BN254 (alt-bn128) elliptic curve operations for Soroban.
//!
//! This module provides access to the BN254 host functions added in Protocol 25.
//! BN254 is the curve used by Ethereum's precompiles and is well-suited for
//! Groth16 zkSNARK verification with Poseidon hashing.
//!
//! # Example: Groth16 Verification
//! ```ignore
//! let bn254 = env.crypto().bn254();
//!
//! // Compute vk_x = IC[0] + commitment * IC[1]
//! let ic1_scaled = bn254.g1_mul(&vk.ic_1, &commitment_scalar);
//! let vk_x = bn254.g1_add(&vk.ic_0, &ic1_scaled);
//!
//! // Pairing check: e(-A, B) * e(alpha, beta) * e(vk_x, gamma) * e(C, delta) == 1
//! let valid = bn254.pairing_check(&g1_points, &g2_points);
//! ```

use crate::{
    env::internal::{self, BytesObject, U256Val},
    unwrap::UnwrapInfallible,
    Bytes, BytesN, Env, Vec, U256,
};

/// BN254 G1 point serialized size: 64 bytes (2 x 32-byte coordinates)
pub const G1_SERIALIZED_SIZE: usize = 64;

/// BN254 G2 point serialized size: 128 bytes (4 x 32-byte coordinates)
pub const G2_SERIALIZED_SIZE: usize = 128;

/// BN254 scalar field element size: 32 bytes
pub const FR_SIZE: usize = 32;

/// BN254 G1 affine point.
///
/// Encoded as 64 bytes: two 32-byte big-endian coordinates (x, y).
/// The point at infinity is represented as 64 zero bytes.
#[derive(Clone)]
pub struct G1Affine {
    env: Env,
    obj: BytesObject,
}

impl G1Affine {
    /// Create a G1 point from 64 bytes (x || y coordinates).
    pub fn from_bytes(bytes: BytesN<G1_SERIALIZED_SIZE>) -> Self {
        Self {
            env: bytes.env().clone(),
            obj: bytes.to_object(),
        }
    }

    /// Get the raw bytes of this point.
    pub fn to_bytes(&self) -> BytesN<G1_SERIALIZED_SIZE> {
        unsafe { BytesN::unchecked_new(self.env.clone(), self.obj.clone()) }
    }

    /// Get the environment.
    pub fn env(&self) -> &Env {
        &self.env
    }

    pub(crate) fn to_object(&self) -> BytesObject {
        self.obj.clone()
    }

    pub(crate) unsafe fn from_object(env: Env, obj: BytesObject) -> Self {
        Self { env, obj }
    }
}

/// BN254 G2 affine point.
///
/// Encoded as 128 bytes: four 32-byte big-endian coordinates.
/// G2 is defined over Fp2, so each coordinate is a pair of field elements.
/// Format: be_bytes(X) || be_bytes(Y) where X, Y are Fp2 elements.
/// Fp2 encoding: be_bytes(c1) || be_bytes(c0) (c0 real, c1 imaginary, 32 bytes each).
#[derive(Clone)]
pub struct G2Affine {
    env: Env,
    obj: BytesObject,
}

impl G2Affine {
    /// Create a G2 point from 128 bytes.
    pub fn from_bytes(bytes: BytesN<G2_SERIALIZED_SIZE>) -> Self {
        Self {
            env: bytes.env().clone(),
            obj: bytes.to_object(),
        }
    }

    /// Get the raw bytes of this point.
    pub fn to_bytes(&self) -> BytesN<G2_SERIALIZED_SIZE> {
        unsafe { BytesN::unchecked_new(self.env.clone(), self.obj.clone()) }
    }

    /// Get the environment.
    pub fn env(&self) -> &Env {
        &self.env
    }

    pub(crate) fn to_object(&self) -> BytesObject {
        self.obj.clone()
    }

    pub(crate) unsafe fn from_object(env: Env, obj: BytesObject) -> Self {
        Self { env, obj }
    }
}

/// BN254 scalar field element (Fr).
///
/// A 256-bit integer modulo the BN254 scalar field order r.
/// Encoded as 32 bytes, big-endian.
#[derive(Clone)]
pub struct Fr(U256);

impl Fr {
    /// Create a scalar from U256.
    pub fn from_u256(value: U256) -> Self {
        Self(value)
    }

    /// Get as U256.
    pub fn to_u256(&self) -> U256 {
        self.0.clone()
    }

    /// Get reference to U256.
    pub fn as_u256(&self) -> &U256 {
        &self.0
    }

    /// Create from 32 bytes (big-endian).
    pub fn from_bytes(bytes: BytesN<FR_SIZE>) -> Self {
        Self(U256::from_be_bytes(bytes.env(), bytes.as_ref()))
    }

    /// Get as bytes (big-endian).
    pub fn to_bytes(&self) -> BytesN<FR_SIZE> {
        self.0.to_be_bytes().try_into().unwrap()
    }

    /// Get the environment.
    pub fn env(&self) -> &Env {
        self.0.env()
    }
}

impl From<U256> for Fr {
    fn from(value: U256) -> Self {
        Self(value)
    }
}

impl From<&Fr> for U256Val {
    fn from(value: &Fr) -> Self {
        value.as_u256().into()
    }
}

/// BN254 cryptographic operations.
///
/// Provides access to Protocol 25 host functions for BN254 curve operations,
/// enabling efficient Groth16 zkSNARK verification on Soroban.
pub struct Bn254 {
    env: Env,
}

impl Bn254 {
    pub(crate) fn new(env: &Env) -> Self {
        Self { env: env.clone() }
    }

    /// Returns the environment.
    pub fn env(&self) -> &Env {
        &self.env
    }

    /// G1 point addition.
    ///
    /// Computes p0 + p1 on the BN254 G1 curve.
    pub fn g1_add(&self, p0: &G1Affine, p1: &G1Affine) -> G1Affine {
        let env = &self.env;
        let result = internal::Env::bn254_g1_add(env, p0.to_object(), p1.to_object())
            .unwrap_infallible();
        unsafe { G1Affine::from_object(env.clone(), result) }
    }

    /// G1 scalar multiplication.
    ///
    /// Computes scalar * p on the BN254 G1 curve.
    pub fn g1_mul(&self, p: &G1Affine, scalar: &Fr) -> G1Affine {
        let env = &self.env;
        let result = internal::Env::bn254_g1_mul(env, p.to_object(), scalar.into())
            .unwrap_infallible();
        unsafe { G1Affine::from_object(env.clone(), result) }
    }

    /// G1 negation.
    ///
    /// Computes -p by negating the y-coordinate.
    /// BN254 base field prime p = 21888242871839275222246405745257275088696311157297823662689037894645226208583
    pub fn g1_neg(&self, p: &G1Affine) -> G1Affine {
        let env = &self.env;
        let bytes = p.to_bytes();
        let arr = bytes.to_array();

        // BN254 base field prime
        let field_p: [u8; 32] = [
            0x30, 0x64, 0x4e, 0x72, 0xe1, 0x31, 0xa0, 0x29,
            0xb8, 0x50, 0x45, 0xb6, 0x81, 0x81, 0x58, 0x5d,
            0x97, 0x81, 0x6a, 0x91, 0x68, 0x71, 0xca, 0x8d,
            0x3c, 0x20, 0x8c, 0x16, 0xd8, 0x7c, 0xfd, 0x47,
        ];

        // Extract y (bytes 32-63)
        let mut y = [0u8; 32];
        y.copy_from_slice(&arr[32..64]);

        // Check if y is zero
        let mut is_zero = true;
        for &b in y.iter() {
            if b != 0 {
                is_zero = false;
                break;
            }
        }

        let neg_y = if is_zero {
            y
        } else {
            // Compute p - y
            let mut result = [0u8; 32];
            let mut borrow: u16 = 0;
            for i in (0..32).rev() {
                let p_val = field_p[i] as u16;
                let y_val = y[i] as u16 + borrow;
                if p_val >= y_val {
                    result[i] = (p_val - y_val) as u8;
                    borrow = 0;
                } else {
                    result[i] = (256 + p_val - y_val) as u8;
                    borrow = 1;
                }
            }
            result
        };

        // Reconstruct point: x || (-y)
        let mut out = [0u8; 64];
        out[..32].copy_from_slice(&arr[..32]);
        out[32..].copy_from_slice(&neg_y);

        G1Affine::from_bytes(BytesN::from_array(env, &out))
    }

    /// Multi-pairing check.
    ///
    /// Verifies that the product of pairings equals the identity:
    /// e(vp1[0], vp2[0]) * e(vp1[1], vp2[1]) * ... * e(vp1[n], vp2[n]) == 1
    ///
    /// This is the core operation for Groth16 proof verification.
    ///
    /// # Arguments
    /// * `vp1` - Slice of G1 points (as BytesN<64>)
    /// * `vp2` - Slice of G2 points (as BytesN<128>)
    ///
    /// # Returns
    /// `true` if the pairing equation holds, `false` otherwise.
    pub fn pairing_check(
        &self,
        vp1: &[BytesN<G1_SERIALIZED_SIZE>],
        vp2: &[BytesN<G2_SERIALIZED_SIZE>],
    ) -> bool {
        let env = &self.env;

        // Convert to Vec<Bytes>
        let mut g1_vec: Vec<Bytes> = Vec::new(env);
        for p in vp1 {
            g1_vec.push_back(Bytes::from_slice(env, p.to_array().as_slice()));
        }

        let mut g2_vec: Vec<Bytes> = Vec::new(env);
        for p in vp2 {
            g2_vec.push_back(Bytes::from_slice(env, p.to_array().as_slice()));
        }

        internal::Env::bn254_multi_pairing_check(env, g1_vec.to_object(), g2_vec.to_object())
            .unwrap_infallible()
            .into()
    }
}
