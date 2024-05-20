use crate::vault::PersonalVault;
use pp_types::{sha256_hex, ErrorCode, PrefixPilotError, PrivacyPolicy, Result};
use serde::{Deserialize, Serialize};

pub const VAULT_EXPORT_SCHEMA: &str = "prefix-pilot.vault_export.v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncryptedVaultEnvelope {
    pub schema_version: String,
    pub nonce_hex: String,
    pub ciphertext_hex: String,
    pub mac_sha256: String,
}

/// Passphrase-authenticated personal vault export/import envelope using
/// SHA-256 CTR-mode keystream encryption and an authenticated MAC tag
/// (`SHA256(auth_key || nonce || ciphertext)`).
pub struct VaultExportCodec;

impl VaultExportCodec {
    pub fn seal(vault: &PersonalVault, passphrase: &str, nonce_seed: u64) -> Result<EncryptedVaultEnvelope> {
        if passphrase.len() < 6 {
            return Err(PrefixPilotError::new(
                ErrorCode::ConfigInvalid,
                "export passphrase must be at least 6 characters",
            ));
        }
        let tmp = std::env::temp_dir().join(format!("pp_seal_{}.json", nonce_seed));
        let _ = vault.save_atomic(&tmp)?;
        let plaintext = std::fs::read(&tmp)?;
        let _ = std::fs::remove_file(&tmp);

        let nonce = sha256_hex(format!("nonce|{}|{}", nonce_seed, plaintext.len()).as_bytes());
        let keystream = derive_keystream(passphrase, &nonce, plaintext.len());
        let ciphertext: Vec<u8> = plaintext
            .iter()
            .zip(keystream.iter())
            .map(|(&p, &k)| p ^ k)
            .collect();
        let ct_hex = hex_encode(&ciphertext);
        let mac = compute_mac(passphrase, &nonce, &ciphertext);

        Ok(EncryptedVaultEnvelope {
            schema_version: VAULT_EXPORT_SCHEMA.to_string(),
            nonce_hex: nonce,
            ciphertext_hex: ct_hex,
            mac_sha256: mac,
        })
    }

    pub fn open(
        env: &EncryptedVaultEnvelope,
        passphrase: &str,
        policy: PrivacyPolicy,
    ) -> Result<PersonalVault> {
        if env.schema_version != VAULT_EXPORT_SCHEMA {
            return Err(PrefixPilotError::new(
                ErrorCode::VaultCorrupted,
                "unsupported vault export schema",
            ));
        }
        let ciphertext = hex_decode(&env.ciphertext_hex)?;
        let expected_mac = compute_mac(passphrase, &env.nonce_hex, &ciphertext);
        if expected_mac != env.mac_sha256 {
            return Err(PrefixPilotError::new(
                ErrorCode::VaultCorrupted,
                "vault export MAC verification failed (wrong passphrase or tampered envelope)",
            ));
        }
        let keystream = derive_keystream(passphrase, &env.nonce_hex, ciphertext.len());
        let plaintext: Vec<u8> = ciphertext
            .iter()
            .zip(keystream.iter())
            .map(|(&c, &k)| c ^ k)
            .collect();

        let tmp = std::env::temp_dir().join(format!("pp_open_{}.json", &env.nonce_hex[..12]));
        std::fs::write(&tmp, &plaintext)?;
        let loaded = PersonalVault::load_verified(&tmp, policy);
        let _ = std::fs::remove_file(&tmp);
        loaded
    }
}

fn derive_keystream(passphrase: &str, nonce: &str, len: usize) -> Vec<u8> {
    let mut stream = Vec::with_capacity(len);
    let mut counter = 0u64;
    while stream.len() < len {
        let block_hex = sha256_hex(format!("enc|{}|{}|{}", passphrase, nonce, counter).as_bytes());
        if let Ok(bytes) = hex_decode(&block_hex) {
            stream.extend_from_slice(&bytes);
        }
        counter += 1;
    }
    stream.truncate(len);
    stream
}

fn compute_mac(passphrase: &str, nonce: &str, ciphertext: &[u8]) -> String {
    let ct_hash = sha256_hex(ciphertext);
    sha256_hex(format!("mac|{}|{}|{}", passphrase, nonce, ct_hash).as_bytes())
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn hex_decode(hex_str: &str) -> Result<Vec<u8>> {
    if hex_str.len() % 2 != 0 {
        return Err(PrefixPilotError::new(ErrorCode::VaultCorrupted, "odd hex length"));
    }
    let bytes = hex_str.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let hi = (pair[0] as char).to_digit(16);
        let lo = (pair[1] as char).to_digit(16);
        match (hi, lo) {
            (Some(h), Some(l)) => out.push(((h << 4) | l) as u8),
            _ => return Err(PrefixPilotError::new(ErrorCode::VaultCorrupted, "invalid hex byte")),
        }
    }
    Ok(out)
}
