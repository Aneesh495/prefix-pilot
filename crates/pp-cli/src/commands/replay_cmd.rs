use pp_types::Result;
use pp_unicode::{diff_grapheme_texts, diff_to_trace_payloads};
use std::fs;
use std::path::Path;

pub fn execute_diff_docs(old_path: &Path, new_path: &Path) -> Result<()> {
    let old_text = fs::read_to_string(old_path)?;
    let new_text = fs::read_to_string(new_path)?;
    let ops = diff_grapheme_texts(&old_text, &new_text);
    let payloads = diff_to_trace_payloads(&ops);
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "diff_ops": ops,
            "trace_payloads": payloads,
        }))?
    );
    Ok(())
}
