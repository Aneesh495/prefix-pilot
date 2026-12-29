use pp_trie::{CompactRadixTrie, TrieMatch};
use pp_types::{CasePolicy, InputMode, LanguageTag};
use pp_unicode::{
    analyze_cursor_context, normalize_with_cursor_projection, CursorTokenContext, IncrementalBuffer,
    NormForm,
};
use serde_json::{json, Value};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

const MAX_BYTES: usize = 4096;
const START: &str = "cafe\u{301} 👩‍🔬 🇺🇸 func";
const LEXICON: &[(&str, u64)] = &[
    ("function", 70), ("functional", 40), ("functionality", 28),
    ("functor", 18), ("format", 62), ("formatter", 32),
    ("validate", 61), ("validation", 35), ("validator", 28),
    ("vector", 56), ("vectorize", 24), ("version", 48),
    ("café", 25), ("cafeine", 10), ("iterator", 43),
    ("iterate", 29), ("increment", 26), ("incremental", 20),
    ("render", 46), ("renderer", 31), ("rendering", 17),
    ("sequence", 22), ("selection", 41), ("select", 30),
];

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct Editor {
    buffer: IncrementalBuffer,
    trie: CompactRadixTrie,
}

impl Editor {
    fn context(&mut self) -> CursorTokenContext {
        let coord = self.buffer.cursor_coord();
        analyze_cursor_context(self.buffer.text(), coord.byte, self.buffer.has_selection(),
                               false, InputMode::Code, LanguageTag::English)
    }
    fn suggestions(&mut self) -> (CursorTokenContext, Vec<TrieMatch>) {
        let context = self.context();
        let candidates = if self.buffer.has_selection() {
            vec![]
        } else {
            self.trie.query_prefix(&context.left_prefix, 1000, InputMode::Code,
                                   CasePolicy::CaseInsensitive, 6)
        };
        (context, candidates)
    }
    fn state(&mut self) -> Value {
        let (context, candidates) = self.suggestions();
        let text = self.buffer.text().to_owned();
        let cursor = self.buffer.cursor_coord();
        let count = self.buffer.grapheme_len();
        let selection = self.buffer.selection_grapheme_span();
        let version = self.buffer.version_id();
        let digest = self.buffer.text_sha256();
        let normalized = normalize_with_cursor_projection(&text, cursor.grapheme, NormForm::Nfc);
        let index = self.buffer.offset_index();
        let coordinates = (0..=count).map(|i| index.coord_at_grapheme(i).expect("valid boundary"))
            .collect::<Vec<_>>();
        let clusters = coordinates.windows(2).map(|w| {
            json!({"text": &text[w[0].byte..w[1].byte], "start":w[0], "end":w[1]})
        }).collect::<Vec<_>>();
        json!({"text":text,"cursor":cursor,"selection":selection,"version":version,"sha256":digest,
            "graphemes":count,"bytes":index.byte_len(),"utf16":index.utf16_len(),
            "scalars":index.scalar_len(),"clusters":clusters,"context":context,
            "normalized":normalized,"candidates":candidates,"lexiconSize":self.trie.len()})
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl Editor {
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(constructor))]
    pub fn new() -> Editor {
        let mut trie = CompactRadixTrie::default();
        for &(word, frequency) in LEXICON {
            trie.insert(word, frequency, 1000, InputMode::Code, LanguageTag::English);
        }
        Editor { buffer: IncrementalBuffer::new(START, MAX_BYTES).expect("bounded fixture"), trie }
    }
    pub fn snapshot(&mut self) -> String { self.state().to_string() }
    pub fn reset(&mut self, text: &str) -> Result<String, String> {
        self.buffer = IncrementalBuffer::new(text, MAX_BYTES).map_err(|e| e.to_string())?;
        Ok(self.snapshot())
    }
    pub fn fixture(&mut self) -> String {
        self.buffer = IncrementalBuffer::new(START, MAX_BYTES).expect("bounded fixture");
        self.snapshot()
    }
    pub fn jump(&mut self, grapheme: usize) -> Result<String, String> {
        self.buffer.cursor_jump(grapheme).map_err(|e| e.to_string())?;
        Ok(self.snapshot())
    }
    pub fn snap_utf16(&mut self, offset: usize) -> Result<String, String> {
        let coord = self.buffer.offset_index().snap_utf16_floor(offset);
        self.jump(coord.grapheme)
    }
    pub fn select(&mut self, anchor: usize, focus: usize) -> Result<String, String> {
        self.buffer.set_selection(anchor, focus).map_err(|e| e.to_string())?;
        Ok(self.snapshot())
    }
    pub fn insert(&mut self, text: &str) -> Result<String, String> {
        self.buffer.insert(text).map_err(|e| e.to_string())?;
        Ok(self.snapshot())
    }
    pub fn backspace(&mut self) -> Result<String, String> {
        if self.buffer.cursor_grapheme() != 0 || self.buffer.has_selection() {
            self.buffer.delete(1, 0).map_err(|e| e.to_string())?;
        }
        Ok(self.snapshot())
    }
    pub fn undo(&mut self) -> String { self.buffer.undo(); self.snapshot() }
    pub fn redo(&mut self) -> String { self.buffer.redo(); self.snapshot() }
    pub fn accept(&mut self, surface: &str) -> Result<String, String> {
        let (context, candidates) = self.suggestions();
        if !candidates.iter().any(|candidate| candidate.surface == surface) {
            return Err("Not a current native candidate".to_string());
        }
        let index = self.buffer.offset_index();
        let from = index.snap_byte_floor(context.left_prefix_start_byte);
        let to = index.snap_byte_floor(context.right_suffix_end_byte);
        if from.byte != context.left_prefix_start_byte || to.byte != context.right_suffix_end_byte {
            return Err("Completion would split a grapheme".to_string());
        }
        self.buffer.replace_grapheme_span(from.grapheme, to.grapheme, surface)
            .map_err(|e| e.to_string())?;
        Ok(self.snapshot())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn actual_unicode_native_controls() {
        let mut editor = Editor::new();
        editor.reset("e\u{301}👩‍🔬🇺🇸").unwrap();
        let state = editor.state();
        assert_eq!(state["graphemes"], 3);
        assert_eq!(state["bytes"], 22);
        assert_eq!(state["utf16"], 11);
        editor.snap_utf16(3).unwrap();
        assert_eq!(editor.state()["cursor"]["grapheme"], 1);
        editor.backspace().unwrap();
        assert_eq!(editor.buffer.text(), "👩‍🔬🇺🇸");
        editor.undo();
        assert_eq!(editor.buffer.text(), "e\u{301}👩‍🔬🇺🇸");
        editor.redo();
        assert_eq!(editor.buffer.text(), "👩‍🔬🇺🇸");
    }
    #[test]
    fn current_native_completion_is_bounded_and_reversible() {
        let mut editor = Editor::new();
        editor.reset("function").unwrap();
        editor.jump(4).unwrap();
        let state = editor.state();
        assert_eq!(state["context"]["left_prefix"],"func");
        assert_eq!(state["context"]["right_suffix"],"tion");
        assert!(state["candidates"].as_array().unwrap().iter().any(|v|v["surface"]=="functional"));
        editor.accept("functional").unwrap();
        assert_eq!(editor.buffer.text(),"functional");
        editor.undo();
        assert_eq!(editor.buffer.text(),"function");
        assert!(editor.accept("not-in-lexicon").is_err());
        editor.select(0,4).unwrap();
        assert!(editor.state()["candidates"].as_array().unwrap().is_empty());
        editor.insert("test").unwrap();
        assert_eq!(editor.buffer.text(),"testtion");
        assert!(editor.reset(&"x".repeat(MAX_BYTES + 1)).is_err());
        assert_eq!(editor.buffer.text(),"testtion");
    }
}
