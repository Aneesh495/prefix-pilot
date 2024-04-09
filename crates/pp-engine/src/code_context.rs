use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodeLexicalZone {
    TopLevel,
    CommentLine,
    BlockComment,
    StringLiteral,
    MemberAccess,
    ImportPath,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeCursorAnalysis {
    pub zone: CodeLexicalZone,
    pub paren_depth: i32,
    pub brace_depth: i32,
    pub bracket_depth: i32,
    pub receiver_chain: Vec<String>,
    pub current_indent_spaces: usize,
    pub suppress_code_snippets: bool,
}

/// Lightweight incremental lexical analyzer for `InputMode::Code` determining
/// whether the cursor sits inside a string literal, line/block comment, import
/// path, or chained member expression (`receiver.field::method`).
pub fn analyze_code_cursor(left_text: &str) -> CodeCursorAnalysis {
    let mut paren = 0i32;
    let mut brace = 0i32;
    let mut bracket = 0i32;
    let mut in_single = false;
    let mut in_double = false;
    let mut in_line_comment = false;
    let mut in_block_comment = false;
    let mut escaped = false;

    let chars: Vec<char> = left_text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        let next = chars.get(i + 1).copied();

        if in_line_comment {
            if ch == '\n' {
                in_line_comment = false;
            }
            i += 1;
            continue;
        }
        if in_block_comment {
            if ch == '*' && next == Some('/') {
                in_block_comment = false;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if in_single {
            if !escaped && ch == '\'' {
                in_single = false;
            }
            escaped = ch == '\\' && !escaped;
            i += 1;
            continue;
        }
        if in_double {
            if !escaped && ch == '"' {
                in_double = false;
            }
            escaped = ch == '\\' && !escaped;
            i += 1;
            continue;
        }

        if ch == '/' && next == Some('/') {
            in_line_comment = true;
            i += 2;
            continue;
        }
        if ch == '#' {
            in_line_comment = true;
            i += 1;
            continue;
        }
        if ch == '/' && next == Some('*') {
            in_block_comment = true;
            i += 2;
            continue;
        }
        if ch == '"' {
            in_double = true;
            escaped = false;
            i += 1;
            continue;
        }
        if ch == '\'' {
            in_single = true;
            escaped = false;
            i += 1;
            continue;
        }

        match ch {
            '(' => paren += 1,
            ')' => paren -= 1,
            '{' => brace += 1,
            '}' => brace -= 1,
            '[' => bracket += 1,
            ']' => bracket -= 1,
            _ => {}
        }
        i += 1;
    }

    let current_line = left_text.rsplit('\n').next().unwrap_or(left_text);
    let current_indent_spaces = current_line.chars().take_while(|c| *c == ' ').count();
    let trimmed = current_line.trim_start();
    let receiver_chain = extract_receiver_chain(current_line);

    let zone = if in_line_comment {
        CodeLexicalZone::CommentLine
    } else if in_block_comment {
        CodeLexicalZone::BlockComment
    } else if in_single || in_double {
        CodeLexicalZone::StringLiteral
    } else if trimmed.starts_with("use ") || trimmed.starts_with("import ") || trimmed.starts_with("from ") {
        CodeLexicalZone::ImportPath
    } else if !receiver_chain.is_empty() {
        CodeLexicalZone::MemberAccess
    } else {
        CodeLexicalZone::TopLevel
    };

    CodeCursorAnalysis {
        zone,
        paren_depth: paren,
        brace_depth: brace,
        bracket_depth: bracket,
        receiver_chain,
        current_indent_spaces,
        suppress_code_snippets: matches!(zone, CodeLexicalZone::StringLiteral),
    }
}

fn extract_receiver_chain(line: &str) -> Vec<String> {
    let tail: String = line
        .chars()
        .rev()
        .take_while(|c| c.is_alphanumeric() || *c == '_' || *c == '.' || *c == ':')
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    if !tail.contains('.') && !tail.contains("::") {
        return Vec::new();
    }
    tail.split(['.', ':'])
        .filter(|p| !p.is_empty())
        .map(str::to_string)
        .collect()
}
