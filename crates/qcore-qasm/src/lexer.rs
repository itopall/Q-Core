//! Tokenizer for the supported OpenQASM 3 subset.

use crate::ParseError;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Tok {
    Ident(String),
    Num(f64),
    Str(String),
    /// Physical qubit `$n`.
    Physical(usize),
    /// One of `; , ( ) [ ] { } -> = + - * / @ : ! ~ & | ^ < > == != <= >= << >> && ||`.
    Sym(&'static str),
    Eof,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Token {
    pub tok: Tok,
    pub line: usize,
    pub col: usize,
    /// The exact value of an integer literal (decimal, `0x` or `0b`) that fits a `u64`;
    /// `Tok::Num` carries the same number as an `f64`.
    pub int: Option<u64>,
    /// True for a number written without a `.` or an exponent (an integer literal,
    /// whether or not it fits `int`).
    pub integer: bool,
}

const SYMBOLS: &[&str] = &[
    "->", "==", "!=", "<=", ">=", "<<", ">>", "&&", "||", "!", "~", "&", "|", "^", "<", ">", ";",
    ",", "(", ")", "[", "]", "{", "}", "=", "+", "-", "*", "/", "@", ":",
];

pub(crate) fn lex(src: &str) -> Result<Vec<Token>, ParseError> {
    let chars: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let (mut i, mut line, mut col) = (0usize, 1usize, 1usize);

    // Advances over `n` characters, tracking line and column.
    let advance = |i: &mut usize, line: &mut usize, col: &mut usize, n: usize| {
        for _ in 0..n {
            if chars[*i] == '\n' {
                *line += 1;
                *col = 1;
            } else {
                *col += 1;
            }
            *i += 1;
        }
    };

    while i < chars.len() {
        let c = chars[i];
        let (tl, tc) = (line, col);
        if c.is_whitespace() {
            advance(&mut i, &mut line, &mut col, 1);
        } else if c == '/' && chars.get(i + 1) == Some(&'/') {
            while i < chars.len() && chars[i] != '\n' {
                advance(&mut i, &mut line, &mut col, 1);
            }
        } else if c == '/' && chars.get(i + 1) == Some(&'*') {
            advance(&mut i, &mut line, &mut col, 2);
            loop {
                if i + 1 >= chars.len() {
                    return Err(ParseError::new(tl, tc, "unterminated block comment"));
                }
                if chars[i] == '*' && chars[i + 1] == '/' {
                    advance(&mut i, &mut line, &mut col, 2);
                    break;
                }
                advance(&mut i, &mut line, &mut col, 1);
            }
        } else if c == '"' {
            let start = i + 1;
            let mut end = start;
            while end < chars.len() && chars[end] != '"' && chars[end] != '\n' {
                end += 1;
            }
            if chars.get(end) != Some(&'"') {
                return Err(ParseError::new(tl, tc, "unterminated string"));
            }
            let s: String = chars[start..end].iter().collect();
            let n = end + 1 - i;
            advance(&mut i, &mut line, &mut col, n);
            out.push(Token {
                tok: Tok::Str(s),
                line: tl,
                col: tc,
                int: None,
                integer: false,
            });
        } else if c == '0'
            && matches!(chars.get(i + 1), Some('x' | 'X' | 'b' | 'B'))
            && chars.get(i + 2).is_some_and(|d| {
                d.is_digit(if matches!(chars[i + 1], 'x' | 'X') {
                    16
                } else {
                    2
                })
            })
        {
            let radix = if matches!(chars[i + 1], 'x' | 'X') {
                16
            } else {
                2
            };
            let mut end = i + 2;
            while end < chars.len() && chars[end].is_digit(radix) {
                end += 1;
            }
            let digits: String = chars[i + 2..end].iter().collect();
            let int = u64::from_str_radix(&digits, radix).ok();
            let value = digits.chars().fold(0.0, |v, d| {
                v * f64::from(radix) + f64::from(d.to_digit(radix).unwrap_or(0))
            });
            let n = end - i;
            advance(&mut i, &mut line, &mut col, n);
            out.push(Token {
                tok: Tok::Num(value),
                line: tl,
                col: tc,
                int,
                integer: true,
            });
        } else if c.is_ascii_digit()
            || (c == '.' && chars.get(i + 1).is_some_and(char::is_ascii_digit))
        {
            let start = i;
            let mut end = i;
            while end < chars.len() && (chars[end].is_ascii_digit() || chars[end] == '.') {
                end += 1;
            }
            if end < chars.len() && (chars[end] == 'e' || chars[end] == 'E') {
                let mut k = end + 1;
                if k < chars.len() && (chars[k] == '+' || chars[k] == '-') {
                    k += 1;
                }
                if k < chars.len() && chars[k].is_ascii_digit() {
                    end = k;
                    while end < chars.len() && chars[end].is_ascii_digit() {
                        end += 1;
                    }
                }
            }
            let text: String = chars[start..end].iter().collect();
            let value: f64 = text
                .parse()
                .map_err(|_| ParseError::new(tl, tc, format!("invalid number `{text}`")))?;
            let integer = text.chars().all(|d| d.is_ascii_digit());
            let int = if integer {
                text.parse::<u64>().ok()
            } else {
                None
            };
            advance(&mut i, &mut line, &mut col, end - start);
            out.push(Token {
                tok: Tok::Num(value),
                line: tl,
                col: tc,
                int,
                integer,
            });
        } else if c.is_alphabetic() || c == '_' {
            let start = i;
            let mut end = i;
            while end < chars.len() && (chars[end].is_alphanumeric() || chars[end] == '_') {
                end += 1;
            }
            let ident: String = chars[start..end].iter().collect();
            advance(&mut i, &mut line, &mut col, end - start);
            out.push(Token {
                tok: Tok::Ident(ident),
                line: tl,
                col: tc,
                int: None,
                integer: false,
            });
        } else if c == '$' {
            let start = i + 1;
            let mut end = start;
            while end < chars.len() && chars[end].is_ascii_digit() {
                end += 1;
            }
            let digits: String = chars[start..end].iter().collect();
            let index: usize = digits
                .parse()
                .map_err(|_| ParseError::new(tl, tc, "expected a physical qubit `$<index>`"))?;
            let n = end - i;
            advance(&mut i, &mut line, &mut col, n);
            out.push(Token {
                tok: Tok::Physical(index),
                line: tl,
                col: tc,
                int: None,
                integer: false,
            });
        } else {
            let rest: String = chars[i..chars.len().min(i + 2)].iter().collect();
            let sym = SYMBOLS
                .iter()
                .find(|s| rest.starts_with(**s))
                .ok_or_else(|| ParseError::new(tl, tc, format!("unexpected character `{c}`")))?;
            advance(&mut i, &mut line, &mut col, sym.chars().count());
            out.push(Token {
                tok: Tok::Sym(sym),
                line: tl,
                col: tc,
                int: None,
                integer: false,
            });
        }
    }
    out.push(Token {
        tok: Tok::Eof,
        line,
        col,
        int: None,
        integer: false,
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(src: &str) -> Vec<Tok> {
        lex(src).unwrap().into_iter().map(|t| t.tok).collect()
    }

    #[test]
    fn tokens_comments_and_positions() {
        let src = "// header\nrz(-1.5e-3) q[0]; /* multi\nline */ c[1] = measure q[1];";
        assert_eq!(
            toks(src),
            vec![
                Tok::Ident("rz".into()),
                Tok::Sym("("),
                Tok::Sym("-"),
                Tok::Num(1.5e-3),
                Tok::Sym(")"),
                Tok::Ident("q".into()),
                Tok::Sym("["),
                Tok::Num(0.0),
                Tok::Sym("]"),
                Tok::Sym(";"),
                Tok::Ident("c".into()),
                Tok::Sym("["),
                Tok::Num(1.0),
                Tok::Sym("]"),
                Tok::Sym("="),
                Tok::Ident("measure".into()),
                Tok::Ident("q".into()),
                Tok::Sym("["),
                Tok::Num(1.0),
                Tok::Sym("]"),
                Tok::Sym(";"),
                Tok::Eof,
            ]
        );
        let t = lex("x q;\n  measure q -> c;").unwrap();
        assert_eq!((t[3].line, t[3].col), (2, 3));
        assert_eq!(t[5].tok, Tok::Sym("->"));
    }

    #[test]
    fn strings_unicode_idents_and_errors() {
        assert_eq!(
            toks("include \"stdgates.inc\"; π"),
            vec![
                Tok::Ident("include".into()),
                Tok::Str("stdgates.inc".into()),
                Tok::Sym(";"),
                Tok::Ident("π".into()),
                Tok::Eof
            ]
        );
        let e = lex("x q;\n  #").unwrap_err();
        assert_eq!((e.line, e.col), (2, 3));
        assert!(lex("/* open").is_err());
        assert!(lex("\"open").is_err());
    }
}
