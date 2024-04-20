export interface ClientGraphemeOffset {
  graphemes: string[];
  graphemeToUtf16: number[];
}

/// Client-side UAX #29 segmenter synchronized with the backend `OffsetIndex`
/// so browser textarea UTF-16 selection indices snap safely on grapheme boundaries.
export function indexClientGraphemes(text: string): ClientGraphemeOffset {
  const SegmenterCtor = (Intl as unknown as {
    Segmenter?: new (
      locale?: string,
      opts?: { granularity: "grapheme" | "word" }
    ) => { segment(input: string): Iterable<{ segment: string; index: number }> };
  }).Segmenter;

  const graphemes: string[] = [];
  const graphemeToUtf16: number[] = [0];

  if (SegmenterCtor) {
    const seg = new SegmenterCtor("en", { granularity: "grapheme" });
    let u16 = 0;
    for (const part of seg.segment(text)) {
      graphemes.push(part.segment);
      u16 += part.segment.length;
      graphemeToUtf16.push(u16);
    }
  } else {
    let u16 = 0;
    for (const ch of text) {
      graphemes.push(ch);
      u16 += ch.length;
      graphemeToUtf16.push(u16);
    }
  }
  return { graphemes, graphemeToUtf16 };
}

export function utf16ToGraphemeIndex(offset: ClientGraphemeOffset, utf16Pos: number): number {
  const arr = offset.graphemeToUtf16;
  let lo = 0;
  let hi = arr.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] === utf16Pos) return mid;
    if (arr[mid] < utf16Pos) lo = mid + 1;
    else hi = mid - 1;
  }
  return Math.max(0, lo - 1);
}
