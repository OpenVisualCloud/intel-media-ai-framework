// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

/**
 * Shared payload scanning.
 *
 * LangFlow has no canonical place for a tool's return value: where it surfaces
 * depends on how the flow is wired. Search hits arrive through whichever channel
 * the topology happens to expose -- a streamed tool log or agent message when
 * the tool's agent is called directly, and only the execution trace when it
 * sits behind a `Run Flow`.
 *
 * So nothing in here looks for a path, a component id or a tool name. Every
 * source is walked, strings that turn out to hold more structure are unwrapped,
 * and the callers recognise what they want by its *shape*. See `search.ts`.
 */

/** Depth of the object graph; LangFlow payloads nest deeply but not unboundedly. */
const MAX_DEPTH = 60;
/** How many times a string may be unwrapped into more structure. */
const MAX_DECODE_DEPTH = 4;
/** Ceiling on decode attempts, so a large payload cannot stall the panel. */
const MAX_DECODES = 600;
/** Shorter strings cannot hold a structure worth decoding. */
export const MIN_DECODABLE_LENGTH = 24;

/**
 * Called once for every object and array reachable from the sources, including
 * those recovered by decoding a string.
 */
export type PayloadVisitor = (value: Record<string, unknown>) => void;

/**
 * Walks every source, decoding strings that turn out to hold more structure,
 * and hands each object and array to the visitor.
 */
export function walkPayload(sources: unknown[], visit: PayloadVisitor): void {
  const visited = new Set<object>();
  let decodes = 0;

  const walk = (value: unknown, depth: number, decodeDepth: number): void => {
    if (depth > MAX_DEPTH) return;

    if (typeof value === "string") {
      if (decodeDepth >= MAX_DECODE_DEPTH) return;
      if (value.length < MIN_DECODABLE_LENGTH || !value.includes("{")) return;
      if (decodes >= MAX_DECODES) return;
      decodes += 1;
      for (const decoded of decodeEmbedded(value)) {
        walk(decoded, depth + 1, decodeDepth + 1);
      }
      return;
    }

    if (!isRecord(value)) return;

    if (Array.isArray(value)) {
      visit(value);
      for (const entry of value) walk(entry, depth + 1, decodeDepth);
      return;
    }

    // Guards against the cycles LangFlow payloads contain via `properties`.
    if (visited.has(value)) return;
    visited.add(value);

    visit(value);

    for (const entry of Object.values(value)) {
      walk(entry, depth + 1, decodeDepth);
    }
  };

  for (const source of sources) walk(source, 0, 0);
}

/**
 * Whether a node records the given kind of tool having been invoked.
 *
 * Only ever used to tell "this never ran" apart from "this ran but could not be
 * read", never to locate the data itself, so matching a tool by name here costs
 * nothing if the flow renames it: the panel keeps working and only the
 * diagnostic message is lost.
 */
export function isToolInvocation(value: Record<string, unknown>, namePattern: RegExp): boolean {
  const kind = value.type;
  // `tool_use` is an agent message content block; `tool` is a trace span.
  if (kind !== "tool_use" && kind !== "tool") return false;
  const name = typeof value.name === "string" ? value.name : "";
  return namePattern.test(name);
}

/**
 * Every structure a string turns out to be hiding.
 *
 * Three wrappings occur in practice: the JSON string a tool block puts its
 * output in, the Python `repr` of a `ToolMessage` that tracing records, and
 * JSON embedded in surrounding prose. All three are tried; whichever parse
 * succeeds is handed back to the walker, which may unwrap it again.
 */
export function decodeEmbedded(text: string): unknown[] {
  const found: unknown[] = [];

  const direct = parseJson(text.trim());
  if (direct !== undefined) found.push(direct);

  for (const literal of quotedLiterals(text)) {
    const parsed = parseJson(literal);
    if (parsed !== undefined) found.push(parsed);
  }

  if (found.length === 0) {
    for (const region of balancedObjects(text)) {
      const parsed = parseJson(region);
      if (parsed !== undefined) found.push(parsed);
    }
  }

  return found;
}

/**
 * Quoted string literals that look like they hold structure, unescaped.
 *
 * Tracing stores a tool's return value as the `repr` of the message object --
 * `content='{"query": ...}' name='search' artifact=...` -- which is not JSON at
 * any level. Rather than parse the repr, every quoted literal containing braces
 * is lifted out and offered to the JSON parser, so the field it came from and
 * the surrounding format do not matter.
 */
function quotedLiterals(text: string): string[] {
  const literals: string[] = [];

  for (let i = 0; i < text.length; i += 1) {
    const quote = text[i];
    if (quote !== "'" && quote !== '"') continue;

    let end = -1;
    for (let j = i + 1; j < text.length; j += 1) {
      const char = text[j];
      if (char === "\\") {
        j += 1;
        continue;
      }
      if (char === quote) {
        end = j;
        break;
      }
    }
    if (end === -1) break;

    const body = text.slice(i + 1, end);
    i = end;

    if (body.length < MIN_DECODABLE_LENGTH) continue;
    if (!body.includes("{") || !body.includes("}")) continue;
    literals.push(unescapePython(body));
  }

  return literals;
}

/**
 * Resolves the escapes a Python `repr` introduces. Unknown escapes are kept
 * verbatim: in a JSON payload they are the JSON's own escapes, which the JSON
 * parser is about to handle.
 */
function unescapePython(body: string): string {
  let out = "";

  for (let i = 0; i < body.length; i += 1) {
    if (body[i] !== "\\") {
      out += body[i];
      continue;
    }

    const next = body[i + 1];
    switch (next) {
      case "\\":
        out += "\\";
        i += 1;
        break;
      case "'":
        out += "'";
        i += 1;
        break;
      case "n":
        out += "\n";
        i += 1;
        break;
      case "r":
        out += "\r";
        i += 1;
        break;
      case "t":
        out += "\t";
        i += 1;
        break;
      case "x": {
        const code = body.slice(i + 2, i + 4);
        if (/^[0-9a-fA-F]{2}$/.test(code)) {
          out += String.fromCharCode(parseInt(code, 16));
          i += 3;
        } else {
          out += "\\";
        }
        break;
      }
      default:
        // Includes \" and \uXXXX, which JSON defines identically.
        out += "\\";
        break;
    }
  }

  return out;
}

/**
 * Balanced `{...}` regions of a string, for JSON embedded in prose. Quoted
 * sections are skipped so braces inside string values cannot unbalance it.
 */
function balancedObjects(text: string): string[] {
  const regions: string[] = [];

  for (let i = 0; i < text.length; i += 1) {
    if (text[i] !== "{") continue;

    let depth = 0;
    let quote: string | null = null;

    for (let j = i; j < text.length; j += 1) {
      const char = text[j];

      if (quote) {
        if (char === "\\") j += 1;
        else if (char === quote) quote = null;
        continue;
      }

      if (char === '"' || char === "'") {
        quote = char;
        continue;
      }
      if (char === "{") depth += 1;
      else if (char === "}") {
        depth -= 1;
        if (depth === 0) {
          const region = text.slice(i, j + 1);
          if (region.length >= MIN_DECODABLE_LENGTH) regions.push(region);
          i = j;
          break;
        }
      }
    }
  }

  return regions;
}

export function parseJson(text: string): unknown {
  const trimmed = text.trim();
  if (!trimmed.startsWith("{") && !trimmed.startsWith("[")) return undefined;
  try {
    return JSON.parse(trimmed);
  } catch {
    return undefined;
  }
}

/** First of `keys` present in `record`, so renamed fields still map. */
export function pick(record: Record<string, unknown>, keys: string[]): unknown {
  for (const key of keys) {
    if (record[key] !== undefined && record[key] !== null) return record[key];
  }
  return undefined;
}

export function stringOf(record: Record<string, unknown>, keys: string[]): string | undefined {
  const value = pick(record, keys);
  if (typeof value !== "string") return undefined;
  const trimmed = value.trim();
  return trimmed || undefined;
}

export function numberOf(record: Record<string, unknown>, keys: string[]): number | undefined {
  const value = pick(record, keys);
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}
