import * as vscode from "vscode";
import { logger } from "./logger";

/**
 * How reasoning text should be surfaced to the user.
 * - `hidden`: capture it for replay but show nothing.
 * - `native`: use VS Code's thinking part when the API is present, otherwise nothing.
 * - `text`: always render it, inside a collapsed markdown block.
 */
export type ThinkingDisplay = "hidden" | "native" | "text" | "raw";

/**
 * Reasoning text reported in `raw` display mode. Internal to this extension:
 * the agent endpoint (see `agent-endpoint/`) reports it as `reasoning_content`
 * rather than rendering it, so it is not a part VS Code ever sees.
 */
export class ReasoningDeltaPart {
	constructor(readonly value: string) {}
}

type ThinkingPartCtor = new (
	value: string | string[],
	id?: string,
	metadata?: Record<string, unknown>
) => vscode.LanguageModelResponsePart;

let cachedCtor: ThinkingPartCtor | null | undefined;

/**
 * Look up `LanguageModelThinkingPart` at runtime.
 *
 * Deliberately not declared via `enabledApiProposals`: this extension shipped
 * that proposal once and the Marketplace rejected the release, so the manifest
 * has to stay on stable API only. Feature-detecting means a user on VS Code
 * Insiders gets first-class thinking rendering while a Marketplace build still
 * installs and runs.
 */
export function getThinkingPartCtor(): ThinkingPartCtor | null {
	if (cachedCtor === undefined) {
		const candidate = (vscode as unknown as Record<string, unknown>).LanguageModelThinkingPart;
		cachedCtor = typeof candidate === "function" ? (candidate as ThinkingPartCtor) : null;
		logger.log("[Thinking] Native thinking part available:", cachedCtor !== null);
	}
	return cachedCtor;
}

/** Test seam: forget the cached capability probe. */
export function resetThinkingPartCache(): void {
	cachedCtor = undefined;
}

export interface ThinkingReporter {
	delta(text: string): void;
	/**
	 * Close the current reasoning block. `metadata` (a signature or redacted
	 * payload) is attached to the block's native thinking part, so a harness that
	 * replays the conversation itself, such as the Copilot harness, can send the
	 * signed reasoning back. The markdown fallback ignores it.
	 */
	end(metadata?: Record<string, unknown>): void;
}

let blockCounter = 0;

function nextBlockId(): string {
	blockCounter = (blockCounter + 1) % Number.MAX_SAFE_INTEGER;
	return `bedrock_rs_${Date.now().toString(36)}_${blockCounter.toString(36)}`;
}

const DETAILS_OPEN = "\n<details>\n<summary>Reasoning</summary>\n\n";
const DETAILS_CLOSE = "\n\n</details>\n\n";

/**
 * Build a reporter that streams reasoning text for one response.
 *
 * Stateful, so one per stream: the markdown fallback has to remember whether it
 * already opened its `<details>` wrapper.
 */
export function createThinkingReporter(
	progress: vscode.Progress<vscode.LanguageModelResponsePart>,
	display: ThinkingDisplay
): ThinkingReporter {
	if (display === "hidden") {
		return { delta: () => {}, end: () => {} };
	}

	if (display === "raw") {
		return {
			delta: (text) => progress.report(new ReasoningDeltaPart(text) as unknown as vscode.LanguageModelResponsePart),
			end: () => {},
		};
	}

	const Ctor = display === "native" ? getThinkingPartCtor() : null;

	if (Ctor) {
		// One ID per reasoning block. Consumers merge parts that share an ID, so the
		// signature reported at the end lands on the same block as its text.
		let blockId: string | undefined;
		const report = (text: string, metadata?: Record<string, unknown>) => {
			try {
				progress.report(metadata ? new Ctor(text, blockId, metadata) : new Ctor(text, blockId));
			} catch (e) {
				logger.warn("[Thinking] Failed to report thinking part", e);
			}
		};
		return {
			delta: (text) => {
				blockId ??= nextBlockId();
				report(text);
			},
			end: (metadata) => {
				if (metadata) {
					// A redacted block streams no text, so it may not have an ID yet.
					blockId ??= nextBlockId();
					report("", metadata);
				}
				blockId = undefined;
			},
		};
	}

	// `native` on stable VS Code has nowhere to render reasoning, so stay quiet
	// rather than dumping it into the answer the user asked for.
	if (display === "native") {
		return { delta: () => {}, end: () => {} };
	}

	let opened = false;
	return {
		delta: (text) => {
			if (!opened) {
				opened = true;
				progress.report(new vscode.LanguageModelTextPart(DETAILS_OPEN));
			}
			progress.report(new vscode.LanguageModelTextPart(text));
		},
		end: () => {
			if (opened) {
				opened = false;
				progress.report(new vscode.LanguageModelTextPart(DETAILS_CLOSE));
			}
		},
	};
}
