import * as vscode from "vscode";
import type { LanguageModelChatInformation } from "vscode";
import type { ThinkingEffort } from "./converters/request";
import type { BedrockUsage, ReasoningBlock } from "./types";
import { getModelProfile } from "./profiles";
import { THINKING_EFFORTS, OFF_VARIANT, VARIANT_SEPARATOR, isThinkingEffort, type VariantSelection } from "./thinking-variants";

/**
 * Support for the Copilot harness (the Copilot SDK runtime in VS Code's Agent
 * Host, https://code.visualstudio.com/docs/agents/run/move-to-copilot).
 *
 * That harness does not call this provider directly. Its runtime talks to a
 * local OpenAI Responses proxy, which forwards each model call to the window's
 * LM API (`AgentHostByokLmHandler`), which in turn calls
 * `provideLanguageModelChatResponse`. Three things only work across that bridge
 * if the provider cooperates, and everything here exists for one of them:
 *
 * 1. Effort. The harness offers an effort picker only for models that declare
 *    `configurationSchema.properties.reasoningEffort`, and sends the choice back
 *    as `options.modelConfiguration.reasoningEffort`.
 * 2. Reasoning replay. The harness owns the conversation, which can outlive the
 *    window, so the in-memory reasoning map is not enough. It replays reasoning
 *    as thinking parts carrying the metadata the provider attached on the way
 *    out, so the signature has to travel in that metadata.
 * 3. Usage. Token counts are read from a `usage` data part in Chat Completions
 *    shape. The local harness reads the same part, so it is emitted everywhere.
 *
 * None of these fields are in the stable `vscode.d.ts`, but VS Code forwards
 * them without a proposed-API check, so the manifest stays on stable API (the
 * Marketplace rejects builds that declare a proposal, see `thinking.ts`).
 */

/** Model-configuration key the Copilot harness and the model picker read. */
export const REASONING_EFFORT_CONFIG_KEY = "reasoningEffort";

/**
 * Levels advertised to the picker. `none` turns reasoning off for the
 * conversation. Every value is one the Agent Host recognizes, because it drops
 * unrecognized levels from the picker.
 */
export const CONFIGURABLE_EFFORTS: readonly string[] = ["none", ...THINKING_EFFORTS];

/** Mime type of the usage data part, matching the Copilot extension's `CustomDataPartMimeTypes.Usage`. */
export const USAGE_MIME_TYPE = "usage";

type InfoWithSchema = LanguageModelChatInformation & { configurationSchema?: unknown };

/** The `reasoningEffort` default {@link withEffortConfiguration} advertises for these settings. */
export function advertisedEffortDefault(defaults: { enabled: boolean; effort: ThinkingEffort }): string {
	return defaults.enabled ? defaults.effort : "none";
}

/**
 * Declare the reasoning-effort configuration on a model that supports it.
 *
 * The default follows the global settings, so a conversation nobody adjusted
 * behaves the same in every harness. With thinking off globally it is `none`,
 * not the configured effort. Otherwise picking a model in the Copilot harness
 * would turn reasoning on, because the harness always sends the default.
 *
 * Effort-variant rows already fix their effort in the ID and get no schema.
 * Offering a second control that the ID overrides would be misleading.
 *
 * Pure (no I/O) so it is unit-testable.
 */
export function withEffortConfiguration(
	info: LanguageModelChatInformation,
	defaults: { enabled: boolean; effort: ThinkingEffort }
): LanguageModelChatInformation {
	if (info.id.includes(VARIANT_SEPARATOR) || getModelProfile(info.id).thinkingApi === "none") {
		return info;
	}
	const decorated: InfoWithSchema = {
		...info,
		configurationSchema: {
			type: "object",
			properties: {
				[REASONING_EFFORT_CONFIG_KEY]: {
					type: "string",
					title: "Thinking Effort",
					enum: [...CONFIGURABLE_EFFORTS],
					enumDescriptions: [
						"No extended thinking.",
						"Least reasoning, lowest latency and cost.",
						"Balanced reasoning for everyday work.",
						"More reasoning for harder problems.",
						"Maximum reasoning. Slowest and most expensive.",
					],
					default: advertisedEffortDefault(defaults),
				},
			},
		},
	};
	return decorated;
}

/**
 * Read the effort chosen through the model configuration, if any.
 *
 * `advertisedDefault` is the default the model list last declared. The Copilot
 * harness sends the default even when nobody touched the picker, and the list
 * is not refreshed when the effort changes from the status bar. So a value
 * equal to the advertised default is treated as "no choice" and the live
 * settings apply.
 *
 * Levels this extension does not have are mapped to the nearest one rather than
 * ignored. The Agent Host knows more levels than Bedrock does, and quietly
 * ignoring `max` would give the user the global default when they asked for the
 * most reasoning available.
 */
export function readConfiguredEffort(options: unknown, advertisedDefault?: string): VariantSelection | undefined {
	const configuration = (options as { modelConfiguration?: Record<string, unknown> } | undefined)?.modelConfiguration;
	const value = configuration?.[REASONING_EFFORT_CONFIG_KEY];
	if (typeof value !== "string") {
		return undefined;
	}
	const level = value.toLowerCase();
	if (advertisedDefault !== undefined && level === advertisedDefault) {
		return undefined;
	}
	if (isThinkingEffort(level)) {
		return level;
	}
	switch (level) {
		case "none":
		case "off":
			return OFF_VARIANT;
		case "minimal":
			return "low";
		case "max":
		case "ultra":
			return "xhigh";
		default:
			return undefined;
	}
}

/**
 * Translate Bedrock usage into the Chat Completions shape both harnesses parse.
 *
 * Bedrock's `inputTokens` excludes cache reads and writes, whereas
 * `prompt_tokens` includes cached tokens, so they are added back. Otherwise a
 * well-cached agent turn would report a near-empty context.
 */
export function toUsagePayload(usage: BedrockUsage): Record<string, unknown> {
	const cacheRead = usage.cacheReadInputTokens ?? 0;
	const promptTokens = (usage.inputTokens ?? 0) + cacheRead + (usage.cacheWriteInputTokens ?? 0);
	const completionTokens = usage.outputTokens ?? 0;
	return {
		prompt_tokens: promptTokens,
		completion_tokens: completionTokens,
		total_tokens: promptTokens + completionTokens,
		prompt_tokens_details: { cached_tokens: cacheRead },
	};
}

/** Report usage as a data part. Never throws: usage is informational. */
export function reportUsage(
	progress: vscode.Progress<vscode.LanguageModelResponsePart>,
	usage: BedrockUsage | undefined
): void {
	if (!usage || typeof vscode.LanguageModelDataPart !== "function") {
		return;
	}
	try {
		const bytes = new TextEncoder().encode(JSON.stringify(toUsagePayload(usage)));
		progress.report(new vscode.LanguageModelDataPart(bytes, USAGE_MIME_TYPE));
	} catch {
		// An editor that cannot carry data parts simply gets no usage.
	}
}

/**
 * Metadata that lets a reasoning block be replayed verbatim later. The key
 * names are the ones the Agent Host bridge preserves (`signature`,
 * `redactedData`). It carries only strings across, so redacted bytes are
 * base64-encoded.
 */
export function reasoningToMetadata(block: ReasoningBlock): Record<string, string> | undefined {
	if (block.redactedContent) {
		return { redactedData: Buffer.from(block.redactedContent).toString("base64") };
	}
	if (block.signature) {
		return { signature: block.signature };
	}
	return undefined;
}

/**
 * Recover a replayable reasoning block from a thinking part in an incoming
 * message, or `undefined` if the part is not one.
 *
 * Detected by shape rather than `instanceof`: the thinking part class is
 * proposed API and may be absent, and parts can come from another realm. Only
 * parts with a signature or redacted data count, because Bedrock rejects
 * unsigned reasoning on replay.
 */
export function reasoningFromPart(part: unknown): ReasoningBlock | undefined {
	if (!part || typeof part !== "object" || part instanceof vscode.LanguageModelTextPart) {
		return undefined;
	}
	const obj = part as { value?: unknown; metadata?: unknown; callId?: unknown; mimeType?: unknown };
	if (obj.callId !== undefined || obj.mimeType !== undefined || !obj.metadata || typeof obj.metadata !== "object") {
		return undefined;
	}
	const metadata = obj.metadata as Record<string, unknown>;
	const text = Array.isArray(obj.value) ? obj.value.filter((v) => typeof v === "string").join("") : obj.value;
	if (typeof text !== "string") {
		return undefined;
	}
	if (typeof metadata.redactedData === "string" && metadata.redactedData.length > 0) {
		return { text: "", redactedContent: new Uint8Array(Buffer.from(metadata.redactedData, "base64")) };
	}
	if (typeof metadata.signature === "string" && metadata.signature.length > 0) {
		return { text, signature: metadata.signature };
	}
	return undefined;
}
