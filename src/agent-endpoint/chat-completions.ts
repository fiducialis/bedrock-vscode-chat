import * as vscode from "vscode";
import { ReasoningDeltaPart } from "../thinking";
import { USAGE_MIME_TYPE } from "../copilot-harness";

/**
 * Translation between the OpenAI Chat Completions wire format and the VS Code
 * LM types the request handler already understands.
 *
 * The agent endpoint exists for the Copilot harness on a remote agent host
 * (Codespaces, SSH, WSL), which cannot reach extension-provided models and
 * instead calls a Custom Endpoint directly. Translating into VS Code types,
 * rather than straight into Bedrock's, means the request runs through the same
 * handler as a chat request: thinking, prompt caching, token limits and
 * reasoning replay all behave the same.
 *
 * Only the subset of Chat Completions that the harness sends is supported.
 * Anything else is rejected with a 400 rather than silently dropped.
 */

/** A failure the endpoint reports to the client with an HTTP status. */
export class EndpointError extends Error {
	constructor(
		readonly status: number,
		message: string,
		readonly type: string = status >= 500 ? "server_error" : "invalid_request_error",
		readonly param?: string
	) {
		super(message);
		this.name = "EndpointError";
	}
}

type ContentPart =
	| { type: "text"; text: string }
	| { type: "image_url"; image_url: { url: string } | string }
	| { type: string; [key: string]: unknown };

interface ChatToolCall {
	id: string;
	type?: "function";
	function: { name: string; arguments?: string };
}

export type ChatMessage =
	| { role: "system" | "developer"; content: string | ContentPart[] }
	| { role: "user"; content: string | ContentPart[] }
	| { role: "assistant"; content?: string | ContentPart[] | null; tool_calls?: ChatToolCall[] }
	| { role: "tool"; tool_call_id: string; content: string | ContentPart[] };

export interface ChatCompletionRequest {
	model: string;
	messages: ChatMessage[];
	stream?: boolean;
	stream_options?: { include_usage?: boolean };
	tools?: Array<{ type: "function"; function: { name: string; description?: string; parameters?: object } }>;
	tool_choice?: "auto" | "none" | "required" | { type: "function"; function: { name: string } };
	temperature?: number;
	top_p?: number;
	max_tokens?: number;
	max_completion_tokens?: number;
	reasoning_effort?: string;
	reasoning?: { effort?: string };
}

/** What the request handler needs, built from a Chat Completions request. */
export interface TranslatedRequest {
	model: string;
	messages: vscode.LanguageModelChatMessage[];
	options: vscode.LanguageModelChatRequestHandleOptions & { modelConfiguration?: Record<string, unknown> };
	stream: boolean;
	includeUsage: boolean;
}

/** `LanguageModelChatMessageRole.System`, which is proposed API. The message converter treats any other role as system. */
const SYSTEM_ROLE = 3 as vscode.LanguageModelChatMessageRole;

const DATA_URL = /^data:([\w.+-]+\/[\w.+-]+);base64,(.*)$/s;

function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function message(role: vscode.LanguageModelChatMessageRole, content: unknown[]): vscode.LanguageModelChatMessage {
	return { role, content, name: undefined } as unknown as vscode.LanguageModelChatMessage;
}

/** The text of a content field, ignoring non-text parts. */
function textOf(content: unknown, field: string): string {
	if (content === undefined || content === null) {
		return "";
	}
	if (typeof content === "string") {
		return content;
	}
	if (!Array.isArray(content)) {
		throw new EndpointError(400, `"${field}" must be a string or an array of content parts.`, undefined, field);
	}
	return content
		.map((part) => (isRecord(part) && typeof part.text === "string" ? part.text : ""))
		.join("");
}

/** User content as text parts and image data parts. */
function userParts(content: unknown, field: string): unknown[] {
	if (typeof content === "string") {
		return content ? [new vscode.LanguageModelTextPart(content)] : [];
	}
	if (!Array.isArray(content)) {
		throw new EndpointError(400, `"${field}" must be a string or an array of content parts.`, undefined, field);
	}
	const parts: unknown[] = [];
	for (const part of content) {
		if (!isRecord(part)) {
			continue;
		}
		if (part.type === "text" && typeof part.text === "string") {
			if (part.text) {
				parts.push(new vscode.LanguageModelTextPart(part.text));
			}
		} else if (part.type === "image_url") {
			const raw = part.image_url;
			const url = typeof raw === "string" ? raw : isRecord(raw) && typeof raw.url === "string" ? raw.url : "";
			const match = DATA_URL.exec(url);
			if (!match) {
				// Bedrock takes image bytes only, and fetching an arbitrary URL from
				// inside the user's environment is not something to do implicitly.
				throw new EndpointError(400, "Only base64 data URLs are supported for images.", undefined, field);
			}
			// The shape the message converter detects, so no proposed API is needed.
			parts.push({ mimeType: match[1].toLowerCase(), data: new Uint8Array(Buffer.from(match[2], "base64")) });
		}
	}
	return parts;
}

function parseArguments(raw: string | undefined, field: string): object {
	if (raw === undefined || raw.trim() === "") {
		return {};
	}
	try {
		const parsed: unknown = JSON.parse(raw);
		if (isRecord(parsed)) {
			return parsed;
		}
	} catch {
		// Reported below.
	}
	throw new EndpointError(400, "Tool call arguments must be a JSON object.", undefined, field);
}

/**
 * Translate a Chat Completions request. Throws {@link EndpointError} for a
 * request this endpoint cannot serve.
 *
 * Every assistant tool call is answered before the next turn: a call the
 * client never reported a result for gets an error result. The handler's
 * validation rejects unanswered calls, and the harness can drop a result when
 * a turn is interrupted.
 */
export function translateRequest(body: unknown): TranslatedRequest {
	if (!isRecord(body)) {
		throw new EndpointError(400, "The request body must be a JSON object.");
	}
	if (typeof body.model !== "string" || body.model.length === 0) {
		throw new EndpointError(400, '"model" is required.', undefined, "model");
	}
	if (!Array.isArray(body.messages) || body.messages.length === 0) {
		throw new EndpointError(400, '"messages" must be a non-empty array.', undefined, "messages");
	}

	const messages: vscode.LanguageModelChatMessage[] = [];
	/** Tool results waiting to be emitted as one user message. */
	let results: vscode.LanguageModelToolResultPart[] = [];
	/** Calls of the last assistant message that have no result yet. */
	let unanswered: string[] = [];

	const flushResults = () => {
		for (const id of unanswered) {
			results.push(
				new vscode.LanguageModelToolResultPart(id, [new vscode.LanguageModelTextPart("Tool result unavailable.")])
			);
		}
		unanswered = [];
		if (results.length > 0) {
			messages.push(message(vscode.LanguageModelChatMessageRole.User, results));
			results = [];
		}
	};

	body.messages.forEach((raw: unknown, index: number) => {
		const field = `messages[${index}]`;
		if (!isRecord(raw) || typeof raw.role !== "string") {
			throw new EndpointError(400, `${field} must be an object with a "role".`, undefined, field);
		}
		if (raw.role === "tool") {
			const id = raw.tool_call_id;
			if (typeof id !== "string" || id.length === 0) {
				throw new EndpointError(400, `${field}.tool_call_id is required.`, undefined, field);
			}
			const text = textOf(raw.content, `${field}.content`);
			results.push(
				new vscode.LanguageModelToolResultPart(id, [new vscode.LanguageModelTextPart(text || "(no output)")])
			);
			unanswered = unanswered.filter((pending) => pending !== id);
			return;
		}

		flushResults();
		switch (raw.role) {
			case "system":
			case "developer": {
				const text = textOf(raw.content, `${field}.content`);
				if (text) {
					messages.push(message(SYSTEM_ROLE, [new vscode.LanguageModelTextPart(text)]));
				}
				break;
			}
			case "user": {
				const parts = userParts(raw.content, `${field}.content`);
				if (parts.length > 0) {
					messages.push(message(vscode.LanguageModelChatMessageRole.User, parts));
				}
				break;
			}
			case "assistant": {
				const parts: unknown[] = [];
				const text = textOf(raw.content, `${field}.content`);
				if (text) {
					parts.push(new vscode.LanguageModelTextPart(text));
				}
				const calls = Array.isArray(raw.tool_calls) ? raw.tool_calls : [];
				calls.forEach((call: unknown, callIndex: number) => {
					const callField = `${field}.tool_calls[${callIndex}]`;
					if (!isRecord(call) || typeof call.id !== "string" || !isRecord(call.function) || typeof call.function.name !== "string") {
						throw new EndpointError(400, `${callField} must have an "id" and a "function.name".`, undefined, callField);
					}
					const args = typeof call.function.arguments === "string" ? call.function.arguments : undefined;
					parts.push(new vscode.LanguageModelToolCallPart(call.id, call.function.name, parseArguments(args, callField)));
					unanswered.push(call.id);
				});
				if (parts.length > 0) {
					messages.push(message(vscode.LanguageModelChatMessageRole.Assistant, parts));
				}
				break;
			}
			default:
				throw new EndpointError(400, `${field}.role "${raw.role}" is not supported.`, undefined, field);
		}
	});
	flushResults();

	if (messages.length === 0) {
		throw new EndpointError(400, "The request has no content to send.", undefined, "messages");
	}

	const tools: vscode.LanguageModelChatTool[] = [];
	if (Array.isArray(body.tools)) {
		body.tools.forEach((tool: unknown, index: number) => {
			if (!isRecord(tool) || !isRecord(tool.function) || typeof tool.function.name !== "string") {
				throw new EndpointError(400, `tools[${index}] must be a function tool with a name.`, undefined, `tools[${index}]`);
			}
			tools.push({
				name: tool.function.name,
				description: typeof tool.function.description === "string" ? tool.function.description : "",
				inputSchema: isRecord(tool.function.parameters) ? tool.function.parameters : { type: "object", properties: {} },
			});
		});
	}

	// "required" can only be honored for a single tool, since Bedrock's forced
	// choice names one. Anything else falls back to auto. "none" keeps the tools,
	// because Bedrock rejects a history with tool calls and no tool config.
	const choice = body.tool_choice;
	const required = choice === "required" || (isRecord(choice) && choice.type === "function");
	const toolMode =
		required && tools.length === 1 ? vscode.LanguageModelChatToolMode.Required : vscode.LanguageModelChatToolMode.Auto;

	const modelOptions: Record<string, unknown> = {};
	for (const key of ["temperature", "top_p"] as const) {
		if (typeof body[key] === "number") {
			modelOptions[key] = body[key];
		}
	}
	const maxTokens = typeof body.max_completion_tokens === "number" ? body.max_completion_tokens : body.max_tokens;
	if (typeof maxTokens === "number") {
		modelOptions.max_tokens = maxTokens;
	}

	const effort =
		typeof body.reasoning_effort === "string"
			? body.reasoning_effort
			: isRecord(body.reasoning) && typeof body.reasoning.effort === "string"
				? body.reasoning.effort
				: undefined;

	return {
		model: body.model,
		messages,
		options: {
			tools,
			toolMode,
			modelOptions,
			...(effort !== undefined ? { modelConfiguration: { reasoningEffort: effort } } : {}),
		} as TranslatedRequest["options"],
		stream: body.stream === true,
		includeUsage: isRecord(body.stream_options) && body.stream_options.include_usage === true,
	};
}

/** Map a Bedrock stop reason to a Chat Completions finish reason. */
export function finishReason(stopReason: string | undefined, sawToolCall: boolean): string {
	if (sawToolCall || stopReason === "tool_use") {
		return "tool_calls";
	}
	switch (stopReason) {
		case "max_tokens":
		case "model_context_window_exceeded":
			return "length";
		case "guardrail_intervened":
		case "content_filtered":
			return "content_filter";
		default:
			return "stop";
	}
}

/** One streamed delta, before it is wrapped in a chunk. */
export type Delta =
	| { kind: "text"; text: string }
	| { kind: "reasoning"; text: string }
	| { kind: "toolCall"; id: string; name: string; arguments: string }
	| { kind: "usage"; usage: Record<string, unknown> };

/**
 * Classify a part the handler reported. Returns `undefined` for parts with no
 * Chat Completions equivalent, such as VS Code thinking parts (the endpoint
 * asks for `raw` reasoning instead).
 */
export function toDelta(part: unknown): Delta | undefined {
	if (part instanceof vscode.LanguageModelTextPart) {
		return part.value ? { kind: "text", text: part.value } : undefined;
	}
	if (part instanceof ReasoningDeltaPart) {
		return part.value ? { kind: "reasoning", text: part.value } : undefined;
	}
	if (part instanceof vscode.LanguageModelToolCallPart) {
		return { kind: "toolCall", id: part.callId, name: part.name, arguments: JSON.stringify(part.input ?? {}) };
	}
	if (isRecord(part) && part.mimeType === USAGE_MIME_TYPE && part.data instanceof Uint8Array) {
		try {
			const usage: unknown = JSON.parse(Buffer.from(part.data).toString("utf8"));
			return isRecord(usage) ? { kind: "usage", usage } : undefined;
		} catch {
			return undefined;
		}
	}
	return undefined;
}

/**
 * Builds the Chat Completions response for one request, streamed as chunks or
 * collected into one completion.
 */
export class CompletionBuilder {
	readonly id = `chatcmpl-bedrock-${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}`;
	readonly created = Math.floor(Date.now() / 1000);
	private text = "";
	private reasoning = "";
	private readonly toolCalls: Array<{ id: string; type: "function"; function: { name: string; arguments: string } }> = [];
	private usagePayload: Record<string, unknown> | undefined;
	private sentRole = false;

	constructor(private readonly model: string) {}

	get sawToolCall(): boolean {
		return this.toolCalls.length > 0;
	}

	get usage(): Record<string, unknown> | undefined {
		return this.usagePayload;
	}

	/** Record a delta, returning the chunk to stream for it, if any. */
	add(delta: Delta): Record<string, unknown> | undefined {
		switch (delta.kind) {
			case "text":
				this.text += delta.text;
				return this.chunk({ content: delta.text });
			case "reasoning":
				this.reasoning += delta.text;
				return this.chunk({ reasoning_content: delta.text });
			case "toolCall": {
				const index = this.toolCalls.length;
				const call = { id: delta.id, type: "function" as const, function: { name: delta.name, arguments: delta.arguments } };
				this.toolCalls.push(call);
				// Sent whole: the handler only emits a call once its arguments parse.
				return this.chunk({ tool_calls: [{ index, ...call }] });
			}
			case "usage":
				this.usagePayload = delta.usage;
				return undefined;
		}
	}

	/** The chunk carrying the finish reason. */
	finish(reason: string): Record<string, unknown> {
		return this.chunk({}, reason);
	}

	/** The trailing usage chunk that `stream_options.include_usage` asks for. */
	usageChunk(): Record<string, unknown> {
		return {
			id: this.id,
			object: "chat.completion.chunk",
			created: this.created,
			model: this.model,
			choices: [],
			usage: this.usagePayload ?? { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
		};
	}

	/** The whole response, for a request that did not ask to stream. */
	completion(reason: string): Record<string, unknown> {
		return {
			id: this.id,
			object: "chat.completion",
			created: this.created,
			model: this.model,
			choices: [
				{
					index: 0,
					message: {
						role: "assistant",
						content: this.text.length > 0 || this.toolCalls.length === 0 ? this.text : null,
						...(this.reasoning ? { reasoning_content: this.reasoning } : {}),
						...(this.toolCalls.length > 0 ? { tool_calls: this.toolCalls } : {}),
					},
					finish_reason: reason,
				},
			],
			usage: this.usagePayload ?? { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
		};
	}

	private chunk(delta: Record<string, unknown>, reason: string | null = null): Record<string, unknown> {
		if (!this.sentRole) {
			this.sentRole = true;
			delta = { role: "assistant", ...delta };
		}
		return {
			id: this.id,
			object: "chat.completion.chunk",
			created: this.created,
			model: this.model,
			choices: [{ index: 0, delta, finish_reason: reason }],
		};
	}
}

/** An OpenAI-style error body. */
export function errorBody(error: EndpointError | Error): Record<string, unknown> {
	const endpoint = error instanceof EndpointError ? error : undefined;
	return {
		error: {
			message: error.message,
			type: endpoint?.type ?? "server_error",
			param: endpoint?.param ?? null,
			code: null,
		},
	};
}
